#!/usr/bin/env python3
"""
OpenStreetMap Traffic Signals Extraction, OpenDRIVE Signal Injection & Physical Light Management.

Ingests authentic traffic signal nodes from OpenStreetMap, projects coordinates to OpenDRIVE
road geometry (road_id, lane_id, s, t), injects compliant OpenDRIVE <signal> elements,
and generates physical 3D traffic light pole and signal head placements.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Sequence
import xml.etree.ElementTree as ET

import carla

TRAFFIC_LIGHT_MODELS: dict[str, dict[str, Any]] = {
    "cantilever_mast": {
        "mesh_path": "/Game/Carla/Static/Pole/SM_TrafficLightPole01.SM_TrafficLightPole01",
        "blueprint_id": "traffic.traffic_light",
        "height": 6.8,
        "arm_reach": 4.5,
        "has_signal_head": True,
    },
    "vertical_post": {
        "mesh_path": "/Game/Carla/Static/Pole/SM_TrafficLightPole02.SM_TrafficLightPole02",
        "blueprint_id": "traffic.traffic_light",
        "height": 4.5,
        "arm_reach": 0.0,
        "has_signal_head": True,
    },
    "pedestrian_signal": {
        "mesh_path": "/Game/Carla/Static/TrafficLight/SM_TrafficLight_Pedestrian01_A.SM_TrafficLight_Pedestrian01_A",
        "blueprint_id": "static.prop.mesh",
        "height": 2.8,
        "arm_reach": 0.0,
        "has_signal_head": True,
    },
}


@dataclass
class TrafficSignal:
    """Represents a traffic signal device, OpenDRIVE landmark, and physical luminaire."""
    signal_id: str
    node_id: str = ""
    road_id: int = -1
    lane_id: int = -1
    from_lane: int = -1
    to_lane: int = -1
    s: float = 0.0
    t: float = 0.0
    location: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)  # (pitch, yaw, roll)
    model_type: str = "cantilever_mast"
    mesh_path: str = ""
    is_dynamic: bool = True
    source: str = "osm"
    is_pedestrian: bool = False

    def __post_init__(self) -> None:
        if not self.mesh_path and self.model_type in TRAFFIC_LIGHT_MODELS:
            self.mesh_path = TRAFFIC_LIGHT_MODELS[self.model_type]["mesh_path"]
        if self.model_type == "pedestrian_signal":
            self.is_pedestrian = True
        if self.from_lane == -1 and self.to_lane == -1 and self.lane_id != -1:
            self.from_lane = self.lane_id
            self.to_lane = self.lane_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_id": self.signal_id,
            "node_id": self.node_id,
            "road_id": self.road_id,
            "lane_id": self.lane_id,
            "from_lane": self.from_lane,
            "to_lane": self.to_lane,
            "s": round(self.s, 2),
            "t": round(self.t, 2),
            "location": [round(c, 3) for c in self.location],
            "rotation": [round(r, 2) for r in self.rotation],
            "model_type": self.model_type,
            "mesh_path": self.mesh_path,
            "is_dynamic": self.is_dynamic,
            "source": self.source,
            "is_pedestrian": self.is_pedestrian,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrafficSignal:
        return cls(
            signal_id=str(data["signal_id"]),
            node_id=str(data.get("node_id", "0")),
            road_id=int(data["road_id"]),
            lane_id=int(data["lane_id"]),
            from_lane=int(data.get("from_lane", data.get("lane_id", -1))),
            to_lane=int(data.get("to_lane", data.get("lane_id", -1))),
            s=float(data["s"]),
            t=float(data["t"]),
            location=tuple(data["location"]),  # type: ignore[arg-type]
            rotation=tuple(data["rotation"]),  # type: ignore[arg-type]
            model_type=data.get("model_type", "cantilever_mast"),
            mesh_path=data.get("mesh_path", TRAFFIC_LIGHT_MODELS["cantilever_mast"]["mesh_path"]),
            is_dynamic=data.get("is_dynamic", True),
            source=data.get("source", "osm"),
            is_pedestrian=data.get("is_pedestrian", data.get("model_type") == "pedestrian_signal"),
        )


try:
    from Util.MapBuilder.osm_crosswalks import make_lat_lon_projector
except ImportError:
    from osm_crosswalks import make_lat_lon_projector


def point_in_polygon(x: float, y: float, poly: Sequence[tuple[float, float]]) -> bool:
    """Ray-casting algorithm for point-in-polygon containment."""
    n = len(poly)
    inside = False
    p1x, p1y = poly[0]
    for i in range(1, n + 1):
        p2x, p2y = poly[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside


def _find_carriageway_curb(
    wp: Any,
    valid_road_lanes: tuple[Any, ...],
    setback: float,
) -> tuple[Any, float, Any, list[int]]:
    """Walk outward along the same carriageway to the curb and measure carriageway width.

    In CARLA OpenDRIVE RHT maps, GetRight() moves away from the road centerline
    for both negative (-s/forward) and positive (+s/reverse) lane IDs, whereas
    GetLeft() crosses the centerline (+1 <-> -1). Guard lane sign and visited
    IDs so bidirectional centerlines or cyclic lane links never loop infinitely.
    """
    driving_lane_ids = [wp.lane_id] if wp.lane_type == carla.LaneType.Driving else []
    outermost_lane = wp
    visited_out = {(outermost_lane.road_id, outermost_lane.lane_id)}
    while True:
        nxt = outermost_lane.get_right_lane()
        if (
            nxt is None
            or nxt.lane_id * wp.lane_id <= 0
            or nxt.lane_type not in valid_road_lanes
            or (nxt.road_id, nxt.lane_id) in visited_out
        ):
            break
        outermost_lane = nxt
        visited_out.add((outermost_lane.road_id, outermost_lane.lane_id))
        if outermost_lane.lane_type == carla.LaneType.Driving:
            driving_lane_ids.append(outermost_lane.lane_id)

    carriageway_w = 0.0
    check = outermost_lane
    visited_in: set[tuple[int, int]] = set()
    while check is not None and check.lane_id * wp.lane_id > 0:
        key = (check.road_id, check.lane_id)
        if key in visited_in:
            break
        visited_in.add(key)
        carriageway_w += check.lane_width
        if check.lane_type == carla.LaneType.Driving and check.lane_id not in driving_lane_ids:
            driving_lane_ids.append(check.lane_id)
        nxt = check.get_left_lane()
        if nxt is None or nxt.lane_id * wp.lane_id <= 0:
            break
        check = nxt

    t_coord = -(carriageway_w + setback) if wp.lane_id < 0 else +(carriageway_w + setback)
    outward_v = outermost_lane.transform.get_right_vector()
    curb_pos = outermost_lane.transform.location + outward_v * (
        outermost_lane.lane_width * 0.5 + setback
    )
    return outermost_lane, t_coord, curb_pos, driving_lane_ids


def extract_osm_traffic_signals(
    osm_path: Path | str,
    project_coord_fn: Callable[[float, float], tuple[float, float, float]] | None = None,
    carla_map: Any = None,
    building_polygons: list[list[tuple[float, float]]] | None = None,
) -> list[TrafficSignal]:
    """
    Extracts authentic highway=traffic_signals and crossing=traffic_signals nodes from OSM,
    projects geographic coordinates to simulation coordinates, projects to the nearest road waypoint,
    consolidates multi-lane stop lines into single master vehicular signals per approach,
    and sets lateral curb setback (t_pole) to keep poles outside driving lanes.
    """
    if project_coord_fn is None:
        project_coord_fn = make_lat_lon_projector(carla_map)

    tree = ET.parse(str(osm_path))
    root = tree.getroot()
    signals: list[TrafficSignal] = []

    # Pre-index OSM nodes, HD stop lines, and HD lanes by `here:id` so traffic signals
    # carrying `here:controls:lane_group_id` / `here:controls:lanes` / `here:controls:stop_line`
    # bind directly to their exact controlled corridor approach and stop line.
    osm_nodes_ll: dict[str, tuple[float, float]] = {}
    for n in root.findall("node"):
        nid = n.get("id", "")
        lat_s = n.get("lat")
        lon_s = n.get("lon")
        if nid and lat_s and lon_s:
            osm_nodes_ll[nid] = (float(lat_s), float(lon_s))

    stop_lines_by_hid: dict[str, list[tuple[float, float]]] = {}
    lanes_by_hid: dict[str, tuple[list[tuple[float, float]], str]] = {}
    for w in root.findall("way"):
        wtags = {t.get("k", ""): t.get("v", "") for t in w.findall("tag")}
        hid = wtags.get("here:id", "").strip()
        if not hid:
            continue
        is_sl = wtags.get("road_marking") == "stop_line"
        is_ln = wtags.get("highway") == "lane"
        if not (is_sl or is_ln):
            continue
        pts_xy: list[tuple[float, float]] = []
        for nd in w.findall("nd"):
            ref = nd.get("ref", "")
            if ref in osm_nodes_ll:
                px_w, py_w, _ = project_coord_fn(*osm_nodes_ll[ref])
                pts_xy.append((px_w, py_w))
        if len(pts_xy) < 2:
            continue
        if is_sl:
            stop_lines_by_hid[hid] = pts_xy
        elif is_ln:
            lanes_by_hid[hid] = (pts_xy, wtags.get("here:direction", "forward").strip().lower())

    hw_candidates: list[dict[str, Any]] = []
    ped_candidates: list[dict[str, Any]] = []
    seen_hw_keys: set[Any] = set()
    seen_ped_coords: set[tuple[int, int]] = set()

    for node in root.findall("node"):
        tags = {t.get("k", ""): t.get("v", "") for t in node.findall("tag")}
        is_hw_signal = tags.get("highway") == "traffic_signals"
        is_cr_signal = tags.get("crossing") == "traffic_signals"

        if not (is_hw_signal or is_cr_signal):
            continue

        node_id = node.get("id", "0")
        lat = float(node.get("lat", "0.0"))
        lon = float(node.get("lon", "0.0"))

        proj_x, proj_y, proj_z = project_coord_fn(lat, lon)

        ctrl_lg = tags.get("here:controls:lane_group_id", "").strip()
        ctrl_dir = tags.get("here:controls:direction", "").strip().lower()
        ctrl_lanes = [x.strip() for x in tags.get("here:controls:lanes", "").split(";") if x.strip()]
        ctrl_sl = tags.get("here:controls:stop_line", "").strip()

        # Filter out interior nodes inside buildings (skip when explicit approach target is provided)
        if building_polygons and not ctrl_lg:
            if any(point_in_polygon(proj_x, proj_y, poly) for poly in building_polygons):
                continue

        dir_raw = tags.get("direction", "").strip()
        item = {
            "node_id": node_id,
            "is_hw": is_hw_signal,
            "is_cr": is_cr_signal,
            "proj_pos": (proj_x, proj_y, proj_z),
            "direction": dir_raw,
            "ctrl_lg": ctrl_lg,
            "ctrl_dir": ctrl_dir,
            "ctrl_lanes": ctrl_lanes,
            "ctrl_sl": ctrl_sl,
            "wp": None,
        }

        if carla_map is not None:
            loc = carla.Location(x=proj_x, y=proj_y, z=proj_z)
            wp = carla_map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
            item["wp"] = wp

        if is_hw_signal:
            if ctrl_lg:
                # Preserve distinct controlled approaches even when multiple signal nodes share a junction node
                dedup_key: Any = ("here_ctrl", ctrl_lg, ctrl_dir, ctrl_sl)
            elif dir_raw:
                try:
                    dir_bucket = int(round(float(dir_raw) / 30.0)) % 12
                except ValueError:
                    dir_bucket = -1
                dedup_key = (int(round(proj_x / 3.0)), int(round(proj_y / 3.0)), dir_bucket)
            else:
                dedup_key = (int(round(proj_x / 3.0)), int(round(proj_y / 3.0)))
            if dedup_key not in seen_hw_keys:
                seen_hw_keys.add(dedup_key)
                hw_candidates.append(item)
        else:
            coord_key = (int(round(proj_x / 3.0)), int(round(proj_y / 3.0)))
            if coord_key not in seen_ped_coords:
                seen_ped_coords.add(coord_key)
                ped_candidates.append(item)

    # 1. Process Vehicular Signals: Directional Approach Clustering & Curb Setback
    valid_road_lanes = (
        carla.LaneType.Driving,
        carla.LaneType.Biking,
        carla.LaneType.Shoulder,
        carla.LaneType.Parking,
        carla.LaneType.Restricted,
        carla.LaneType.Bidirectional,
        carla.LaneType.Stop,
    ) if carla_map is not None else ()
    roadway_mask = (
        carla.LaneType.Driving
        | carla.LaneType.Biking
        | carla.LaneType.Shoulder
        | carla.LaneType.Parking
        | carla.LaneType.Restricted
        | carla.LaneType.Bidirectional
        | carla.LaneType.Stop
    ) if carla_map is not None else None

    # Spatial index of non-junction corridor waypoints so OSM highway=traffic_signals nodes
    # located inside intersections snap cleanly to their incoming corridor approach stop line.
    corridor_grid: dict[tuple[int, int], list[Any]] = {}
    if carla_map is not None:
        try:
            for cwp in carla_map.generate_waypoints(2.0):
                if cwp.is_junction or cwp.lane_type != carla.LaneType.Driving:
                    continue
                gx = int(math.floor(cwp.transform.location.x / 25.0))
                gy = int(math.floor(cwp.transform.location.y / 25.0))
                corridor_grid.setdefault((gx, gy), []).append(cwp)
        except Exception:
            corridor_grid = {}

    def _yaw_diff_deg(a: float, b: float) -> float:
        return abs((a - b + 180.0) % 360.0 - 180.0)

    def _find_nearest_corridor_wp(
        tx: float,
        ty: float,
        target_yaw: float | None,
        max_r: float,
        max_yaw_deg: float = 45.0,
        require_approaching: bool = False,
    ) -> Any:
        if not corridor_grid:
            return None
        gx0, gy0 = int(math.floor(tx / 25.0)), int(math.floor(ty / 25.0))
        best_wp = None
        best_score = 1e9
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for cwp in corridor_grid.get((gx0 + dx, gy0 + dy), ()):
                    wx = cwp.transform.location.x
                    wy = cwp.transform.location.y
                    d = math.hypot(wx - tx, wy - ty)
                    if d > max_r:
                        continue
                    wyaw = cwp.transform.rotation.yaw
                    if target_yaw is not None:
                        ad = _yaw_diff_deg(wyaw, target_yaw)
                        if ad > max_yaw_deg:
                            continue
                    else:
                        ad = 0.0
                    if require_approaching:
                        # An approaching lane lies behind (tx, ty) along its travel heading,
                        # so the vector from wp -> (tx, ty) points roughly forward (along >= -4m).
                        fx = math.cos(math.radians(wyaw))
                        fy = math.sin(math.radians(wyaw))
                        along = (tx - wx) * fx + (ty - wy) * fy
                        lateral = abs((tx - wx) * (-fy) + (ty - wy) * fx)
                        if along < -4.0 or lateral > 14.0:
                            continue
                        try:
                            enters_junc = any(nw.is_junction for nw in cwp.next(8.0))
                        except Exception:
                            enters_junc = False
                        score = d + 0.5 * lateral + 0.15 * ad + (0.0 if enters_junc else 8.0)
                    elif target_yaw is not None:
                        score = d + 0.15 * ad
                    else:
                        score = d
                    if score < best_score:
                        best_score = score
                        best_wp = cwp
        return best_wp

    def _resolve_here_controlled_approach(cand_item: dict[str, Any]) -> Any:
        """Uses explicit HERE v5 `here:controls:*` stop-line and lane references when geometrically valid."""
        ctrl_sl = cand_item.get("ctrl_sl", "")
        ctrl_lanes = cand_item.get("ctrl_lanes") or []
        px, py, _ = cand_item["proj_pos"]

        # Compass bearing on the traffic_signals node (0=N, 90=E, 180=S, 270=W -> CARLA yaw = deg - 90)
        node_dir_yaw: float | None = None
        if cand_item.get("direction"):
            try:
                node_dir_yaw = float(cand_item["direction"]) - 90.0
            except ValueError:
                node_dir_yaw = None

        # Compute exact approach heading and exit anchor from geometrically validated controlled lanes.
        # NOTE: HERE HDLM `highway=lane` ways are already oriented in travel direction (pts[0] -> pts[-1])
        # even when `here:direction=backward` (which only indicates opposite direction to the parent lane_group).
        # Never blindly reverse `pts`; instead validate against node_dir_yaw and signal proximity so both
        # travel-ordered HDLM lanes and any reversed datasets work cleanly, while rejecting mis-linked
        # exiting or perpendicular cross-street lanes (e.g. `here:controls:source=nearest_approach`).
        lane_yaws: list[float] = []
        lane_anchors: list[tuple[float, float]] = []
        for lhid in ctrl_lanes:
            entry = lanes_by_hid.get(lhid)
            if entry is None:
                continue
            pts, _ldir = entry
            if len(pts) < 2:
                continue
            ordered = list(pts)
            d_start = math.hypot(ordered[0][0] - px, ordered[0][1] - py)
            d_end = math.hypot(ordered[-1][0] - px, ordered[-1][1] - py)
            # Check travel tangent at exit end
            dx, dy = ordered[-1][0] - ordered[-2][0], ordered[-1][1] - ordered[-2][1]
            seg_l = math.hypot(dx, dy)
            if seg_l <= 1e-4:
                continue
            lyaw = math.degrees(math.atan2(dy, dx))
            if node_dir_yaw is not None:
                ang_fwd = _yaw_diff_deg(lyaw, node_dir_yaw)
                if ang_fwd > 135.0 and d_start < d_end:
                    # Dataset stored backward lane geometry opposite to travel direction -> reverse it
                    ordered = list(reversed(pts))
                    d_start, d_end = d_end, d_start
                    dx, dy = ordered[-1][0] - ordered[-2][0], ordered[-1][1] - ordered[-2][1]
                    seg_l = math.hypot(dx, dy)
                    if seg_l <= 1e-4:
                        continue
                    lyaw = math.degrees(math.atan2(dy, dx))
                    ang_fwd = _yaw_diff_deg(lyaw, node_dir_yaw)
                if ang_fwd > 45.0:
                    # Mis-linked cross-street lane; skip so we fall back to node direction
                    continue
            # Reject exiting lanes that start near the intersection and drive far away from the signal
            if d_end > 22.0 and d_end > d_start + 4.0:
                continue
            lane_yaws.append(lyaw)
            # Pull 1.5 m back from the junction mouth onto the incoming corridor
            pull = min(1.5, seg_l * 0.45)
            lane_anchors.append((ordered[-1][0] - (dx / seg_l) * pull, ordered[-1][1] - (dy / seg_l) * pull))

        target_yaw: float | None = None
        if lane_yaws:
            sx_y = sum(math.cos(math.radians(a)) for a in lane_yaws)
            sy_y = sum(math.sin(math.radians(a)) for a in lane_yaws)
            if math.hypot(sx_y, sy_y) > 1e-4:
                target_yaw = math.degrees(math.atan2(sy_y, sx_y))
        elif node_dir_yaw is not None:
            target_yaw = node_dir_yaw

        # Priority 1: explicit stop-line midpoint
        if ctrl_sl and ctrl_sl in stop_lines_by_hid:
            sl_pts = stop_lines_by_hid[ctrl_sl]
            sx = sum(p[0] for p in sl_pts) / len(sl_pts)
            sy = sum(p[1] for p in sl_pts) / len(sl_pts)
            wp_grid = _find_nearest_corridor_wp(
                sx, sy, target_yaw, max_r=16.0, max_yaw_deg=45.0, require_approaching=True
            )
            if wp_grid is not None:
                return wp_grid
            wp_direct = carla_map.get_waypoint(
                carla.Location(x=sx, y=sy, z=0.0),
                project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
            if (
                wp_direct is not None
                and not wp_direct.is_junction
                and math.hypot(wp_direct.transform.location.x - sx, wp_direct.transform.location.y - sy) <= 8.0
                and (target_yaw is None or _yaw_diff_deg(wp_direct.transform.rotation.yaw, target_yaw) <= 45.0)
            ):
                return wp_direct

        # Priority 2: validated controlled lane approach anchor
        if lane_anchors:
            ax = sum(p[0] for p in lane_anchors) / len(lane_anchors)
            ay = sum(p[1] for p in lane_anchors) / len(lane_anchors)
            wp_grid = _find_nearest_corridor_wp(
                ax, ay, target_yaw, max_r=18.0, max_yaw_deg=45.0, require_approaching=True
            )
            if wp_grid is not None:
                return wp_grid
            wp_direct = carla_map.get_waypoint(
                carla.Location(x=ax, y=ay, z=0.0),
                project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
            if (
                wp_direct is not None
                and not wp_direct.is_junction
                and math.hypot(wp_direct.transform.location.x - ax, wp_direct.transform.location.y - ay) <= 8.0
                and (target_yaw is None or _yaw_diff_deg(wp_direct.transform.rotation.yaw, target_yaw) <= 45.0)
            ):
                return wp_direct

        # Priority 3: signal node position + compass direction -> approaching corridor arm
        if node_dir_yaw is not None:
            wp_grid = _find_nearest_corridor_wp(
                px, py, node_dir_yaw, max_r=30.0, max_yaw_deg=45.0, require_approaching=True
            )
            if wp_grid is not None:
                return wp_grid

        return None

    def _snap_to_corridor_approach(cand_item: dict[str, Any]) -> Any:
        if cand_item.get("ctrl_lg"):
            wp_ctrl = _resolve_here_controlled_approach(cand_item)
            if wp_ctrl is not None:
                return wp_ctrl
        wp_in = cand_item["wp"]
        if wp_in is not None and not wp_in.is_junction:
            return wp_in
        px, py, _ = cand_item["proj_pos"]
        dir_str = cand_item.get("direction", "")
        target_yaw: float | None = None
        if dir_str:
            try:
                # Compass deg (0=N, 90=E, 180=S, 270=W) -> CARLA yaw (0=E, +90=S, -90=N)
                target_yaw = float(dir_str) - 90.0
            except ValueError:
                target_yaw = None
        max_r = 30.0 if target_yaw is not None else 16.0
        wp_app = _find_nearest_corridor_wp(
            px, py, target_yaw, max_r=max_r, max_yaw_deg=45.0, require_approaching=(target_yaw is not None)
        )
        if wp_app is not None:
            return wp_app
        return _find_nearest_corridor_wp(px, py, target_yaw, max_r=max_r, max_yaw_deg=40.0)

    def _find_clear_pole_pos(wp_in: Any, base_setback: float) -> tuple[Any, float, Any, list[int]] | None:
        # Try at wp_in and, if the junction-mouth curb is tight, slightly upstream on the same road.
        cand_wps = [wp_in]
        for back_m in (1.5, 3.0):
            try:
                prevs = wp_in.previous(back_m)
                for pw in prevs:
                    if pw.road_id == wp_in.road_id and not pw.is_junction:
                        cand_wps.append(pw)
                        break
            except Exception:
                pass
        for w_try in cand_wps:
            for sb in (base_setback, base_setback + 0.6, base_setback + 1.3):
                outer_l, t_p, p_pos, drv_ids = _find_carriageway_curb(w_try, valid_road_lanes, setback=sb)
                if roadway_mask is None:
                    return outer_l, t_p, p_pos, drv_ids
                if carla_map.get_waypoint(p_pos, project_to_road=False, lane_type=roadway_mask) is None:
                    return outer_l, t_p, p_pos, drv_ids
        return None

    if carla_map is not None:
        from collections import defaultdict
        hw_groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
        unmapped_hw: list[dict[str, Any]] = []

        for cand in hw_candidates:
            wp = _snap_to_corridor_approach(cand)
            if wp is not None:
                cand["wp"] = wp
                lane_sign = -1 if wp.lane_id < 0 else 1
                hw_groups[(wp.road_id, lane_sign)].append(cand)
            else:
                # Never dump unmapped junction-center nodes in the middle of roadways
                px, py, pz = cand["proj_pos"]
                if carla_map.get_waypoint(carla.Location(px, py, pz), project_to_road=False, lane_type=roadway_mask) is None:
                    unmapped_hw.append(cand)

        for (road_id, lane_sign), c_list in hw_groups.items():
            c_list.sort(key=lambda x: x["wp"].s)
            clusters: list[list[dict[str, Any]]] = []
            cur_cluster = [c_list[0]]
            for item in c_list[1:]:
                if item["wp"].s - cur_cluster[-1]["wp"].s <= 15.0:
                    cur_cluster.append(item)
                else:
                    clusters.append(cur_cluster)
                    cur_cluster = [item]
            clusters.append(cur_cluster)

            for cluster in clusters:
                # Pick stop-line anchor closest to the junction entrance (preferring explicit ctrl_sl):
                # in OpenDRIVE RHT, lane_sign < 0 travels in +s (junction mouth at max s),
                # while lane_sign > 0 travels in -s (junction mouth at min s).
                sl_members = [c for c in cluster if c.get("ctrl_sl")]
                pool = sl_members if sl_members else cluster
                rep = pool[-1] if lane_sign < 0 else pool[0]
                wp = rep["wp"]
                placed = _find_clear_pole_pos(wp, base_setback=0.8)
                if placed is None:
                    continue
                outer_l, t_pole, pole_pos, driving_lane_ids = placed
                wp_s = outer_l.s if outer_l is not None else wp.s

                yaw = wp.transform.rotation.yaw + 90.0
                if yaw > 180.0:
                    yaw -= 360.0
                elif yaw < -180.0:
                    yaw += 360.0

                from_l = min(driving_lane_ids)
                to_l = max(driving_lane_ids)

                model_key = "cantilever_mast" if len(driving_lane_ids) > 1 or wp.lane_width > 3.2 else "vertical_post"
                spec = TRAFFIC_LIGHT_MODELS[model_key]

                signals.append(
                    TrafficSignal(
                        signal_id=f"tl_{rep['node_id']}",
                        node_id=rep["node_id"],
                        road_id=wp.road_id,
                        lane_id=wp.lane_id,
                        from_lane=from_l,
                        to_lane=to_l,
                        s=wp_s,
                        t=t_pole,
                        location=(pole_pos.x, pole_pos.y, pole_pos.z),
                        rotation=(0.0, yaw, 0.0),
                        model_type=model_key,
                        mesh_path=spec["mesh_path"],
                        is_dynamic=True,
                        source="osm",
                        is_pedestrian=False,
                    )
                )

        for cand in unmapped_hw:
            spec = TRAFFIC_LIGHT_MODELS["vertical_post"]
            signals.append(
                TrafficSignal(
                    signal_id=f"tl_{cand['node_id']}",
                    node_id=cand["node_id"],
                    road_id=-1,
                    lane_id=-1,
                    from_lane=-1,
                    to_lane=-1,
                    s=0.0,
                    t=0.0,
                    location=cand["proj_pos"],
                    rotation=(0.0, 0.0, 0.0),
                    model_type="vertical_post",
                    mesh_path=spec["mesh_path"],
                    is_dynamic=True,
                    source="osm",
                    is_pedestrian=False,
                )
            )
    else:
        # Fallback when carla_map is None
        for cand in hw_candidates:
            spec = TRAFFIC_LIGHT_MODELS["cantilever_mast"]
            signals.append(
                TrafficSignal(
                    signal_id=f"tl_{cand['node_id']}",
                    node_id=cand["node_id"],
                    road_id=-1,
                    lane_id=-1,
                    from_lane=-1,
                    to_lane=-1,
                    s=0.0,
                    t=0.0,
                    location=cand["proj_pos"],
                    rotation=(0.0, 0.0, 0.0),
                    model_type="cantilever_mast",
                    mesh_path=spec["mesh_path"],
                    is_dynamic=True,
                    source="osm",
                    is_pedestrian=False,
                )
            )

    # 2. Process Pedestrian Signals
    for cand in ped_candidates:
        wp = _snap_to_corridor_approach(cand) if carla_map is not None else cand["wp"]
        road_id = -1
        lane_id = -1
        s_coord = 0.0
        t_coord = 0.0
        yaw = 0.0
        loc = cand["proj_pos"]

        if wp is not None:
            placed = _find_clear_pole_pos(wp, base_setback=0.55)
            if placed is None:
                continue
            outermost_lane, t_coord, pos, _ = placed
            road_id = wp.road_id
            lane_id = wp.lane_id
            s_coord = wp.s
            loc = (pos.x, pos.y, outermost_lane.transform.location.z)

            yaw = wp.transform.rotation.yaw + 90.0
            if yaw > 180.0:
                yaw -= 360.0
            elif yaw < -180.0:
                yaw += 360.0
        elif carla_map is not None and roadway_mask is not None:
            px, py, pz = loc
            if carla_map.get_waypoint(carla.Location(px, py, pz), project_to_road=False, lane_type=roadway_mask) is not None:
                continue

        spec = TRAFFIC_LIGHT_MODELS["pedestrian_signal"]
        signals.append(
            TrafficSignal(
                signal_id=f"tl_{cand['node_id']}",
                node_id=cand["node_id"],
                road_id=road_id,
                lane_id=lane_id,
                from_lane=lane_id,
                to_lane=lane_id,
                s=s_coord,
                t=t_coord,
                location=loc,
                rotation=(0.0, yaw, 0.0),
                model_type="pedestrian_signal",
                mesh_path=spec["mesh_path"],
                is_dynamic=True,
                source="osm",
                is_pedestrian=True,
            )
        )

    return signals


def inject_signals_into_opendrive(
    xodr_xml: str,
    signals: Sequence[TrafficSignal],
) -> str:
    """
    Ensures that OpenDRIVE XML contains compliant <signals><signal ... /></signals>
    elements for all extracted signals, including controller associations.
    Replaces any raw/unclustered pre-existing traffic light signals.
    """
    root = ET.fromstring(xodr_xml)

    # Clean existing dynamic traffic-light signals while preserving static traffic signs (`dynamic="no"`)
    for road in root.findall("road"):
        sigs_elem = road.find("signals")
        if sigs_elem is not None:
            for sig_el in list(sigs_elem.findall("signal")):
                if sig_el.get("dynamic", "yes") == "yes" or sig_el.get("name", "").startswith("signal:"):
                    sigs_elem.remove(sig_el)
            if len(sigs_elem) == 0:
                road.remove(sigs_elem)

    for ctrl in list(root.findall("controller")):
        root.remove(ctrl)

    roads_by_id: dict[str, ET.Element] = {r.get("id", ""): r for r in root.findall("road")}
    next_ctrl_id = 9000

    for sig in signals:
        if sig.road_id < 0:
            continue
        road_str = str(sig.road_id)
        if road_str not in roads_by_id:
            continue

        sig_id_str = str(sig.signal_id).replace("tl_", "")
        road_elem = roads_by_id[road_str]
        sigs_elem = road_elem.find("signals")
        if sigs_elem is None:
            sigs_elem = ET.SubElement(road_elem, "signals")

        # Vehicular traffic lights use type 1000001 (spawned by ATrafficLightManager)
        # Pedestrian signals use type 1000003 (OpenDRIVE landmark, not spawned as cantilever)
        sig_type = "1000003" if sig.is_pedestrian else "1000001"
        z_offset = "3.0" if sig.is_pedestrian else "5.0"

        signal_elem = ET.SubElement(
            sigs_elem,
            "signal",
            attrib={
                "id": sig_id_str,
                "s": f"{sig.s:.2f}",
                "t": f"{sig.t:.2f}",
                "name": f"signal:{sig_id_str}",
                "dynamic": "yes",
                "orientation": "+",
                "zOffset": z_offset,
                "country": "OpenDRIVE",
                "type": sig_type,
                "subtype": "-1",
                "value": "-1",
                "height": "0.0",
                "width": "0.50",
                "text": "",
                "hOffset": "0.0",
                "pitch": "0.0",
                "roll": "0.0",
            },
        )

        from_l = sig.from_lane if hasattr(sig, "from_lane") and sig.from_lane != -1 else sig.lane_id
        to_l = sig.to_lane if hasattr(sig, "to_lane") and sig.to_lane != -1 else sig.lane_id
        if from_l > to_l:
            from_l, to_l = to_l, from_l

        ET.SubElement(
            signal_elem,
            "validity",
            attrib={
                "fromLane": str(from_l),
                "toLane": str(to_l),
            },
        )

        if not sig.is_pedestrian:
            ctrl_elem = ET.SubElement(
                root,
                "controller",
                attrib={
                    "id": str(next_ctrl_id),
                    "name": f"crtl_{sig_id_str}",
                    "sequence": "0",
                },
            )
            ET.SubElement(
                ctrl_elem,
                "control",
                attrib={
                    "signalId": sig_id_str,
                    "type": "",
                },
            )
            next_ctrl_id += 1

    return ET.tostring(root, encoding="utf-8").decode("utf-8")


def save_traffic_lights_manifest(
    signals: Sequence[TrafficSignal],
    output_path: Path | str,
) -> None:
    """Serializes traffic signals into a structured JSON manifest."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "version": "1.0",
        "counts": {
            "total_signals": len(signals),
            "cantilever_masts": sum(1 for s in signals if s.model_type == "cantilever_mast"),
            "vertical_posts": sum(1 for s in signals if s.model_type == "vertical_post"),
            "pedestrian_signals": sum(1 for s in signals if s.model_type == "pedestrian_signal"),
        },
        "traffic_signals": [s.to_dict() for s in signals],
        "signals": [s.to_dict() for s in signals],
    }

    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_traffic_lights_manifest(json_path: Path | str) -> list[TrafficSignal]:
    """Loads traffic signals from a JSON manifest."""
    path = Path(json_path)
    if not path.is_file():
        return []

    data = json.loads(path.read_text(encoding="utf-8"))
    signals: list[TrafficSignal] = []
    for s_data in data.get("traffic_signals", []):
        signals.append(TrafficSignal.from_dict(s_data))
    return signals


def spawn_physical_traffic_lights(
    world: Any,
    signals: Sequence[TrafficSignal],
    adjust_ground_elevation: bool = True,
) -> list[Any]:
    """
    Spawns physical 3D traffic light static mesh geometry into a live CARLA simulator.
    Ensures downward raycasting snaps the base to the ground.
    """
    if world is None:
        return []

    bp_lib = world.get_blueprint_library()
    mesh_bp = bp_lib.find("static.prop.mesh")
    spawned_actors: list[Any] = []

    for sig in signals:
        mesh_bp.set_attribute("mesh_path", sig.mesh_path)
        loc = carla.Location(x=sig.location[0], y=sig.location[1], z=sig.location[2])

        if adjust_ground_elevation:
            hits = world.cast_ray(loc + carla.Location(z=15.0), loc + carla.Location(z=-10.0))
            if hits:
                loc.z = hits[0].location.z

        rot = carla.Rotation(pitch=sig.rotation[0], yaw=sig.rotation[1], roll=sig.rotation[2])
        tf = carla.Transform(loc, rot)

        actor = world.try_spawn_actor(mesh_bp, tf)
        if actor:
            spawned_actors.append(actor)

    return spawned_actors


def generate_stop_line_meshes(
    signals: Sequence[TrafficSignal],
    carla_map: Any = None,
    stop_bar_depth: float = 0.50,
    z_offset: float = 0.035,
) -> dict[str, Any]:
    """
    Generates procedural 3D physical stop line markings (solid white transverse bars)
    spanning across all approach driving lanes at each vehicular traffic signal.
    """
    sl_verts: list[tuple[float, float, float]] = []
    sl_tris: list[tuple[int, int, int]] = []
    sl_norms: list[tuple[float, float, float]] = []
    sl_uvs: list[tuple[float, float]] = []

    veh_signals = [s for s in signals if s.model_type in ("cantilever_mast", "vertical_post")]
    if not veh_signals:
        return {
            "name": "OSM_Stop_Lines",
            "semantic_label": "RoadLines",
            "material_preset": "crosswalk",
            "enable_collision": False,
            "vertices": [],
            "triangles": [],
            "normals": [],
            "uvs": [],
        }

    processed_lanes: set[tuple[int, int]] = set()
    half_d = stop_bar_depth * 0.5

    for sig in veh_signals:
        if carla_map is not None:
            s_stop = max(0.5, sig.s - 1.5)
            wp = None
            if sig.road_id >= 0 and sig.lane_id != 0:
                try:
                    wp = carla_map.get_waypoint_xodr(sig.road_id, sig.lane_id, s_stop)
                except Exception:
                    wp = None
            if wp is None:
                try:
                    loc = carla.Location(x=sig.location[0], y=sig.location[1], z=sig.location[2])
                    wp = carla_map.get_waypoint(loc, project_to_road=True)
                except Exception:
                    wp = None

            if wp is not None:
                # Do NOT generate stop lines for signals located inside intersections / junctions
                if wp.is_junction:
                    continue
                lanes = [wp]
                curr = wp.get_right_lane()
                while curr and curr.lane_type == carla.LaneType.Driving and curr.lane_id * wp.lane_id > 0:
                    lanes.append(curr)
                    curr = curr.get_right_lane()
                curr = wp.get_left_lane()
                while curr and curr.lane_type == carla.LaneType.Driving and curr.lane_id * wp.lane_id > 0:
                    lanes.insert(0, curr)
                    curr = curr.get_left_lane()

                for l_wp in lanes:
                    lane_key = (l_wp.road_id, l_wp.lane_id)
                    if lane_key in processed_lanes:
                        continue
                    processed_lanes.add(lane_key)

                    cx, cy, cz = l_wp.transform.location.x, l_wp.transform.location.y, l_wp.transform.location.z
                    yaw_rad = math.radians(l_wp.transform.rotation.yaw)
                    tx, ty = math.cos(yaw_rad), math.sin(yaw_rad)
                    nx, ny = -math.sin(yaw_rad), math.cos(yaw_rad)
                    half_w = l_wp.lane_width * 0.5
                    elev_z = cz + z_offset

                    p0 = (cx - half_d * tx - half_w * nx, cy - half_d * ty - half_w * ny, elev_z)
                    p1 = (cx + half_d * tx - half_w * nx, cy + half_d * ty - half_w * ny, elev_z)
                    p2 = (cx + half_d * tx + half_w * nx, cy + half_d * ty + half_w * ny, elev_z)
                    p3 = (cx - half_d * tx + half_w * nx, cy - half_d * ty + half_w * ny, elev_z)

                    idx = len(sl_verts)
                    sl_verts.extend([p0, p1, p2, p3])
                    sl_tris.append((idx, idx + 2, idx + 1))
                    sl_tris.append((idx, idx + 3, idx + 2))
                    sl_norms.extend([(0.0, 0.0, 1.0)] * 4)
                    sl_uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
                continue

        # Fallback without carla_map
        lane_key = (sig.road_id, sig.lane_id)
        if lane_key in processed_lanes:
            continue
        processed_lanes.add(lane_key)

        cx, cy, cz = sig.location
        yaw_rad = math.radians(sig.rotation[1])
        tx, ty = math.cos(yaw_rad), math.sin(yaw_rad)
        nx, ny = -math.sin(yaw_rad), math.cos(yaw_rad)
        half_w = 3.5 * 0.5
        elev_z = cz + z_offset

        p0 = (cx - half_d * tx - half_w * nx, cy - half_d * ty - half_w * ny, elev_z)
        p1 = (cx + half_d * tx - half_w * nx, cy + half_d * ty - half_w * ny, elev_z)
        p2 = (cx + half_d * tx + half_w * nx, cy + half_d * ty + half_w * ny, elev_z)
        p3 = (cx - half_d * tx + half_w * nx, cy - half_d * ty + half_w * ny, elev_z)

        idx = len(sl_verts)
        sl_verts.extend([p0, p1, p2, p3])
        sl_tris.append((idx, idx + 2, idx + 1))
        sl_tris.append((idx, idx + 3, idx + 2))
        sl_norms.extend([(0.0, 0.0, 1.0)] * 4)
        sl_uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

    return {
        "name": "OSM_Stop_Lines",
        "semantic_label": "RoadLines",
        "material_preset": "crosswalk",
        "enable_collision": False,
        "vertices": sl_verts,
        "triangles": sl_tris,
        "normals": sl_norms,
        "uvs": sl_uvs,
    }


def generate_traffic_light_obstacle_geometry(
    traffic_signals: Sequence[TrafficSignal],
    half_width_m: float = 0.25,
    height_m: float = 2.6,
) -> list[tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]]:
    """Constructs signal-pole base solid obstacle boxes for Recast NavMesh compilation."""
    obstacles: list[tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]] = []
    hw = half_width_m
    for sig in traffic_signals:
        cx, cy, cz = sig.location
        z0 = float(cz) - 0.50
        z1 = float(cz) + height_m
        verts = [
            (cx - hw, cy - hw, z0), (cx + hw, cy - hw, z0),
            (cx + hw, cy + hw, z0), (cx - hw, cy + hw, z0),
            (cx - hw, cy - hw, z1), (cx + hw, cy - hw, z1),
            (cx + hw, cy + hw, z1), (cx - hw, cy + hw, z1),
        ]
        tris = [
            (0, 1, 5), (0, 5, 4),
            (1, 2, 6), (1, 6, 5),
            (2, 3, 7), (2, 7, 6),
            (3, 0, 4), (3, 4, 7),
            (4, 6, 5), (4, 7, 6),
        ]
        obstacles.append((verts, tris))
    return obstacles
