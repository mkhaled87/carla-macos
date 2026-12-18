#!/usr/bin/env python3
"""
Procedural Road-Surface Markings Engine for CARLA Map Maker.

Generates crisp, realistic painted pavement markings aligned to the OpenDRIVE
road network:
  - 1.1 Painted Lane Turn Arrows (StVO Zeichen 297 / RMS-1 style):
        Supports both HERE HDLM `highway=lane` + `turn:direction` ways and
        standard OSM `turn:lanes` / `turn:lanes:forward` / `turn:lanes:backward`
        tags for global city coverage.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable, Sequence
import xml.etree.ElementTree as ET

try:
    import carla
except ImportError:
    carla = None  # type: ignore[assignment]

try:
    from Util.MapBuilder.cmesh import write_cmesh_file
    from Util.MapBuilder.osm_crosswalks import make_lat_lon_projector
except ImportError:
    try:
        from cmesh import write_cmesh_file  # type: ignore
    except ImportError:
        write_cmesh_file = None  # type: ignore[assignment]
    try:
        from osm_crosswalks import make_lat_lon_projector  # type: ignore
    except ImportError:
        make_lat_lon_projector = None  # type: ignore[assignment]


@dataclass
class TurnArrowConfig:
    enabled: bool = True
    z_offset_m: float = 0.018          # 1.8 cm above road surface (zero Z-fighting)
    arrow_length_m: float = 4.4        # Standard European approach arrow length
    min_lane_length_m: float = 9.0     # Skip tiny connectors / junction stubs
    lead_setback_m: float = 7.0        # Initial distance upstream of lane end / junction
    second_arrow_min_len_m: float = 48.0
    second_arrow_spacing_m: float = 22.0
    crosswalk_clearance_m: float = 5.5
    stop_line_clearance_m: float = 4.2
    max_lane_snap_dist_m: float = 1.8
    material_preset: str = "marking_white"


@dataclass
class TurnArrowPlacement:
    x: float
    y: float
    z: float
    yaw_deg: float
    lane_width: float
    turn_key: str        # Canonical sorted tuple joined by ';', e.g. "left", "straight;right"
    road_id: int
    lane_id: int
    source_way_id: str = ""
    slope_dz_ds: float = 0.0


def _estimate_lane_slope_dz_ds(wp: Any, step_m: float = 1.5) -> float:
    """
    Computes the exact longitudinal elevation grade `dz / ds` along the waypoint's
    travel direction (`+u`), staying strictly on the same `(road_id, lane_id)` so
    painted arrows and stencils sit 100% flush on steep bridge ramps and grades.
    """
    try:
        rid = int(wp.road_id)
        lid = int(wp.lane_id)
        p_mid = wp.transform.location
        p_fwd = p_mid
        p_bwd = p_mid
        nxts = wp.next(step_m)
        same_n = [w for w in nxts if int(w.road_id) == rid and int(w.lane_id) == lid]
        if same_n:
            p_fwd = same_n[0].transform.location
        prevs = wp.previous(step_m)
        same_p = [w for w in prevs if int(w.road_id) == rid and int(w.lane_id) == lid]
        if same_p:
            p_bwd = same_p[0].transform.location
        dxy = math.hypot(p_fwd.x - p_bwd.x, p_fwd.y - p_bwd.y)
        if dxy < 0.20:
            return 0.0
        slope = (float(p_fwd.z) - float(p_bwd.z)) / dxy
        return max(-0.15, min(0.15, slope))
    except Exception:
        return 0.0


_VALID_TURN_TOKENS = frozenset({
    "left",
    "slight_left",
    "sharp_left",
    "through",
    "straight",
    "slight_right",
    "right",
    "sharp_right",
    "reverse",
})


def canonicalize_turn_direction(raw: str) -> str | None:
    """Normalizes an OSM/HERE turn string into canonical directions joined by ';'."""
    if not raw:
        return None
    parts: set[str] = set()
    for tok in raw.lower().replace("|", ";").split(";"):
        tok = tok.strip()
        if not tok or tok in ("none", "merge_to_left", "merge_to_right"):
            continue
        if tok in ("through", "straight"):
            parts.add("straight")
        elif tok in ("left", "slight_left", "sharp_left"):
            parts.add("left")
        elif tok in ("right", "slight_right", "sharp_right"):
            parts.add("right")
        elif tok == "reverse":
            parts.add("reverse")
    if not parts:
        return None
    # Deterministic ordering: left, straight, right, reverse
    order = ("left", "straight", "right", "reverse")
    ordered = [d for d in order if d in parts]
    return ";".join(ordered)


def _polyline_length(pts: Sequence[tuple[float, float]]) -> float:
    return sum(
        math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        for i in range(len(pts) - 1)
    )


def _sample_from_end(
    pts: Sequence[tuple[float, float]],
    dist_from_end: float,
) -> tuple[float, float, float, float] | None:
    """
    Returns (x, y, tx, ty) at `dist_from_end` meters upstream of `pts[-1]`,
    where (tx, ty) is the unit forward tangent pointing toward `pts[-1]`.
    """
    if len(pts) < 2 or dist_from_end < 0.0:
        return None
    rem = dist_from_end
    for i in range(len(pts) - 1, 0, -1):
        ax, ay = pts[i - 1]
        bx, by = pts[i]
        seg_l = math.hypot(bx - ax, by - ay)
        if seg_l < 1e-6:
            continue
        if rem <= seg_l:
            t = rem / seg_l  # 0 at b, 1 at a
            x = bx - t * (bx - ax)
            y = by - t * (by - ay)
            return (x, y, (bx - ax) / seg_l, (by - ay) / seg_l)
        rem -= seg_l
    return None


def _build_local_arrow_polygons(turn_key: str) -> tuple[list[list[tuple[float, float]]], float]:
    """
    Constructs clean, non-overlapping 2D convex quads/triangles for an elongated
    European-style painted lane arrow in local coordinates:
      u = forward along driving direction (meters, roughly [-2.1, +2.2])
      v = driver's RIGHT (meters, +v right, -v left)
    Returns (polygons, nominal_half_width).
    """
    polys: list[list[tuple[float, float]]] = []
    tokens = set(turn_key.split(";"))
    has_left = "left" in tokens
    has_straight = "straight" in tokens
    has_right = "right" in tokens
    has_reverse = "reverse" in tokens

    def _add_rect(u0: float, u1: float, v0: float, v1: float) -> None:
        polys.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])

    def _add_ribbon(
        centerline: list[tuple[float, float]],
        half_w: float,
    ) -> None:
        """Builds non-overlapping quads along a smooth 2D centerline."""
        n = len(centerline)
        if n < 2:
            return
        left_e: list[tuple[float, float]] = []
        right_e: list[tuple[float, float]] = []
        for i in range(n):
            if i == 0:
                du = centerline[1][0] - centerline[0][0]
                dv = centerline[1][1] - centerline[0][1]
            elif i == n - 1:
                du = centerline[-1][0] - centerline[-2][0]
                dv = centerline[-1][1] - centerline[-2][1]
            else:
                du = centerline[i + 1][0] - centerline[i - 1][0]
                dv = centerline[i + 1][1] - centerline[i - 1][1]
            L = math.hypot(du, dv)
            if L < 1e-6:
                nu, nv = 0.0, 1.0
            else:
                # Perpendicular to (du, dv) in (u, v) plane
                nu, nv = -dv / L, du / L
            u, v = centerline[i]
            left_e.append((u - half_w * nu, v - half_w * nv))
            right_e.append((u + half_w * nu, v + half_w * nv))
        for i in range(n - 1):
            polys.append([left_e[i], right_e[i], right_e[i + 1], left_e[i + 1]])

    def _add_straight_head(u_base: float, u_tip: float, v_center: float, half_w: float) -> None:
        polys.append([
            (u_base, v_center - half_w),
            (u_tip, v_center),
            (u_base, v_center + half_w),
        ])

    def _add_side_branch(
        v_stem: float,
        side_sign: float,  # +1.0 for RIGHT (+v), -1.0 for LEFT (-v)
        u_branch_start: float,
        u_arm: float,
        v_head_base: float,
        v_tip: float,
        shaft_hw: float = 0.145,
        head_u_hw: float = 0.48,
    ) -> None:
        """Adds a smooth curved turn arm + crisp elongated side arrowhead."""
        # Quadratic Bezier emerging tangentially from the vertical stem centerline
        # (u_branch_start, v_stem) -> (u_arm, v_stem) -> (u_arm, v_head_base)
        # so the outer edge flows smoothly with zero shoulder/collar step.
        p0u, p0v = u_branch_start, v_stem
        p1u, p1v = u_arm, v_stem
        p2u, p2v = u_arm, v_head_base
        curve: list[tuple[float, float]] = []
        n_seg = 6
        for k in range(n_seg + 1):
            t = k / n_seg
            mt = 1.0 - t
            cu = mt * mt * p0u + 2.0 * mt * t * p1u + t * t * p2u
            cv = mt * mt * p0v + 2.0 * mt * t * p1v + t * t * p2v
            curve.append((cu, cv))
        _add_ribbon(curve, half_w=shaft_hw)
        # Side-pointing arrowhead
        polys.append([
            (u_arm - head_u_hw, v_head_base),
            (u_arm + head_u_hw, v_head_base),
            (u_arm + 0.08, v_tip),
        ])

    shaft_hw = 0.145

    if has_straight and not has_left and not has_right and not has_reverse:
        # Pure straight arrow (↑)
        _add_rect(-2.15, 0.85, -shaft_hw, shaft_hw)
        _add_straight_head(0.85, 2.20, 0.0, 0.46)
        return polys, 0.50

    if not has_straight and (has_right != has_left) and not has_reverse:
        # Pure right (↱) or pure left (↰) arrow — centered cleanly in lane
        s = 1.0 if has_right else -1.0
        v_stem = -0.34 * s
        # Lower vertical stem
        _add_rect(-2.10, -0.35, v_stem - shaft_hw, v_stem + shaft_hw)
        # Smooth 90-deg curved bend into side arm
        p0u, p0v = -0.35, v_stem
        p1u, p1v = 0.72, v_stem
        p2u, p2v = 0.72, 0.44 * s
        curve: list[tuple[float, float]] = []
        for k in range(7):
            t = k / 6.0
            mt = 1.0 - t
            curve.append((
                mt * mt * p0u + 2.0 * mt * t * p1u + t * t * p2u,
                mt * mt * p0v + 2.0 * mt * t * p1v + t * t * p2v,
            ))
        _add_ribbon(curve, half_w=shaft_hw)
        # Crisp side arrowhead
        polys.append([
            (0.72 - 0.52, 0.44 * s),
            (0.72 + 0.52, 0.44 * s),
            (0.72 + 0.06, 0.96 * s),
        ])
        return polys, 0.96

    if has_straight and (has_right != has_left):
        # Straight + Right (↑↱) or Straight + Left (↰↑)
        s = 1.0 if has_right else -1.0
        v_stem = -0.24 * s
        _add_rect(-2.15, 0.90, v_stem - shaft_hw, v_stem + shaft_hw)
        _add_straight_head(0.90, 2.20, v_stem, 0.42)
        _add_side_branch(
            v_stem=v_stem,
            side_sign=s,
            u_branch_start=-0.95,
            u_arm=0.12,
            v_head_base=0.46 * s,
            v_tip=0.96 * s,
            shaft_hw=0.135,
            head_u_hw=0.44,
        )
        return polys, 0.96

    if has_left and has_right and not has_straight:
        # Left + Right (↰↱)
        _add_rect(-2.10, -0.50, -shaft_hw, shaft_hw)
        for s in (-1.0, 1.0):
            _add_side_branch(
                v_stem=0.0,
                side_sign=s,
                u_branch_start=-0.55,
                u_arm=0.35,
                v_head_base=0.58 * s,
                v_tip=1.02 * s,
                shaft_hw=0.135,
                head_u_hw=0.44,
            )
        return polys, 1.02

    if has_straight and has_left and has_right:
        # Straight + Left + Right (↰↑↱)
        _add_rect(-2.15, 0.95, -shaft_hw, shaft_hw)
        _add_straight_head(0.95, 2.20, 0.0, 0.40)
        for s in (-1.0, 1.0):
            _add_side_branch(
                v_stem=0.0,
                side_sign=s,
                u_branch_start=-0.95,
                u_arm=0.05,
                v_head_base=0.58 * s,
                v_tip=1.02 * s,
                shaft_hw=0.125,
                head_u_hw=0.42,
            )
        return polys, 1.02

    # Fallback / U-turn (reverse)
    v_stem = 0.28
    _add_rect(-2.10, 0.45, v_stem - shaft_hw, v_stem + shaft_hw)
    # 180-deg arch curving left (-v) and back down
    curve = []
    for k in range(9):
        ang = math.pi * (k / 8.0)  # 0 -> pi
        cu = 0.45 + 0.55 * math.sin(ang)
        cv = 0.0 + 0.28 * math.cos(ang)
        curve.append((cu, cv))
    _add_ribbon(curve, half_w=shaft_hw)
    _add_rect(-0.30, 0.45, -0.28 - shaft_hw, -0.28 + shaft_hw)
    polys.append([(-0.30, -0.28 - 0.36), (-0.30, -0.28 + 0.36), (-1.10, -0.28)])
    return polys, 0.70


def extract_turn_arrow_placements(
    osm_path: str | Path,
    carla_map: Any,
    xodr_xml: str | None = None,
    project_coord_fn: Callable[[float, float], tuple[float, float, float]] | None = None,
    config: TurnArrowConfig | None = None,
) -> tuple[list[TurnArrowPlacement], dict[str, Any]]:
    """
    Extracts valid painted turn arrow placements from OSM (HERE HDLM `turn:direction`
    on `highway=lane` ways, with automatic fallback to standard OSM `turn:lanes*`
    tags on highway ways).
    """
    if config is None:
        config = TurnArrowConfig()
    if carla_map is None:
        return [], {"total_arrows": 0}

    osm_file = Path(osm_path)
    if not osm_file.is_file():
        return [], {"total_arrows": 0}

    if project_coord_fn is None and make_lat_lon_projector is not None:
        project_coord_fn = make_lat_lon_projector(carla_map=carla_map, xodr_xml=xodr_xml)
    if project_coord_fn is None:
        return [], {"total_arrows": 0}

    # Parse OSM nodes, HDLM lanes, crosswalks/stop-lines (for clearance), and standard turn:lanes
    nodes_latlon: dict[str, tuple[float, float]] = {}
    hdlm_lanes: list[tuple[str, list[str], dict[str, str]]] = []
    lg_lanes: dict[str, list[dict[str, str]]] = defaultdict(list)
    std_turn_ways: list[tuple[str, list[str], dict[str, str]]] = []

    crosswalk_pts: list[tuple[float, float]] = []
    stopline_pts: list[tuple[float, float]] = []

    for _ev, elem in ET.iterparse(str(osm_file), events=("end",)):
        if elem.tag == "node":
            nid = elem.attrib.get("id", "")
            lat_s = elem.attrib.get("lat")
            lon_s = elem.attrib.get("lon")
            if nid and lat_s and lon_s:
                lat_f, lon_f = float(lat_s), float(lon_s)
                nodes_latlon[nid] = (lat_f, lon_f)
                tags = {t.attrib["k"]: t.attrib["v"] for t in elem.findall("tag")}
                if tags.get("highway") == "crossing":
                    cx, cy, _ = project_coord_fn(lat_f, lon_f)
                    crosswalk_pts.append((cx, cy))
            elem.clear()
        elif elem.tag == "way":
            wid = elem.attrib.get("id", "")
            tags = {t.attrib["k"]: t.attrib["v"] for t in elem.findall("tag")}
            nd_refs = [nd.attrib["ref"] for nd in elem.findall("nd") if nd.attrib.get("ref") in nodes_latlon]

            sl_kind = tags.get("here:stopping_location", "").strip().lower()
            rm_kind = tags.get("road_marking", "").strip().lower()
            if sl_kind == "crosswalk" and len(nd_refs) >= 2:
                la0, lo0 = nodes_latlon[nd_refs[0]]
                la1, lo1 = nodes_latlon[nd_refs[-1]]
                x0, y0, _ = project_coord_fn(la0, lo0)
                x1, y1, _ = project_coord_fn(la1, lo1)
                crosswalk_pts.append((0.5 * (x0 + x1), 0.5 * (y0 + y1)))
            elif (sl_kind == "stop_line" or rm_kind == "stop_line") and len(nd_refs) >= 2:
                la0, lo0 = nodes_latlon[nd_refs[0]]
                la1, lo1 = nodes_latlon[nd_refs[-1]]
                x0, y0, _ = project_coord_fn(la0, lo0)
                x1, y1, _ = project_coord_fn(la1, lo1)
                stopline_pts.append((0.5 * (x0 + x1), 0.5 * (y0 + y1)))

            if tags.get("highway") == "lane" and "turn:direction" in tags and len(nd_refs) >= 2:
                hdlm_lanes.append((wid, nd_refs, tags))
                lg = tags.get("lane_group_id", "")
                if lg:
                    lg_lanes[lg].append(tags)
            elif (
                any(k in tags for k in ("turn:lanes", "turn:lanes:forward", "turn:lanes:backward"))
                and tags.get("highway") not in (None, "lane", "lane_group", "footway", "cycleway")
                and len(nd_refs) >= 2
            ):
                std_turn_ways.append((wid, nd_refs, tags))
            elem.clear()

    # Spatial grids for fast crosswalk & stop-line clearance checks
    cell_sz = 10.0
    cw_grid: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for x, y in crosswalk_pts:
        cw_grid[(int(math.floor(x / cell_sz)), int(math.floor(y / cell_sz)))].append((x, y))
    sl_grid: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for x, y in stopline_pts:
        sl_grid[(int(math.floor(x / cell_sz)), int(math.floor(y / cell_sz)))].append((x, y))

    def _is_clear_of_markings(px: float, py: float) -> bool:
        gx, gy = int(math.floor(px / cell_sz)), int(math.floor(py / cell_sz))
        cw_r2 = config.crosswalk_clearance_m ** 2
        sl_r2 = config.stop_line_clearance_m ** 2
        for ix in (gx - 1, gx, gx + 1):
            for iy in (gy - 1, gy, gy + 1):
                for cx, cy in cw_grid.get((ix, iy), ()):
                    if (px - cx) ** 2 + (py - cy) ** 2 < cw_r2:
                        return False
                for sx, sy in sl_grid.get((ix, iy), ()):
                    if (px - sx) ** 2 + (py - sy) ** 2 < sl_r2:
                        return False
        return True

    placements: list[TurnArrowPlacement] = []
    placed_grid: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    by_type: dict[str, int] = defaultdict(int)
    skipped_stats: dict[str, int] = defaultdict(int)

    def _too_close_to_existing(px: float, py: float, min_d: float = 3.2) -> bool:
        gx, gy = int(math.floor(px / 8.0)), int(math.floor(py / 8.0))
        r2 = min_d * min_d
        for ix in (gx - 1, gx, gx + 1):
            for iy in (gy - 1, gy, gy + 1):
                for ex, ey in placed_grid.get((ix, iy), ()):
                    if (px - ex) ** 2 + (py - ey) ** 2 < r2:
                        return True
        return False

    def _try_place_along_lane(
        pts: list[tuple[float, float]],
        lane_len: float,
        turn_key: str,
        wid: str,
        target_dists: list[float],
    ) -> int:
        added = 0
        for d_start in target_dists:
            if d_start >= lane_len - 2.5:
                continue
            # Try walking slightly further upstream if obstructed by junction / crosswalk / stop line
            placed_one = False
            for extra in (0.0, 2.5, 5.0, 7.5, 10.0):
                d = d_start + extra
                if d >= lane_len - 2.5:
                    break
                sample = _sample_from_end(pts, d)
                if sample is None:
                    break
                sx, sy, tx, ty = sample
                wp = carla_map.get_waypoint(
                    carla.Location(x=sx, y=sy, z=0.0),
                    project_to_road=True,
                    lane_type=carla.LaneType.Driving,
                )
                if wp is None or wp.is_junction:
                    continue
                wloc = wp.transform.location
                if math.hypot(wloc.x - sx, wloc.y - sy) > config.max_lane_snap_dist_m:
                    continue
                wyaw = wp.transform.rotation.yaw
                wrad = math.radians(wyaw)
                if (tx * math.cos(wrad) + ty * math.sin(wrad)) < 0.70:
                    continue
                # Also verify the arrow nose (+2.2 m ahead) is still outside any junction
                nxts = wp.next(2.4)
                if nxts and any(n.is_junction for n in nxts):
                    continue
                if not _is_clear_of_markings(wloc.x, wloc.y):
                    continue
                if _too_close_to_existing(wloc.x, wloc.y):
                    continue

                placements.append(TurnArrowPlacement(
                    x=wloc.x,
                    y=wloc.y,
                    z=wloc.z,
                    yaw_deg=wyaw,
                    lane_width=max(2.0, float(wp.lane_width)),
                    turn_key=turn_key,
                    road_id=int(wp.road_id),
                    lane_id=int(wp.lane_id),
                    source_way_id=wid,
                    slope_dz_ds=_estimate_lane_slope_dz_ds(wp, step_m=1.8),
                ))
                placed_grid[(int(math.floor(wloc.x / 8.0)), int(math.floor(wloc.y / 8.0)))].append((wloc.x, wloc.y))
                by_type[turn_key] += 1
                added += 1
                placed_one = True
                break
            if not placed_one and d_start == target_dists[0]:
                skipped_stats["no_clear_spot"] += 1
        return added

    def _try_place_upstream_from_stub(
        pts: list[tuple[float, float]],
        turn_key: str,
        wid: str,
        max_walk_m: float = 24.0,
    ) -> int:
        """
        When HERE HDLM splits the final <9 m right at an intersection crosswalk into a
        short stub lane group carrying `turn:direction`, walks upstream along connected
        OpenDRIVE predecessor waypoints (`wp.previous(...)`) onto the approach lane
        directly behind the stop line / crosswalk and places the arrow cleanly there.
        """
        if len(pts) < 2:
            return 0
        # Start from the upstream start of the stub (closest to the predecessor approach)
        sx, sy = pts[0]
        ex, ey = pts[-1]
        d_se = math.hypot(ex - sx, ey - sy)
        if d_se < 0.2:
            return 0
        tx, ty = (ex - sx) / d_se, (ey - sy) / d_se

        wp0 = carla_map.get_waypoint(
            carla.Location(x=sx, y=sy, z=0.0),
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        if wp0 is None:
            return 0
        if math.hypot(wp0.transform.location.x - sx, wp0.transform.location.y - sy) > config.max_lane_snap_dist_m:
            return 0
        wrad0 = math.radians(wp0.transform.rotation.yaw)
        if (tx * math.cos(wrad0) + ty * math.sin(wrad0)) < 0.70:
            return 0

        cur = wp0
        walked = 0.0
        step_m = 2.5
        while walked <= max_walk_m:
            if not cur.is_junction:
                wloc = cur.transform.location
                nxts = cur.next(2.4)
                nose_in_junc = bool(nxts and any(n.is_junction for n in nxts))
                if not nose_in_junc and _is_clear_of_markings(wloc.x, wloc.y) and not _too_close_to_existing(wloc.x, wloc.y):
                    placements.append(TurnArrowPlacement(
                        x=wloc.x,
                        y=wloc.y,
                        z=wloc.z,
                        yaw_deg=cur.transform.rotation.yaw,
                        lane_width=max(2.0, float(cur.lane_width)),
                        turn_key=turn_key,
                        road_id=int(cur.road_id),
                        lane_id=int(cur.lane_id),
                        source_way_id=wid,
                        slope_dz_ds=_estimate_lane_slope_dz_ds(cur, step_m=1.8),
                    ))
                    placed_grid[(int(math.floor(wloc.x / 8.0)), int(math.floor(wloc.y / 8.0)))].append((wloc.x, wloc.y))
                    by_type[turn_key] += 1
                    return 1
            prevs = cur.previous(step_m)
            if not prevs:
                break
            # Pick the most straight-aligned predecessor (avoid jumping into a side junction road)
            cur_rad = math.radians(cur.transform.rotation.yaw)
            cx_f, cy_f = math.cos(cur_rad), math.sin(cur_rad)
            best_p = None
            best_dot = 0.82
            for pw in prevs:
                if pw.is_junction or pw.lane_type != carla.LaneType.Driving:
                    continue
                pr = math.radians(pw.transform.rotation.yaw)
                dp = cx_f * math.cos(pr) + cy_f * math.sin(pr)
                if dp > best_dot:
                    best_dot = dp
                    best_p = pw
            if best_p is None:
                break
            cur = best_p
            walked += step_m
        return 0

    # -------------------------------------------------------------------------
    # Path A: HERE HDLM per-lane `turn:direction`
    # -------------------------------------------------------------------------
    if hdlm_lanes:
        # Identify (lane_group_id, here:direction) approaches that have >=1 turning lane
        # AND >=2 same-direction driving/bus lanes so sibling straight lanes are also marked.
        approach_turn_present: set[tuple[str, str]] = set()
        approach_lane_count: dict[tuple[str, str], int] = defaultdict(int)
        for lg, tag_list in lg_lanes.items():
            for t in tag_list:
                if t.get("lane:type") not in ("driving", "bus"):
                    continue
                dkey = (lg, t.get("here:direction", "forward"))
                approach_lane_count[dkey] += 1
                tk = canonicalize_turn_direction(t.get("turn:direction", ""))
                if tk and tk != "straight":
                    approach_turn_present.add(dkey)

        for wid, nd_refs, tags in hdlm_lanes:
            if tags.get("lane:type") not in ("driving", "bus"):
                continue
            turn_key = canonicalize_turn_direction(tags.get("turn:direction", ""))
            if not turn_key:
                continue

            dkey = (tags.get("lane_group_id", ""), tags.get("here:direction", "forward"))
            if turn_key == "straight":
                # Only mark straight arrows on multi-lane approaches alongside turn lanes
                if not (dkey in approach_turn_present and approach_lane_count[dkey] >= 2):
                    continue

            pts = [project_coord_fn(*nodes_latlon[r])[:2] for r in nd_refs]
            lane_len = _polyline_length(pts)
            if lane_len < config.min_lane_length_m:
                if lane_len >= 2.0:
                    if _try_place_upstream_from_stub(pts, turn_key, wid) > 0:
                        continue
                skipped_stats["too_short"] += 1
                continue

            dists = [config.lead_setback_m]
            if lane_len >= config.second_arrow_min_len_m:
                dists.append(config.lead_setback_m + config.second_arrow_spacing_m)
            placed_cnt = _try_place_along_lane(pts, lane_len, turn_key, wid, dists)
            if placed_cnt == 0:
                _try_place_upstream_from_stub(pts, turn_key, wid)

    # -------------------------------------------------------------------------
    # Path B: Standard OSM `turn:lanes*` fallback (for non-HERE OSM maps)
    # -------------------------------------------------------------------------
    elif std_turn_ways:
        for wid, nd_refs, tags in std_turn_ways:
            base_pts = [project_coord_fn(*nodes_latlon[r])[:2] for r in nd_refs]
            way_len = _polyline_length(base_pts)
            if way_len < config.min_lane_length_m:
                continue
            specs: list[tuple[list[tuple[float, float]], str]] = []
            if "turn:lanes" in tags:
                specs.append((base_pts, tags["turn:lanes"]))
            if "turn:lanes:forward" in tags:
                specs.append((base_pts, tags["turn:lanes:forward"]))
            if "turn:lanes:backward" in tags:
                specs.append((list(reversed(base_pts)), tags["turn:lanes:backward"]))

            for pts, raw_spec in specs:
                lane_tokens = [canonicalize_turn_direction(p) for p in raw_spec.split("|")]
                has_non_straight = any(tk and tk != "straight" for tk in lane_tokens)
                if not has_non_straight:
                    continue
                sample = _sample_from_end(pts, config.lead_setback_m)
                if sample is None:
                    continue
                sx, sy, tx, ty = sample
                wp0 = carla_map.get_waypoint(
                    carla.Location(x=sx, y=sy, z=0.0),
                    project_to_road=True,
                    lane_type=carla.LaneType.Driving,
                )
                if wp0 is None or wp0.is_junction:
                    continue
                # Collect same-direction driving lanes left-to-right
                same_dir: list[Any] = [wp0]
                cur = wp0
                while True:
                    ll = cur.get_left_lane()
                    if ll and ll.lane_type == carla.LaneType.Driving and ll.lane_id * wp0.lane_id > 0:
                        same_dir.insert(0, ll)
                        cur = ll
                    else:
                        break
                cur = wp0
                while True:
                    rl = cur.get_right_lane()
                    if rl and rl.lane_type == carla.LaneType.Driving and rl.lane_id * wp0.lane_id > 0:
                        same_dir.append(rl)
                        cur = rl
                    else:
                        break

                if len(same_dir) != len(lane_tokens):
                    continue
                for lwp, tk in zip(same_dir, lane_tokens):
                    if not tk:
                        continue
                    wloc = lwp.transform.location
                    if not _is_clear_of_markings(wloc.x, wloc.y) or _too_close_to_existing(wloc.x, wloc.y):
                        continue
                    placements.append(TurnArrowPlacement(
                        x=wloc.x,
                        y=wloc.y,
                        z=wloc.z,
                        yaw_deg=lwp.transform.rotation.yaw,
                        lane_width=max(2.0, float(lwp.lane_width)),
                        turn_key=tk,
                        road_id=int(lwp.road_id),
                        lane_id=int(lwp.lane_id),
                        source_way_id=wid,
                        slope_dz_ds=_estimate_lane_slope_dz_ds(lwp, step_m=1.8),
                    ))
                    placed_grid[(int(math.floor(wloc.x / 8.0)), int(math.floor(wloc.y / 8.0)))].append((wloc.x, wloc.y))
                    by_type[tk] += 1

    metrics = {
        "total_arrows": len(placements),
        "by_turn_type": dict(sorted(by_type.items())),
        "skipped": dict(skipped_stats),
        "source": "here_hdlm" if hdlm_lanes else ("osm_turn_lanes" if std_turn_ways else "none"),
    }
    return placements, metrics


def build_turn_arrows_geometry(
    placements: Sequence[TurnArrowPlacement],
    config: TurnArrowConfig | None = None,
) -> dict[str, Any]:
    """
    Converts turn arrow placements into a skyward-wound (UE CW) 3D triangle mesh.
    """
    if config is None:
        config = TurnArrowConfig()

    all_verts: list[tuple[float, float, float]] = []
    all_tris: list[tuple[int, int, int]] = []
    all_norms: list[tuple[float, float, float]] = []
    all_uvs: list[tuple[float, float]] = []

    z_off = config.z_offset_m
    len_scale = config.arrow_length_m / 4.4

    # Cache local polygons by turn_key
    poly_cache: dict[str, tuple[list[list[tuple[float, float]]], float]] = {}

    for p in placements:
        if p.turn_key not in poly_cache:
            poly_cache[p.turn_key] = _build_local_arrow_polygons(p.turn_key)
        polys, nom_hw = poly_cache[p.turn_key]

        # Scale width gracefully to stay well inside narrow lanes (max 62% of lane width)
        max_hw = max(0.55, 0.31 * p.lane_width)
        v_scale = min(1.0, max_hw / max(nom_hw, 0.1))
        u_scale = len_scale * min(1.0, max(0.82, v_scale))

        rad = math.radians(p.yaw_deg)
        # CARLA left-handed Z-up: forward = (cos, sin), driver's RIGHT = (-sin, cos)
        fx, fy = math.cos(rad), math.sin(rad)
        rx, ry = -math.sin(rad), math.cos(rad)
        z = p.z + z_off

        for poly in polys:
            n = len(poly)
            if n < 3:
                continue
            base = len(all_verts)
            for u, v in poly:
                us = u * u_scale
                vs = v * v_scale
                wx = p.x + us * fx + vs * rx
                wy = p.y + us * fy + vs * ry
                wz = z + us * p.slope_dz_ds
                all_verts.append((wx, wy, wz))
                all_norms.append((0.0, 0.0, 1.0))
                all_uvs.append((wx * 0.5, wy * 0.5))

            # Fan triangulation with guaranteed skyward (+Z) UE CW winding
            v0 = all_verts[base]
            for k in range(1, n - 1):
                va = all_verts[base + k]
                vb = all_verts[base + k + 1]
                # UE front-face normal for (v0, va, vb) is Cross(vb - v0, va - v0)
                fz = (vb[0] - v0[0]) * (va[1] - v0[1]) - (vb[1] - v0[1]) * (va[0] - v0[0])
                if abs(fz) < 1e-10:
                    continue
                if fz >= 0.0:
                    all_tris.append((base, base + k, base + k + 1))
                else:
                    all_tris.append((base, base + k + 1, base + k))

    return {
        "vertices": all_verts,
        "triangles": all_tris,
        "normals": all_norms,
        "uvs": all_uvs,
    }


def generate_turn_arrows_mesh(
    osm_path: str | Path,
    carla_map: Any,
    xodr_xml: str | None = None,
    output_cmesh_path: Path | str | None = None,
    project_coord_fn: Callable[[float, float], tuple[float, float, float]] | None = None,
    config: TurnArrowConfig | None = None,
) -> dict[str, Any]:
    """End-to-end lane turn arrow generator and optional .cmesh writer."""
    if config is None:
        config = TurnArrowConfig()
    placements, metrics = extract_turn_arrow_placements(
        osm_path=osm_path,
        carla_map=carla_map,
        xodr_xml=xodr_xml,
        project_coord_fn=project_coord_fn,
        config=config,
    )
    geom = build_turn_arrows_geometry(placements, config=config)
    geom["placements"] = placements
    geom["metrics"] = metrics

    if output_cmesh_path is not None and write_cmesh_file is not None and geom["vertices"]:
        out_p = Path(output_cmesh_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        write_cmesh_file(
            out_p,
            vertices=geom["vertices"],
            triangles=geom["triangles"],
            normals=geom["normals"],
            uvs=geom["uvs"],
        )

    return geom


# =============================================================================
# 1.4 Dedicated Bike Lanes (Tinted Asphalt Surface + Bicycle Stencils)
# =============================================================================

@dataclass
class BikeLaneConfig:
    enabled: bool = True
    surface_z_offset_m: float = 0.011     # Below crosswalks (0.015) and stencils (0.020)
    stencil_z_offset_m: float = 0.020
    edge_inset_m: float = 0.06            # Keep OpenDRIVE white lane lines clean & uncovered
    sample_step_m: float = 1.0
    simplify_tol_m: float = 0.03
    stencil_spacing_m: float = 35.0
    min_lane_length_m: float = 6.0
    crosswalk_clearance_m: float = 5.0
    stencil_material_preset: str = "marking_white"


def generate_bike_lane_asphalt_texture(
    output_path: Path | str,
    color_preset: str = "red",
) -> Path:
    """
    Generates a tileable 512x512 weathered cycle-lane asphalt PNG
    (`color_preset="red"` for European oxide-red Radfahrstreifen or
    `color_preset="green"` for emerald green bike lanes).
    """
    import random
    from PIL import Image

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    size = 512
    rng = random.Random(20260401 if color_preset != "green" else 20260402)
    base_rgb = (44, 128, 72) if color_preset == "green" else (134, 56, 50)
    pixels = bytearray(size * size * 3)
    idx = 0
    for _ in range(size * size):
        n = rng.randint(-14, 14)
        speck = rng.randint(0, 18) if rng.random() < 0.08 else 0
        r = max(0, min(255, base_rgb[0] + n + speck))
        g = max(0, min(255, base_rgb[1] + (n * 2) // 3 + speck))
        b = max(0, min(255, base_rgb[2] + (n * 2) // 3 + speck))
        pixels[idx] = r
        pixels[idx + 1] = g
        pixels[idx + 2] = b
        idx += 3
    img = Image.frombytes("RGB", (size, size), bytes(pixels))
    img.save(out, "PNG")
    return out


def _simplify_ribbon_stations(
    stations: list[tuple[float, float, float, float, float, float]],
    tol_xy: float = 0.03,
    tol_z: float = 0.01,
) -> list[tuple[float, float, float, float, float, float]]:
    """
    Douglas-Peucker simplification for a 3D lane ribbon of stations:
    each station is (lx, ly, rx, ry, z, s).
    """
    n = len(stations)
    if n <= 2:
        return list(stations)
    tol2 = tol_xy * tol_xy
    keep = [False] * n
    keep[0] = True
    keep[n - 1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a <= 1:
            continue
        sa, sb = stations[a], stations[b]
        ds = sb[5] - sa[5]
        inv_ds = (1.0 / ds) if ds > 1e-6 else 0.0
        max_e = -1.0
        split = -1
        for k in range(a + 1, b):
            sk = stations[k]
            t = (sk[5] - sa[5]) * inv_ds if inv_ds > 0.0 else (k - a) / (b - a)
            elx = sk[0] - (sa[0] + t * (sb[0] - sa[0]))
            ely = sk[1] - (sa[1] + t * (sb[1] - sa[1]))
            erx = sk[2] - (sa[2] + t * (sb[2] - sa[2]))
            ery = sk[3] - (sa[3] + t * (sb[3] - sa[3]))
            dz = abs(sk[4] - (sa[4] + t * (sb[4] - sa[4])))
            d2 = max(elx * elx + ely * ely, erx * erx + ery * ery)
            if d2 > tol2 or dz > tol_z:
                err = max(math.sqrt(d2) / max(tol_xy, 1e-6), dz / max(tol_z, 1e-6))
                if err > max_e:
                    max_e = err
                    split = k
        if split != -1:
            keep[split] = True
            stack.append((a, split))
            stack.append((split, b))
    return [stations[i] for i in range(n) if keep[i]]


def _append_skyward_poly(
    all_verts: list[tuple[float, float, float]],
    all_tris: list[tuple[int, int, int]],
    all_norms: list[tuple[float, float, float]],
    all_uvs: list[tuple[float, float]],
    poly_uv_local: Sequence[tuple[float, float]],
    cx: float,
    cy: float,
    z: float,
    fx: float,
    fy: float,
    rx: float,
    ry: float,
    u_scale: float = 1.0,
    v_scale: float = 1.0,
    slope_dz_ds: float = 0.0,
) -> None:
    """Appends a convex 2D polygon in local (u=forward, v=right) coords with UE CW skyward winding."""
    n = len(poly_uv_local)
    if n < 3:
        return
    base = len(all_verts)
    for u, v in poly_uv_local:
        us = u * u_scale
        vs = v * v_scale
        wx = cx + us * fx + vs * rx
        wy = cy + us * fy + vs * ry
        wz = z + us * slope_dz_ds
        all_verts.append((wx, wy, wz))
        all_norms.append((0.0, 0.0, 1.0))
        all_uvs.append((wx * 0.5, wy * 0.5))
    v0 = all_verts[base]
    for k in range(1, n - 1):
        va = all_verts[base + k]
        vb = all_verts[base + k + 1]
        fz = (vb[0] - v0[0]) * (va[1] - v0[1]) - (vb[1] - v0[1]) * (va[0] - v0[0])
        if abs(fz) < 1e-10:
            continue
        if fz >= 0.0:
            all_tris.append((base, base + k, base + k + 1))
        else:
            all_tris.append((base, base + k + 1, base + k))


def _build_local_bike_stencil_polygons() -> list[list[tuple[float, float]]]:
    """
    Constructs a crisp side-profile StVO bicycle pictogram + small forward chevron
    in local coordinates (u = forward along lane, v = driver's RIGHT).
    Nominal span: u in [-0.85, +1.05] (1.9 m long), v in [-0.55, +0.55] (1.1 m wide).
    """
    polys: list[list[tuple[float, float]]] = []

    def _add_ring(cu: float, cv: float, r_in: float, r_out: float, segs: int = 14) -> None:
        for i in range(segs):
            a0 = 2.0 * math.pi * i / segs
            a1 = 2.0 * math.pi * (i + 1) / segs
            polys.append([
                (cu + r_in * math.sin(a0), cv + r_in * math.cos(a0)),
                (cu + r_out * math.sin(a0), cv + r_out * math.cos(a0)),
                (cu + r_out * math.sin(a1), cv + r_out * math.cos(a1)),
                (cu + r_in * math.sin(a1), cv + r_in * math.cos(a1)),
            ])

    def _add_bar(u0: float, v0: float, u1: float, v1: float, half_w: float = 0.036) -> None:
        du, dv = u1 - u0, v1 - v0
        L = math.hypot(du, dv)
        if L < 1e-5:
            return
        nu, nv = -dv / L * half_w, du / L * half_w
        polys.append([
            (u0 - nu, v0 - nv),
            (u0 + nu, v0 + nv),
            (u1 + nu, v1 + nv),
            (u1 - nu, v1 - nv),
        ])

    # Side-profile bicycle facing left (-v) so it reads cleanly upright to approaching cyclists/drivers:
    # Wheels at bottom (u = -0.42), rear wheel right (+0.34), front wheel left (-0.34)
    u_wh = -0.42
    v_front, v_rear = -0.34, 0.34
    _add_ring(u_wh, v_front, 0.135, 0.215, segs=14)
    _add_ring(u_wh, v_rear, 0.135, 0.215, segs=14)

    # Frame key joints: bottom bracket, seat post top, head tube top, fork crown
    u_bb, v_bb = -0.40, 0.02
    u_seat, v_seat = 0.04, 0.16
    u_head, v_head = 0.06, -0.20
    # Rear triangle + main diamond
    _add_bar(u_wh, v_rear, u_bb, v_bb, 0.034)
    _add_bar(u_wh, v_rear, u_seat, v_seat, 0.034)
    _add_bar(u_bb, v_bb, u_seat, v_seat, 0.038)
    _add_bar(u_bb, v_bb, u_head, v_head, 0.038)
    _add_bar(u_seat, v_seat, u_head, v_head, 0.036)
    # Front fork & handlebars
    _add_bar(u_wh, v_front, u_head + 0.14, v_head + 0.03, 0.036)
    _add_bar(u_head + 0.14, v_head - 0.07, u_head + 0.14, v_head + 0.10, 0.034)
    # Saddle
    _add_bar(u_seat + 0.06, v_seat - 0.07, u_seat + 0.06, v_seat + 0.11, 0.036)

    # Forward direction arrow / chevron cleanly above bicycle (u in [0.48, 1.05])
    _add_bar(0.46, 0.0, 0.80, 0.0, 0.055)
    polys.append([(0.72, -0.22), (1.06, 0.0), (0.72, 0.22)])

    return polys


def _build_smooth_junction_z_grid(
    carla_map: Any,
    root: ET.Element,
    smooth_iterations: int = 10,
) -> dict[tuple[int, int], list[tuple[float, float, float]]]:
    """
    Mirrors LibCarla's `MeshFactory::MergeAndSmooth` Laplacian elevation smoothing
    across multi-road junctions so junction overlays (bike lanes, lane markings)
    sit flush on the actual rendered road mesh instead of floating on unsmoothed raw Z.
    """
    smooth_z_grid: dict[tuple[int, int], list[tuple[float, float, float]]] = defaultdict(list)
    roads_by_id: dict[str, ET.Element] = {
        r.get("id", ""): r for r in root.findall("road") if r.get("id")
    }
    junc_conn_list: dict[str, list[str]] = defaultdict(list)
    for junc in root.findall("junction"):
        jid = junc.get("id", "")
        if not jid:
            continue
        seen_cr: set[str] = set()
        for conn in junc.findall("connection"):
            cr = conn.get("connectingRoad")
            if cr and cr in roads_by_id and cr not in seen_cr:
                seen_cr.add(cr)
                junc_conn_list[jid].append(cr)

    for jid, crids in junc_conn_list.items():
        if len(crids) < 2:
            continue
        j_verts: list[list[Any]] = []
        z_min_j = 1e9
        z_max_j = -1e9
        lane_mesh_idx = 0
        for crid in crids:
            road_el = roads_by_id[crid]
            rid_i = int(crid)
            rlen = float(road_el.get("length", "0.0"))
            if rlen < 0.5:
                continue
            for ls_el in road_el.findall("./lanes/laneSection"):
                for ln_el in ls_el.findall("./left/lane") + ls_el.findall("./right/lane"):
                    if (ln_el.get("type") or "").lower() == "sidewalk":
                        continue
                    lid_i = int(ln_el.get("id", "0"))
                    if lid_i == 0:
                        continue
                    n_st = max(2, int(math.ceil(rlen / 2.0)))
                    lv: list[list[Any]] = []
                    for si in range(n_st + 1):
                        sv = min(max(float(si) * (rlen / n_st), 0.002), max(0.002, rlen - 0.002))
                        wp_s = carla_map.get_waypoint_xodr(rid_i, lid_i, sv)
                        if wp_s is None or wp_s.lane_width < 0.05:
                            continue
                        loc_s = wp_s.transform.location
                        rad_s = math.radians(wp_s.transform.rotation.yaw)
                        rx_s, ry_s = -math.sin(rad_s), math.cos(rad_s)
                        hw_s = 0.5 * float(wp_s.lane_width)
                        zs_raw = float(loc_s.z)
                        if zs_raw < z_min_j:
                            z_min_j = zs_raw
                        if zs_raw > z_max_j:
                            z_max_j = zs_raw
                        is_st = (si == 0 or si == n_st)
                        lv.append([float(loc_s.x) - hw_s * rx_s, float(loc_s.y) - hw_s * ry_s, zs_raw, lane_mesh_idx, is_st])
                        lv.append([float(loc_s.x) + hw_s * rx_s, float(loc_s.y) + hw_s * ry_s, zs_raw, lane_mesh_idx, is_st])
                    if lv:
                        j_verts.extend(lv)
                        lane_mesh_idx += 1

        if len(j_verts) < 6 or (z_max_j - z_min_j) < 0.015:
            continue

        lgrid: dict[tuple[int, int], list[int]] = defaultdict(list)
        for vi, vv in enumerate(j_verts):
            lgrid[(int(math.floor(vv[0] / 2.5)), int(math.floor(vv[1] / 2.5)))].append(vi)

        nbr_rows: list[tuple[int, list[tuple[int, float]], float]] = []
        for vi, vv in enumerate(j_verts):
            if vv[4]:
                continue
            vx, vy, vz, v_lidx, _ = vv
            gx, gy = int(math.floor(vx / 2.5)), int(math.floor(vy / 2.5))
            cands: list[tuple[float, int]] = []
            for ix in range(gx - 2, gx + 3):
                for iy in range(gy - 2, gy + 3):
                    for vj in lgrid.get((ix, iy), ()):
                        if vj == vi:
                            continue
                        nv = j_verts[vj]
                        dx = vx - nv[0]
                        dy = vy - nv[1]
                        dz = vz - nv[2]
                        d2 = dx * dx + dy * dy + dz * dz
                        if 1e-10 < d2 <= 25.0:
                            cands.append((d2, vj))
            if not cands:
                continue
            cands.sort(key=lambda x: x[0])
            w_list: list[tuple[int, float]] = []
            w_sum = 0.0
            for d2, vj in cands[:20]:
                nv = j_verts[vj]
                w = 1.0 / math.sqrt(d2)
                if nv[3] == v_lidx:
                    w *= 2.0
                    if nv[4]:
                        w *= 2.0
                w_list.append((vj, w))
                w_sum += w
            if w_sum > 0.0:
                nbr_rows.append((vi, w_list, 0.5 / w_sum))

        zs_arr = [vv[2] for vv in j_verts]
        for _ in range(max(1, smooth_iterations)):
            for vi, w_list, sc in nbr_rows:
                zi = zs_arr[vi]
                acc = 0.0
                for vj, w in w_list:
                    acc += (zs_arr[vj] - zi) * w
                zs_arr[vi] = zi + sc * acc

        for vi, vv in enumerate(j_verts):
            sx, sy = vv[0], vv[1]
            smooth_z_grid[(int(math.floor(sx / 3.0)), int(math.floor(sy / 3.0)))].append(
                (sx, sy, zs_arr[vi])
            )

    return smooth_z_grid


def _query_smooth_junction_z(
    smooth_z_grid: dict[tuple[int, int], list[tuple[float, float, float]]],
    junc_z_grid: dict[tuple[int, int], list[tuple[float, float, float, float]]],
    px: float,
    py: float,
    base_z: float,
    max_dz: float = 0.50,
) -> float:
    """
    Evaluates the local smoothed junction asphalt height at (px, py) via tight
    inverse-distance weighting (avoiding uphill max-Z bias on sloped intersections).
    """
    if smooth_z_grid:
        sgx, sgy = int(math.floor(px / 3.0)), int(math.floor(py / 3.0))
        for r_lim in (1.1, 2.0):
            r2_lim = r_lim * r_lim
            idw_n = 0.0
            idw_d = 0.0
            s_max = -1e9
            for ix in (sgx - 1, sgx, sgx + 1):
                for iy in (sgy - 1, sgy, sgy + 1):
                    for sx, sy, sz in smooth_z_grid.get((ix, iy), ()):
                        if abs(sz - base_z) > max_dz:
                            continue
                        d2 = (px - sx) ** 2 + (py - sy) ** 2
                        if d2 <= r2_lim:
                            d = math.sqrt(d2)
                            w = 1.0 / ((d + 0.10) ** 2)
                            idw_n += w * sz
                            idw_d += w
                            if sz > s_max:
                                s_max = sz
            if idw_d > 0.0:
                s_idw = idw_n / idw_d
                # Keep overlays just above local crossing triangles without uphill floating
                return min(0.75 * s_idw + 0.25 * s_max, s_idw + 0.015)

    # Flat/unsmoothed fallback: tight local IDW over nearby junction waypoints (no wide uphill max)
    gx, gy = int(math.floor(px / 4.0)), int(math.floor(py / 4.0))
    idw_n = 0.0
    idw_d = 0.0
    for ix in (gx - 1, gx, gx + 1):
        for iy in (gy - 1, gy, gy + 1):
            for jx, jy, jz, _jhw in junc_z_grid.get((ix, iy), ()):
                if abs(jz - base_z) <= max_dz:
                    d2 = (px - jx) ** 2 + (py - jy) ** 2
                    if d2 <= 2.25:  # r = 1.5 m
                        d = math.sqrt(d2)
                        w = 1.0 / ((d + 0.15) ** 2)
                        idw_n += w * jz
                        idw_d += w
    if idw_d > 0.0:
        return idw_n / idw_d
    return base_z


def generate_bike_lanes_meshes(
    carla_map: Any,
    xodr_xml: str,
    osm_path: str | Path | None = None,
    output_surface_cmesh_path: Path | str | None = None,
    output_stencils_cmesh_path: Path | str | None = None,
    config: BikeLaneConfig | None = None,
    corridor_color_classifier: Any | None = None,
    output_green_surface_cmesh_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Generates clean, lightweight layers for all OpenDRIVE `biking` corridor lanes:
      1. `surface`: weathered oxide-red tinted cycle-lane overlay (simplified shared-vertex strips).
      2. `surface_green` (optional when `corridor_color_classifier` detects green lanes): emerald tinted overlay.
      3. `stencils`: crisp white StVO bicycle pictograms + direction chevrons spaced along lanes.
    """
    if config is None:
        config = BikeLaneConfig()

    surf_v: list[tuple[float, float, float]] = []
    surf_t: list[tuple[int, int, int]] = []
    surf_n: list[tuple[float, float, float]] = []
    surf_uv: list[tuple[float, float]] = []

    green_v: list[tuple[float, float, float]] = []
    green_t: list[tuple[int, int, int]] = []
    green_n: list[tuple[float, float, float]] = []
    green_uv: list[tuple[float, float]] = []
    color_counts: dict[str, int] = {"red": 0, "green": 0, "asphalt": 0}
    color_records: list[dict[str, Any]] = []

    st_v: list[tuple[float, float, float]] = []
    st_t: list[tuple[int, int, int]] = []
    st_n: list[tuple[float, float, float]] = []
    st_uv: list[tuple[float, float]] = []

    if carla_map is None or not xodr_xml:
        return {"surface": {"vertices": [], "triangles": [], "normals": [], "uvs": []},
                "surface_green": {"vertices": [], "triangles": [], "normals": [], "uvs": []},
                "stencils": {"vertices": [], "triangles": [], "normals": [], "uvs": []},
                "color_counts": color_counts,
                "color_records": color_records,
                "metrics": {"corridor_lanes": 0, "total_length_m": 0.0, "stencils_count": 0}}

    # Optional crosswalk locations from OSM so bicycle stencils never overlap zebra stripes
    cw_grid: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    if osm_path and Path(osm_path).is_file() and make_lat_lon_projector is not None:
        proj = make_lat_lon_projector(carla_map=carla_map, xodr_xml=xodr_xml)
        nodes_ll: dict[str, tuple[float, float]] = {}
        for _ev, el in ET.iterparse(str(osm_path), events=("end",)):
            if el.tag == "node":
                nid = el.attrib.get("id", "")
                if nid and "lat" in el.attrib and "lon" in el.attrib:
                    lat_f, lon_f = float(el.attrib["lat"]), float(el.attrib["lon"])
                    nodes_ll[nid] = (lat_f, lon_f)
                    if any(t.attrib.get("k") == "highway" and t.attrib.get("v") == "crossing" for t in el.findall("tag")):
                        cx, cy, _ = proj(lat_f, lon_f)
                        cw_grid[(int(math.floor(cx / 10.0)), int(math.floor(cy / 10.0)))].append((cx, cy))
                el.clear()
            elif el.tag == "way":
                tags = {t.attrib["k"]: t.attrib["v"] for t in el.findall("tag")}
                if tags.get("here:stopping_location", "").strip().lower() == "crosswalk":
                    nds = [nd.attrib["ref"] for nd in el.findall("nd") if nd.attrib.get("ref") in nodes_ll]
                    if len(nds) >= 2:
                        p0 = proj(*nodes_ll[nds[0]])
                        p1 = proj(*nodes_ll[nds[-1]])
                        cx, cy = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
                        cw_grid[(int(math.floor(cx / 10.0)), int(math.floor(cy / 10.0)))].append((cx, cy))
                el.clear()

    def _near_crosswalk(px: float, py: float) -> bool:
        if not cw_grid:
            return False
        gx, gy = int(math.floor(px / 10.0)), int(math.floor(py / 10.0))
        r2 = config.crosswalk_clearance_m ** 2
        for ix in (gx - 1, gx, gx + 1):
            for iy in (gy - 1, gy, gy + 1):
                for cx, cy in cw_grid.get((ix, iy), ()):
                    if (px - cx) ** 2 + (py - cy) ** 2 < r2:
                        return True
        return False

    bike_polys = _build_local_bike_stencil_polygons()
    root = ET.fromstring(xodr_xml)

    # Use CARLA's simulated SmoothJunctions surface so red bike lanes (Radfurten) hug the
    # actual rendered junction asphalt tightly on sloped intersections (no floating/shadows).
    smooth_z_grid = _build_smooth_junction_z_grid(carla_map, root, smooth_iterations=10)
    junc_z_grid: dict[tuple[int, int], list[tuple[float, float, float, float]]] = defaultdict(list)
    for wp_j in carla_map.generate_waypoints(1.5):
        if wp_j.is_junction:
            jl = wp_j.transform.location
            jhw = max(1.5, 0.5 * float(wp_j.lane_width) + 0.6)
            junc_z_grid[(int(math.floor(jl.x / 4.0)), int(math.floor(jl.y / 4.0)))].append(
                (jl.x, jl.y, jl.z, jhw)
            )

    def _junction_asphalt_z(px: float, py: float, base_z: float) -> float:
        return _query_smooth_junction_z(smooth_z_grid, junc_z_grid, px, py, base_z, max_dz=0.50)

    corridor_lanes = 0
    total_len_m = 0.0
    stencils_count = 0

    junction_lanes = 0
    for road in root.findall("road"):
        rid = int(road.get("id", "0"))
        is_junction = int(road.get("junction", "-1")) != -1
        length = float(road.get("length", "0.0"))
        if length < 1.5:
            continue
        ls = road.find("./lanes/laneSection[1]")
        if ls is None:
            continue

        step_m = min(config.sample_step_m, 0.5) if is_junction else config.sample_step_m
        # Tiny deterministic Z separation (<= 1.6 mm) on junction bike lanes prevents
        # Z-fighting where turning and straight-through red Radfurten cross inside a junction,
        # while staying strictly above asphalt (0.000 m) and below crosswalks (0.015 m).
        z_bias = (0.0004 * (rid % 5)) if is_junction else 0.0

        for lane in ls.findall(".//lane"):
            if lane.get("type") != "biking":
                continue
            lid = int(lane.get("id", "0"))
            n_steps = max(2, int(math.ceil(length / max(step_m, 0.25))))
            stations_3d: list[tuple[float, float, float, float, float, float, float]] = []
            for i in range(n_steps + 1):
                s = min(float(i) * (length / n_steps), length)
                s_q = min(max(s, 0.001), max(0.001, length - 0.001))
                wp = carla_map.get_waypoint_xodr(rid, lid, s_q)
                if wp is None or wp.lane_width < 0.12:
                    continue
                loc = wp.transform.location
                rad = math.radians(wp.transform.rotation.yaw)
                rx, ry = -math.sin(rad), math.cos(rad)
                hw = max(0.02, 0.5 * wp.lane_width - config.edge_inset_m)
                lx, ly = loc.x - hw * rx, loc.y - hw * ry
                rx_p, ry_p = loc.x + hw * rx, loc.y + hw * ry
                if is_junction:
                    zl = _junction_asphalt_z(lx, ly, loc.z) + config.surface_z_offset_m + z_bias
                    zr = _junction_asphalt_z(rx_p, ry_p, loc.z) + config.surface_z_offset_m + z_bias
                else:
                    zl = zr = loc.z + config.surface_z_offset_m
                stations_3d.append((lx, ly, zl, rx_p, ry_p, zr, s))

            if len(stations_3d) < 2:
                continue
            if is_junction:
                junction_lanes += 1
            else:
                corridor_lanes += 1
            total_len_m += length

            # 1. Shared-vertex tinted surface strip (preserving per-edge Z on sloped junctions)
            lane_color = "red"
            if corridor_color_classifier is not None:
                try:
                    c_res = corridor_color_classifier(stations_3d)
                    lane_color = c_res.get("color", "red") if isinstance(c_res, dict) else str(c_res)
                    color_counts[lane_color] = color_counts.get(lane_color, 0) + 1
                    mid_st = stations_3d[len(stations_3d) // 2]
                    rec_c = dict(c_res) if isinstance(c_res, dict) else {"color": lane_color}
                    rec_c["road_id"] = rid
                    rec_c["lane_id"] = lid
                    rec_c["center_xy"] = [round(0.5 * (mid_st[0] + mid_st[3]), 1), round(0.5 * (mid_st[1] + mid_st[4]), 1)]
                    color_records.append(rec_c)
                except Exception:
                    lane_color = "red"

            if lane_color != "asphalt":
                if is_junction:
                    simp_3d = stations_3d
                else:
                    flat_st = [(lx, ly, rx_p, ry_p, zl, s) for lx, ly, zl, rx_p, ry_p, _zr, s in stations_3d]
                    simp_flat = _simplify_ribbon_stations(flat_st, tol_xy=config.simplify_tol_m)
                    simp_3d = [(lx, ly, z_p, rx_p, ry_p, z_p, s) for lx, ly, rx_p, ry_p, z_p, s in simp_flat]
                tv = green_v if lane_color == "green" else surf_v
                tt = green_t if lane_color == "green" else surf_t
                tn = green_n if lane_color == "green" else surf_n
                tuv = green_uv if lane_color == "green" else surf_uv
                base_idx = len(tv)
                for lx, ly, zl, rx_p, ry_p, zr, _s in simp_3d:
                    tv.append((lx, ly, zl))
                    tv.append((rx_p, ry_p, zr))
                    tn.append((0.0, 0.0, 1.0))
                    tn.append((0.0, 0.0, 1.0))
                    tuv.append((lx * 0.25, ly * 0.25))
                    tuv.append((rx_p * 0.25, ry_p * 0.25))
                for i in range(len(simp_3d) - 1):
                    i0 = base_idx + 2 * i
                    i1 = base_idx + 2 * i + 1
                    i2 = base_idx + 2 * i + 3
                    i3 = base_idx + 2 * i + 2
                    v0, v1, v2 = tv[i0], tv[i1], tv[i2]
                    fz = (v2[0] - v0[0]) * (v1[1] - v0[1]) - (v2[1] - v0[1]) * (v1[0] - v0[0])
                    if fz >= 0.0:
                        tt.append((i0, i1, i2))
                        tt.append((i0, i2, i3))
                    else:
                        tt.append((i0, i2, i1))
                        tt.append((i0, i3, i2))

            # 2. Periodic StVO white bicycle stencils along corridor (skip inside junctions)
            if is_junction or length < config.min_lane_length_m:
                continue
            # Place first stencil ~6m into the segment (or midpoint if short), then every spacing_m
            if length < 16.0:
                s_samples = [length * 0.5]
            else:
                s_samples = []
                s_cur = 6.5
                while s_cur <= length - 5.5:
                    s_samples.append(s_cur)
                    s_cur += config.stencil_spacing_m

            for s_st in s_samples:
                wp = carla_map.get_waypoint_xodr(rid, lid, s_st)
                if wp is None or wp.is_junction or wp.lane_width < 0.85:
                    continue
                loc = wp.transform.location
                if _near_crosswalk(loc.x, loc.y):
                    continue
                rad = math.radians(wp.transform.rotation.yaw)
                fx, fy = math.cos(rad), math.sin(rad)
                rx, ry = -math.sin(rad), math.cos(rad)
                # Fit bicycle stencil cleanly inside lane width (max 68% of lane width)
                scale = min(1.0, (wp.lane_width * 0.68) / 1.12)
                z_st = loc.z + config.stencil_z_offset_m
                st_slope = _estimate_lane_slope_dz_ds(wp, step_m=1.2)
                for poly in bike_polys:
                    _append_skyward_poly(
                        st_v, st_t, st_n, st_uv, poly,
                        loc.x, loc.y, z_st, fx, fy, rx, ry,
                        u_scale=scale, v_scale=scale,
                        slope_dz_ds=st_slope,
                    )
                stencils_count += 1

    surface_geom = {"vertices": surf_v, "triangles": surf_t, "normals": surf_n, "uvs": surf_uv}
    surface_green_geom = {"vertices": green_v, "triangles": green_t, "normals": green_n, "uvs": green_uv}
    stencils_geom = {"vertices": st_v, "triangles": st_t, "normals": st_n, "uvs": st_uv}

    if output_surface_cmesh_path is not None and write_cmesh_file is not None and surf_v:
        p = Path(output_surface_cmesh_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_cmesh_file(p, vertices=surf_v, triangles=surf_t, normals=surf_n, uvs=surf_uv)

    if output_green_surface_cmesh_path is not None and write_cmesh_file is not None and green_v:
        pg = Path(output_green_surface_cmesh_path)
        pg.parent.mkdir(parents=True, exist_ok=True)
        write_cmesh_file(pg, vertices=green_v, triangles=green_t, normals=green_n, uvs=green_uv)

    if output_stencils_cmesh_path is not None and write_cmesh_file is not None and st_v:
        p = Path(output_stencils_cmesh_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_cmesh_file(p, vertices=st_v, triangles=st_t, normals=st_n, uvs=st_uv)

    return {
        "surface": surface_geom,
        "surface_green": surface_green_geom,
        "stencils": stencils_geom,
        "color_counts": color_counts,
        "color_records": color_records,
        "metrics": {
            "corridor_lanes": corridor_lanes,
            "junction_lanes": junction_lanes,
            "total_length_m": round(total_len_m, 1),
            "stencils_count": stencils_count,
            "surface_verts": len(surf_v),
            "surface_tris": len(surf_t),
            "green_surface_verts": len(green_v),
            "stencils_verts": len(st_v),
            "stencils_tris": len(st_t),
        },
    }


# =============================================================================
# 1.5 Dedicated Bus Lanes ("BUS" Pavement Stencils + Breitstrich Separator)
# =============================================================================

@dataclass
class BusLaneConfig:
    enabled: bool = True
    z_offset_m: float = 0.018
    stencil_spacing_m: float = 42.0
    min_lane_length_m: float = 12.0
    min_lane_width_m: float = 2.2
    breitstrich_width_m: float = 0.24     # German StVO 25cm wide bus-lane divider line
    crosswalk_clearance_m: float = 5.5
    arrow_clearance_m: float = 5.0
    material_preset: str = "marking_white"


def _build_local_bus_text_polygons() -> tuple[list[list[tuple[float, float]]], float]:
    """
    Constructs elongated European StVO/RMS-1 "BUS" pavement stencil lettering
    in local coordinates (u = forward along driving direction, v = driver's RIGHT):
      - B on the left (v in [-0.88, -0.36])
      - U in the center (v in [-0.26, +0.26])
      - S on the right (v in [+0.36, +0.88])
      - Total height along u: [-1.55, +1.55] (3.1 m perspective-stretched)
    Returns (polygons, nominal_half_width = 0.88).
    """
    polys: list[list[tuple[float, float]]] = []

    def _rect(u0: float, u1: float, v0: float, v1: float) -> None:
        polys.append([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])

    u_bot, u_top = -1.55, 1.55
    stroke_v = 0.115   # Vertical stroke thickness (lateral)
    stroke_u = 0.28    # Horizontal stroke thickness (longitudinal, stretched for road perspective)

    # --- Letter 'B' (v in [-0.88, -0.36]) ---
    bl, br = -0.88, -0.36
    bm_u = 0.08  # Middle crossbar slightly above center
    _rect(u_bot, u_top, bl, bl + stroke_v)                     # Left vertical stem
    _rect(u_top - stroke_u, u_top, bl + stroke_v, br - 0.04)   # Top bar
    _rect(bm_u - stroke_u * 0.45, bm_u + stroke_u * 0.45, bl + stroke_v, br - 0.04)  # Middle bar
    _rect(u_bot, u_bot + stroke_u, bl + stroke_v, br - 0.04)   # Bottom bar
    _rect(bm_u + stroke_u * 0.35, u_top - stroke_u * 0.35, br - stroke_v, br)        # Upper right bowl
    _rect(u_bot + stroke_u * 0.35, bm_u - stroke_u * 0.35, br - stroke_v, br)        # Lower right bowl

    # --- Letter 'U' (v in [-0.26, +0.26]) ---
    ul, ur = -0.26, 0.26
    _rect(u_bot + stroke_u, u_top, ul, ul + stroke_v)          # Left stem
    _rect(u_bot + stroke_u, u_top, ur - stroke_v, ur)          # Right stem
    _rect(u_bot, u_bot + stroke_u, ul + 0.03, ur - 0.03)       # Bottom bar

    # --- Letter 'S' (v in [+0.36, +0.88]) ---
    sl, sr = 0.36, 0.88
    sm_u = 0.0
    _rect(u_top - stroke_u, u_top, sl + 0.03, sr)              # Top bar
    _rect(sm_u - stroke_u * 0.45, u_top - stroke_u, sl, sl + stroke_v)   # Upper-left vertical
    _rect(sm_u - stroke_u * 0.45, sm_u + stroke_u * 0.45, sl + stroke_v, sr - stroke_v)  # Center bar
    _rect(u_bot + stroke_u, sm_u + stroke_u * 0.45, sr - stroke_v, sr)   # Lower-right vertical
    _rect(u_bot, u_bot + stroke_u, sl, sr - 0.03)              # Bottom bar

    return polys, 0.88


def generate_bus_lanes_mesh(
    osm_path: str | Path,
    carla_map: Any,
    xodr_xml: str,
    output_cmesh_path: Path | str | None = None,
    avoid_coords: Sequence[tuple[float, float]] | None = None,
    config: BusLaneConfig | None = None,
) -> dict[str, Any]:
    """
    Generates painted "BUS" pavement stencils and thickened StVO Breitstrich
    inner boundary lines for all dedicated bus lanes (`lane:type=bus` in HERE
    HDLM or `bus:lanes*` in standard OSM).
    """
    if config is None:
        config = BusLaneConfig()

    all_v: list[tuple[float, float, float]] = []
    all_t: list[tuple[int, int, int]] = []
    all_n: list[tuple[float, float, float]] = []
    all_uv: list[tuple[float, float]] = []

    osm_file = Path(osm_path)
    if carla_map is None or not xodr_xml or not osm_file.is_file() or make_lat_lon_projector is None:
        return {"vertices": [], "triangles": [], "normals": [], "uvs": [],
                "bus_lanes_metadata": [], "metrics": {"bus_lanes": 0, "stencils_count": 0}}

    proj = make_lat_lon_projector(carla_map=carla_map, xodr_xml=xodr_xml)

    # Parse OSM nodes, bus lane ways, and crosswalk/stop-line locations
    nodes_ll: dict[str, tuple[float, float]] = {}
    bus_ways: list[tuple[str, list[tuple[float, float]]]] = []
    cw_pts: list[tuple[float, float]] = []

    for _ev, el in ET.iterparse(str(osm_file), events=("end",)):
        if el.tag == "node":
            nid = el.attrib.get("id", "")
            if nid and "lat" in el.attrib and "lon" in el.attrib:
                lat_f, lon_f = float(el.attrib["lat"]), float(el.attrib["lon"])
                nodes_ll[nid] = (lat_f, lon_f)
                if any(t.attrib.get("k") == "highway" and t.attrib.get("v") == "crossing" for t in el.findall("tag")):
                    cx, cy, _ = proj(lat_f, lon_f)
                    cw_pts.append((cx, cy))
            el.clear()
        elif el.tag == "way":
            tags = {t.attrib["k"]: t.attrib["v"] for t in el.findall("tag")}
            nds = [nd.attrib["ref"] for nd in el.findall("nd") if nd.attrib.get("ref") in nodes_ll]
            sl_kind = tags.get("here:stopping_location", "").strip().lower()
            if sl_kind in ("crosswalk", "stop_line") and len(nds) >= 2:
                p0 = proj(*nodes_ll[nds[0]])
                p1 = proj(*nodes_ll[nds[-1]])
                cw_pts.append((0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])))
            if tags.get("lane:type") == "bus" and len(nds) >= 2:
                pts = [proj(*nodes_ll[r])[:2] for r in nds]
                bus_ways.append((el.attrib.get("id", ""), pts))
            el.clear()

    # Build fast spatial grids for crosswalks + turn arrows (so "BUS" never overlaps arrows/crosswalks!)
    avoid_grid: dict[tuple[int, int], list[tuple[float, float, float]]] = defaultdict(list)
    for cx, cy in cw_pts:
        avoid_grid[(int(math.floor(cx / 10.0)), int(math.floor(cy / 10.0)))].append((cx, cy, config.crosswalk_clearance_m ** 2))
    if avoid_coords:
        r2_a = config.arrow_clearance_m ** 2
        for ax, ay in avoid_coords:
            avoid_grid[(int(math.floor(ax / 10.0)), int(math.floor(ay / 10.0)))].append((ax, ay, r2_a))

    def _is_clear(px: float, py: float) -> bool:
        gx, gy = int(math.floor(px / 10.0)), int(math.floor(py / 10.0))
        for ix in (gx - 1, gx, gx + 1):
            for iy in (gy - 1, gy, gy + 1):
                for ox, oy, r2 in avoid_grid.get((ix, iy), ()):
                    if (px - ox) ** 2 + (py - oy) ** 2 < r2:
                        return False
        return True

    # Map OSM bus lanes to unique OpenDRIVE (road_id, lane_id) corridor sections
    root_x = ET.fromstring(xodr_xml)
    road_lengths: dict[int, float] = {
        int(r.get("id", "0")): float(r.get("length", "0.0"))
        for r in root_x.findall("road")
        if int(r.get("junction", "-1")) == -1
    }

    bus_road_lanes: set[tuple[int, int]] = set()
    for _wid, pts in bus_ways:
        # Sample midpoint and quartiles to catch any multi-road bus corridor cleanly
        for frac in (0.25, 0.50, 0.75):
            idx = min(len(pts) - 1, max(0, int(round(frac * (len(pts) - 1)))))
            px, py = pts[idx]
            wp = carla_map.get_waypoint(
                carla.Location(x=px, y=py, z=0.0),
                project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
            if wp is None or wp.is_junction:
                continue
            if math.hypot(wp.transform.location.x - px, wp.transform.location.y - py) > 1.8:
                continue
            if wp.lane_width < config.min_lane_width_m:
                continue
            if int(wp.road_id) in road_lengths:
                bus_road_lanes.add((int(wp.road_id), int(wp.lane_id)))

    bus_polys, nom_hw = _build_local_bus_text_polygons()
    bus_meta: list[dict[str, Any]] = []
    stencils_count = 0
    total_len_m = 0.0
    placed_stencils: list[tuple[float, float]] = []

    for rid, lid in sorted(bus_road_lanes):
        length = road_lengths.get(rid, 0.0)
        if length < 3.0:
            continue
        total_len_m += length
        bus_meta.append({"road_id": rid, "lane_id": lid, "length_m": round(length, 1)})

        # 1. Thickened Breitstrich (24cm) white separator along inner (left) edge of bus lane
        #    when an adjacent same-direction driving lane sits to its left.
        wp_mid = carla_map.get_waypoint_xodr(rid, lid, length * 0.5)
        if wp_mid is not None:
            left_adj = wp_mid.get_left_lane()
            has_left_driving = (
                left_adj is not None
                and left_adj.lane_type == carla.LaneType.Driving
                and left_adj.lane_id * lid > 0
            )
            if has_left_driving:
                n_st = max(2, int(math.ceil(length / 1.0)))
                stations: list[tuple[float, float, float, float, float, float]] = []
                half_bw = 0.5 * config.breitstrich_width_m
                for i in range(n_st + 1):
                    s = min(float(i) * (length / n_st), length)
                    s_q = min(max(s, 0.05), max(0.05, length - 0.05))
                    wp = carla_map.get_waypoint_xodr(rid, lid, s_q)
                    if wp is None or wp.lane_width < config.min_lane_width_m:
                        continue
                    loc = wp.transform.location
                    rad = math.radians(wp.transform.rotation.yaw)
                    # Driver's LEFT = (sin(yaw), -cos(yaw))
                    lx_dir, ly_dir = math.sin(rad), -math.cos(rad)
                    ex = loc.x + 0.5 * wp.lane_width * lx_dir
                    ey = loc.y + 0.5 * wp.lane_width * ly_dir
                    stations.append((
                        ex - half_bw * lx_dir, ey - half_bw * ly_dir,
                        ex + half_bw * lx_dir, ey + half_bw * ly_dir,
                        loc.z + config.z_offset_m - 0.001,
                        s,
                    ))
                if len(stations) >= 2:
                    simp = _simplify_ribbon_stations(stations, tol_xy=0.025)
                    base_idx = len(all_v)
                    for p0x, p0y, p1x, p1y, pz, _s in simp:
                        all_v.append((p0x, p0y, pz))
                        all_v.append((p1x, p1y, pz))
                        all_n.append((0.0, 0.0, 1.0))
                        all_n.append((0.0, 0.0, 1.0))
                        all_uv.append((p0x * 0.5, p0y * 0.5))
                        all_uv.append((p1x * 0.5, p1y * 0.5))
                    for i in range(len(simp) - 1):
                        i0 = base_idx + 2 * i
                        i1 = base_idx + 2 * i + 1
                        i2 = base_idx + 2 * i + 3
                        i3 = base_idx + 2 * i + 2
                        v0, v1, v2 = all_v[i0], all_v[i1], all_v[i2]
                        fz = (v2[0] - v0[0]) * (v1[1] - v0[1]) - (v2[1] - v0[1]) * (v1[0] - v0[0])
                        if fz >= 0.0:
                            all_t.append((i0, i1, i2))
                            all_t.append((i0, i2, i3))
                        else:
                            all_t.append((i0, i2, i1))
                            all_t.append((i0, i3, i2))

        # 2. Elongated white "BUS" stencils spaced along the bus lane corridor
        if length < config.min_lane_length_m:
            continue
        if length < 26.0:
            s_cands = [length * 0.5]
        else:
            s_cands = []
            s_cur = 11.0
            while s_cur <= length - 10.0:
                s_cands.append(s_cur)
                s_cur += config.stencil_spacing_m

        for s_base in s_cands:
            for nudge in (0.0, 4.5, -4.5, 9.0, -9.0):
                s_try = s_base + nudge
                if s_try < 4.5 or s_try > length - 4.5:
                    continue
                wp = carla_map.get_waypoint_xodr(rid, lid, s_try)
                if wp is None or wp.is_junction or wp.lane_width < config.min_lane_width_m:
                    continue
                loc = wp.transform.location
                if not _is_clear(loc.x, loc.y):
                    continue
                if any(math.hypot(loc.x - px, loc.y - py) < 12.0 for px, py in placed_stencils):
                    continue
                rad = math.radians(wp.transform.rotation.yaw)
                fx, fy = math.cos(rad), math.sin(rad)
                rx, ry = -math.sin(rad), math.cos(rad)
                v_scale = min(1.0, (wp.lane_width * 0.62) / (2.0 * nom_hw))
                u_scale = min(1.0, max(0.82, v_scale))
                z_st = loc.z + config.z_offset_m
                bus_slope = _estimate_lane_slope_dz_ds(wp, step_m=1.8)
                for poly in bus_polys:
                    _append_skyward_poly(
                        all_v, all_t, all_n, all_uv, poly,
                        loc.x, loc.y, z_st, fx, fy, rx, ry,
                        u_scale=u_scale, v_scale=v_scale,
                        slope_dz_ds=bus_slope,
                    )
                placed_stencils.append((loc.x, loc.y))
                stencils_count += 1
                break

    if output_cmesh_path is not None and write_cmesh_file is not None and all_v:
        p = Path(output_cmesh_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_cmesh_file(p, vertices=all_v, triangles=all_t, normals=all_n, uvs=all_uv)

    return {
        "vertices": all_v,
        "triangles": all_t,
        "normals": all_n,
        "uvs": all_uv,
        "bus_lanes_metadata": bus_meta,
        "metrics": {
            "bus_lanes": len(bus_meta),
            "total_length_m": round(total_len_m, 1),
            "stencils_count": stencils_count,
            "vertices": len(all_v),
            "triangles": len(all_t),
        },
    }


# =============================================================================
# 1.6 Non-Driving Gore & Hatched Island Markings (StVO Zeichen 298 Sperrfläche)
# =============================================================================

@dataclass
class GoreMarkingConfig:
    enabled: bool = True
    z_offset_m: float = 0.017
    border_width_m: float = 0.14        # Crisp white Sperrfläche perimeter frame
    hatch_bar_width_m: float = 0.30     # 30cm diagonal white hatch stripe
    hatch_spacing_m: float = 1.65       # Center-to-center diagonal stripe pitch
    min_width_m: float = 0.65
    max_width_m: float = 6.50
    min_length_m: float = 3.0
    crosswalk_clearance_m: float = 3.5
    material_preset: str = "marking_white"


def _sample_polyline_at_s(
    pts: Sequence[tuple[float, float]],
    cum_s: Sequence[float],
    target_s: float,
) -> tuple[float, float]:
    """Linearly interpolates (x, y) at arc-length `target_s` along a polyline."""
    if target_s <= 0.0:
        return pts[0]
    if target_s >= cum_s[-1]:
        return pts[-1]
    lo, hi = 0, len(cum_s) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if cum_s[mid] <= target_s:
            lo = mid
        else:
            hi = mid
    seg = max(cum_s[hi] - cum_s[lo], 1e-8)
    t = max(0.0, min(1.0, (target_s - cum_s[lo]) / seg))
    return (
        pts[lo][0] + t * (pts[hi][0] - pts[lo][0]),
        pts[lo][1] + t * (pts[hi][1] - pts[lo][1]),
    )


def _cum_arc_lengths(pts: Sequence[tuple[float, float]]) -> list[float]:
    cum = [0.0]
    for i in range(len(pts) - 1):
        cum.append(cum[-1] + math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]))
    return cum


def _append_world_quad_skyward(
    all_v: list[tuple[float, float, float]],
    all_t: list[tuple[int, int, int]],
    all_n: list[tuple[float, float, float]],
    all_uv: list[tuple[float, float]],
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    z: float | Callable[[float, float], float],
) -> None:
    """Appends a world-space 2D quad at scalar or per-vertex height `z` with UE CW skyward (+Z) winding."""
    base = len(all_v)
    is_fn = callable(z)
    for x, y in (p0, p1, p2, p3):
        zv = float(z(x, y)) if is_fn else float(z)
        all_v.append((x, y, zv))
        all_n.append((0.0, 0.0, 1.0))
        all_uv.append((x * 0.5, y * 0.5))
    for ia, ib, ic in ((base, base + 1, base + 2), (base, base + 2, base + 3)):
        va, vb, vc = all_v[ia], all_v[ib], all_v[ic]
        fz = (vc[0] - va[0]) * (vb[1] - va[1]) - (vc[1] - va[1]) * (vb[0] - va[0])
        if abs(fz) < 1e-10:
            continue
        if fz >= 0.0:
            all_t.append((ia, ib, ic))
        else:
            all_t.append((ia, ic, ib))


def generate_gore_markings_mesh(
    osm_path: str | Path,
    carla_map: Any,
    xodr_xml: str,
    output_cmesh_path: Path | str | None = None,
    config: GoreMarkingConfig | None = None,
    island_classifier: Any | None = None,
) -> dict[str, Any]:
    """
    Generates StVO Zeichen 298 (Sperrfläche) white perimeter frames and 45-deg
    diagonal hatched markings on painted non-driving gore wedges and interior
    median islands (`lane:type=non_driving`).

    When `island_classifier` is provided (enabled via `--satellite-islands`),
    each candidate zone is verified against aerial imagery: zones classified as
    physical raised curbed islands (`physical_stone` / `physical_planted`) are
    routed to `result["physical_islands"]` instead of receiving flat painted
    hatch lines.
    """
    if config is None:
        config = GoreMarkingConfig()

    all_v: list[tuple[float, float, float]] = []
    all_t: list[tuple[int, int, int]] = []
    all_n: list[tuple[float, float, float]] = []
    all_uv: list[tuple[float, float]] = []

    osm_file = Path(osm_path)
    if carla_map is None or not xodr_xml or not osm_file.is_file() or make_lat_lon_projector is None:
        return {"vertices": [], "triangles": [], "normals": [], "uvs": [],
                "gore_spots": [], "physical_islands": [], "classification_records": [],
                "metrics": {"gore_zones": 0, "hatch_bars": 0, "physical_islands": 0}}

    proj = make_lat_lon_projector(carla_map=carla_map, xodr_xml=xodr_xml)

    nodes_ll: dict[str, tuple[float, float]] = {}
    bnds_by_lg: dict[str, dict[str, list[tuple[float, float]]]] = defaultdict(dict)
    lg_lanes: dict[str, list[tuple[int, str, str, list[tuple[float, float]], dict[str, str]]]] = defaultdict(list)
    cw_pts: list[tuple[float, float]] = []

    for _ev, el in ET.iterparse(str(osm_file), events=("end",)):
        if el.tag == "node":
            nid = el.attrib.get("id", "")
            if nid and "lat" in el.attrib and "lon" in el.attrib:
                lat_f, lon_f = float(el.attrib["lat"]), float(el.attrib["lon"])
                nodes_ll[nid] = (lat_f, lon_f)
                if any(t.attrib.get("k") == "highway" and t.attrib.get("v") == "crossing" for t in el.findall("tag")):
                    cx, cy, _ = proj(lat_f, lon_f)
                    cw_pts.append((cx, cy))
            el.clear()
        elif el.tag == "way":
            tags = {t.attrib["k"]: t.attrib["v"] for t in el.findall("tag")}
            nds = [nd.attrib["ref"] for nd in el.findall("nd") if nd.attrib.get("ref") in nodes_ll]
            lg = tags.get("lane_group_id", "")
            if tags.get("here:stopping_location", "").strip().lower() == "crosswalk" and len(nds) >= 2:
                p0 = proj(*nodes_ll[nds[0]])
                p1 = proj(*nodes_ll[nds[-1]])
                cw_pts.append((0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])))
            if tags.get("barrier") == "lane_divider" and lg and len(nds) >= 2:
                bnds_by_lg[lg][tags.get("boundary:index", "")] = [proj(*nodes_ll[r])[:2] for r in nds]
            elif tags.get("highway") == "lane" and lg and len(nds) >= 2:
                lg_lanes[lg].append((
                    int(tags.get("lane:index", "0")),
                    tags.get("lane:type", ""),
                    el.attrib.get("id", ""),
                    [proj(*nodes_ll[r])[:2] for r in nds],
                    tags,
                ))
            el.clear()

    cw_grid: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for cx, cy in cw_pts:
        cw_grid[(int(math.floor(cx / 10.0)), int(math.floor(cy / 10.0)))].append((cx, cy))

    def _near_crosswalk(px: float, py: float) -> bool:
        gx, gy = int(math.floor(px / 10.0)), int(math.floor(py / 10.0))
        r2 = config.crosswalk_clearance_m ** 2
        for ix in (gx - 1, gx, gx + 1):
            for iy in (gy - 1, gy, gy + 1):
                for cx, cy in cw_grid.get((ix, iy), ()):
                    if (px - cx) ** 2 + (py - cy) ** 2 < r2:
                        return True
        return False

    gore_zones = 0
    hatch_bars = 0
    gore_spots: list[tuple[float, float, float, str]] = []
    physical_islands: list[dict[str, Any]] = []
    classification_records: list[dict[str, Any]] = []

    for lg, items in lg_lanes.items():
        items.sort(key=lambda x: x[0])
        for pos, (_idx, ltype, wid, pts, tags) in enumerate(items):
            if ltype != "non_driving":
                continue
            bl = bnds_by_lg[lg].get(tags.get("boundary:left", ""))
            br = bnds_by_lg[lg].get(tags.get("boundary:right", ""))
            if not bl or not br or len(bl) < 2 or len(br) < 2:
                continue

            # Orient br consistently with bl
            if math.hypot(bl[0][0] - br[0][0], bl[0][1] - br[0][1]) > math.hypot(bl[0][0] - br[-1][0], bl[0][1] - br[-1][1]):
                br = list(reversed(br))

            cum_l = _cum_arc_lengths(bl)
            cum_r = _cum_arc_lengths(br)
            len_l, len_r = cum_l[-1], cum_r[-1]
            span = 0.5 * (len_l + len_r)
            if span < config.min_length_m:
                continue

            w0 = math.hypot(bl[0][0] - br[0][0], bl[0][1] - br[0][1])
            w1 = math.hypot(bl[-1][0] - br[-1][0], bl[-1][1] - br[-1][1])
            mid_l = _sample_polyline_at_s(bl, cum_l, len_l * 0.5)
            mid_r = _sample_polyline_at_s(br, cum_r, len_r * 0.5)
            wm = math.hypot(mid_l[0] - mid_r[0], mid_l[1] - mid_r[1])
            if wm < config.min_width_m or wm > config.max_width_m:
                continue

            # Qualify as painted gore/island:
            #   (A) interior non_driving between two active lanes, OR
            #   (B) tapering split/merge gore wedge (|w1 - w0| > 0.65m and narrow tip < 1.2m)
            has_left = any(x[1] in ("driving", "bus", "cycling") for x in items[:pos])
            has_right = any(x[1] in ("driving", "bus", "cycling") for x in items[pos + 1:])
            is_interior = has_left and has_right
            is_taper = (abs(w1 - w0) > 0.65) and (min(w0, w1) < 1.2)
            if not (is_interior or is_taper):
                continue

            # Reject if sitting inside an intersection or on a driving lane / raised sidewalk
            mx, my = 0.5 * (mid_l[0] + mid_r[0]), 0.5 * (mid_l[1] + mid_r[1])
            wp_chk = carla_map.get_waypoint(
                carla.Location(x=mx, y=my, z=0.0),
                project_to_road=False,
                lane_type=carla.LaneType.Any,
            )
            if wp_chk is None or wp_chk.is_junction:
                continue
            if wp_chk.lane_type not in (carla.LaneType.Shoulder, carla.LaneType.Median, carla.LaneType.Border):
                continue

            z_mid_hint = float(wp_chk.transform.location.z)
            gore_lane_mask = (
                carla.LaneType.Driving
                | carla.LaneType.Biking
                | carla.LaneType.Shoulder
                | carla.LaneType.Median
                | carla.LaneType.Border
            )

            def _gore_z(px: float, py: float, _z_hint: float = z_mid_hint) -> float:
                wp_v = carla_map.get_waypoint(
                    carla.Location(x=px, y=py, z=_z_hint),
                    project_to_road=True,
                    lane_type=gore_lane_mask,
                )
                if wp_v is not None:
                    return float(wp_v.transform.location.z) + config.z_offset_m
                return _z_hint + config.z_offset_m

            z = _gore_z
            kind_label = "interior_island" if is_interior else "taper_gore"

            if island_classifier is not None:
                cls_info = island_classifier(bl, br, cum_l, cum_r, span, wm)
                cls_label = str(cls_info.get("classification", "painted_gore"))
                poly_outline = [[round(p[0], 2), round(p[1], 2)] for p in (list(bl) + list(reversed(br)))]
                rec_g = {
                    "index": len(classification_records),
                    "kind": kind_label,
                    "center_xy": [round(mx, 2), round(my, 2)],
                    "yaw": round(float(wp_chk.transform.rotation.yaw), 1),
                    "span_m": round(span, 1),
                    "width_m": round(wm, 2),
                    "polygon": poly_outline,
                    **cls_info,
                }
                classification_records.append(rec_g)
                if cls_label != "painted_gore":
                    physical_islands.append({
                        "bl": list(bl),
                        "br": list(br),
                        "cum_l": list(cum_l),
                        "cum_r": list(cum_r),
                        "span": float(span),
                        "width_m": float(wm),
                        "z_hint": float(z_mid_hint),
                        "center_xy": (float(mx), float(my)),
                        "yaw": float(wp_chk.transform.rotation.yaw),
                        "kind": kind_label,
                        "surface_class": cls_label,
                        "metrics": cls_info,
                    })
                    continue

            gore_zones += 1
            gore_spots.append((mx, my, wp_chk.transform.rotation.yaw, kind_label))

            # Helper to get left & right boundary points at normalized fraction f in [0, 1]
            def _lr_at(frac: float) -> tuple[tuple[float, float], tuple[float, float]]:
                f = max(0.0, min(1.0, frac))
                return (
                    _sample_polyline_at_s(bl, cum_l, f * len_l),
                    _sample_polyline_at_s(br, cum_r, f * len_r),
                )

            def _inset_pair(
                pl: tuple[float, float],
                pr: tuple[float, float],
                inset_m: float,
            ) -> tuple[tuple[float, float], tuple[float, float], float]:
                dx, dy = pr[0] - pl[0], pr[1] - pl[1]
                w = math.hypot(dx, dy)
                if w <= 2.0 * inset_m + 0.05:
                    m = (0.5 * (pl[0] + pr[0]), 0.5 * (pl[1] + pr[1]))
                    return m, m, 0.0
                ux, uy = dx / w, dy / w
                return (
                    (pl[0] + inset_m * ux, pl[1] + inset_m * uy),
                    (pr[0] - inset_m * ux, pr[1] - inset_m * uy),
                    w - 2.0 * inset_m,
                )

            # 1. Perimeter white frame along left edge, right edge, and end caps
            n_seg = max(2, int(math.ceil(span / 1.5)))
            bw = config.border_width_m
            prev_l_out = prev_l_in = prev_r_out = prev_r_in = None
            for k in range(n_seg + 1):
                f = k / n_seg
                pl, pr = _lr_at(f)
                dx, dy = pr[0] - pl[0], pr[1] - pl[1]
                w = math.hypot(dx, dy)
                if w < 0.15:
                    prev_l_out = prev_l_in = prev_r_out = prev_r_in = None
                    continue
                ux, uy = dx / w, dy / w
                edge_pad = 0.04
                eff_bw = min(bw, w * 0.35)
                l_out = (pl[0] + edge_pad * ux, pl[1] + edge_pad * uy)
                l_in = (pl[0] + (edge_pad + eff_bw) * ux, pl[1] + (edge_pad + eff_bw) * uy)
                r_out = (pr[0] - edge_pad * ux, pr[1] - edge_pad * uy)
                r_in = (pr[0] - (edge_pad + eff_bw) * ux, pr[1] - (edge_pad + eff_bw) * uy)

                if prev_l_out is not None:
                    mid_px = 0.5 * (l_out[0] + r_out[0])
                    mid_py = 0.5 * (l_out[1] + r_out[1])
                    if not _near_crosswalk(mid_px, mid_py):
                        _append_world_quad_skyward(all_v, all_t, all_n, all_uv, prev_l_out, prev_l_in, l_in, l_out, z)
                        _append_world_quad_skyward(all_v, all_t, all_n, all_uv, prev_r_in, prev_r_out, r_out, r_in, z)
                prev_l_out, prev_l_in, prev_r_out, prev_r_in = l_out, l_in, r_out, r_in

            # End-cap bars at start & end (if wide enough)
            for end_f, step_f in ((0.0, min(0.08, bw / span)), (1.0, -min(0.08, bw / span))):
                pl0, pr0 = _lr_at(end_f)
                pl1, pr1 = _lr_at(end_f + step_f)
                if math.hypot(pr0[0] - pl0[0], pr0[1] - pl0[1]) >= 0.40:
                    mcx, mcy = 0.5 * (pl0[0] + pr0[0]), 0.5 * (pl0[1] + pr0[1])
                    if not _near_crosswalk(mcx, mcy):
                        _append_world_quad_skyward(all_v, all_t, all_n, all_uv, pl0, pr0, pr1, pl1, z)

            # 2. 45-degree diagonal parallel white hatch stripes strictly inside perimeter
            inset_h = bw + 0.04
            hb = config.hatch_bar_width_m
            s_cur = 0.6
            while s_cur < span - 0.6:
                f_l0 = s_cur / span
                pl_c, pr_c = _lr_at(f_l0)
                w_loc = math.hypot(pr_c[0] - pl_c[0], pr_c[1] - pl_c[1])
                if w_loc < 0.55:
                    s_cur += config.hatch_spacing_m
                    continue
                # 45-deg diagonal shear along s: right side shifted ahead by ~0.70 * local_width
                shear = min(0.70 * w_loc, max(0.0, span - s_cur - hb - 0.25))
                s_r0 = s_cur + shear
                s_l1 = min(span - 0.15, s_cur + hb)
                s_r1 = min(span - 0.15, s_r0 + hb)
                if s_r1 <= s_r0 + 0.05 or s_l1 <= s_cur + 0.05:
                    s_cur += config.hatch_spacing_m
                    continue

                al0, ar0 = _lr_at(s_cur / span)
                al1, ar1 = _lr_at(s_l1 / span)
                bl0, br0 = _lr_at(s_r0 / span)
                bl1, br1 = _lr_at(s_r1 / span)

                p_l0, _, wl0 = _inset_pair(al0, ar0, inset_h)
                p_l1, _, wl1 = _inset_pair(al1, ar1, inset_h)
                _, p_r0, wr0 = _inset_pair(bl0, br0, inset_h)
                _, p_r1, wr1 = _inset_pair(bl1, br1, inset_h)

                if wl0 > 0.15 and wl1 > 0.15 and wr0 > 0.15 and wr1 > 0.15:
                    bx = 0.25 * (p_l0[0] + p_l1[0] + p_r0[0] + p_r1[0])
                    by = 0.25 * (p_l0[1] + p_l1[1] + p_r0[1] + p_r1[1])
                    if not _near_crosswalk(bx, by):
                        _append_world_quad_skyward(all_v, all_t, all_n, all_uv, p_l0, p_r0, p_r1, p_l1, z)
                        hatch_bars += 1

                s_cur += config.hatch_spacing_m

    if output_cmesh_path is not None and write_cmesh_file is not None and all_v:
        p = Path(output_cmesh_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_cmesh_file(p, vertices=all_v, triangles=all_t, normals=all_n, uvs=all_uv)

    return {
        "vertices": all_v,
        "triangles": all_t,
        "normals": all_n,
        "uvs": all_uv,
        "gore_spots": gore_spots,
        "physical_islands": physical_islands,
        "classification_records": classification_records,
        "metrics": {
            "gore_zones": gore_zones,
            "physical_islands": len(physical_islands),
            "hatch_bars": hatch_bars,
            "vertices": len(all_v),
            "triangles": len(all_t),
        },
    }


# =============================================================================
# 1.7 Dual-Carriageway Curbed Central Medians (Mittelstreifen)
# =============================================================================

@dataclass
class DividedMedianConfig:
    enabled: bool = True
    sample_step_m: float = 1.5
    min_gap_width_m: float = 0.55       # Minimum clear gap between opposing carriageways
    max_gap_width_m: float = 6.50       # Max gap treated as curbed road median (wider = plaza/promenade)
    min_segment_length_m: float = 2.5
    edge_inset_m: float = 0.05          # Keep carriageway boundary lines clean & uncovered
    deck_elevation_m: float = 0.152     # Matches CARLA's 15.24cm sidewalk curb height
    flush_elevation_m: float = 0.003    # Flush crossing apron under +0.015m zebra stripes
    chamfer_size_m: float = 0.03        # 3cm 45-deg curb bevel
    submerge_depth_m: float = 0.08      # Submerged curb skirt (-8cm)
    crosswalk_cut_half_m: float = 2.6   # Half-width of barrier-free flush crosswalk cut-through
    end_setback_m: float = 0.15         # Tight flush end alignment at road endpoints
    material_preset: str = "sidewalk_tiles"


def _leftmost_road_edge(wp_inner: Any, carla_map: Any) -> tuple[float, float, float, float, float, bool]:
    """
    Steps from an active lane outward along its LEFT side across any left-adjacent
    lanes of the same road (shoulder, biking, sidewalk) to find the true left
    outer boundary point `(ex, ey, ez, lx, ly, has_sidewalk)`.
    """
    rad = math.radians(wp_inner.transform.rotation.yaw)
    lx, ly = math.sin(rad), -math.cos(rad)  # Driver's LEFT in CARLA left-handed Z-up
    probe = wp_inner
    has_sw = False
    visited: set[int] = {int(probe.lane_id)}
    for _ in range(8):
        ll = probe.get_left_lane()
        if ll is None or int(ll.road_id) != int(wp_inner.road_id) or int(ll.lane_id) in visited:
            break
        # Stop if we cross into an opposing driving lane on the same road
        if ll.lane_type == carla.LaneType.Driving and ll.lane_id * wp_inner.lane_id < 0:
            break
        if ll.lane_type == carla.LaneType.Sidewalk:
            has_sw = True
        visited.add(int(ll.lane_id))
        probe = ll
    ploc = probe.transform.location
    hw = 0.5 * probe.lane_width
    # Recompute exact left normal from the outermost left lane
    prad = math.radians(probe.transform.rotation.yaw)
    # Note: opposite-sign non-driving lanes (e.g. lane +1 shoulder on a lane -1 road) have reversed yaw!
    if probe.lane_id * wp_inner.lane_id < 0:
        plx, ply = -math.sin(prad), math.cos(prad)
    else:
        plx, ply = math.sin(prad), -math.cos(prad)
    return (ploc.x + hw * plx, ploc.y + hw * ply, ploc.z, lx, ly, has_sw)


def generate_divided_medians_mesh(
    carla_map: Any,
    xodr_xml: str,
    osm_path: str | Path | None = None,
    output_cmesh_path: Path | str | None = None,
    config: DividedMedianConfig | None = None,
    median_classifier: Any | None = None,
    output_planted_cmesh_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Detects parallel opposing one-way carriageways separated by a 0.55-6.50m
    median gap and builds watertight, curbed paved stone central medians
    (`Mittelstreifen`) with barrier-free flush cut-throughs at crosswalks so
    zebra stripes sit over flush stone instead of bare dirt.
    When `median_classifier` is provided, routes satellite-verified planted
    medians' top decks to `result["planted"]` (with granite/stone curbs intact).
    """
    if config is None:
        config = DividedMedianConfig()

    all_v: list[tuple[float, float, float]] = []
    all_t: list[tuple[int, int, int]] = []
    all_n: list[tuple[float, float, float]] = []
    all_uv: list[tuple[float, float]] = []

    pl_v: list[tuple[float, float, float]] = []
    pl_t: list[tuple[int, int, int]] = []
    pl_n: list[tuple[float, float, float]] = []
    pl_uv: list[tuple[float, float]] = []
    median_records: list[dict[str, Any]] = []
    planted_medians_count = 0

    if carla_map is None or not xodr_xml:
        return {"vertices": [], "triangles": [], "normals": [], "uvs": [],
                "planted": {"vertices": [], "triangles": [], "normals": [], "uvs": []},
                "median_spots": [], "median_records": [],
                "metrics": {"medians": 0, "planted_medians": 0, "total_length_m": 0.0}}

    # Collect crosswalk centers for barrier-free flush cut-throughs
    cw_pts: list[tuple[float, float]] = []
    if osm_path and Path(osm_path).is_file() and make_lat_lon_projector is not None:
        proj = make_lat_lon_projector(carla_map=carla_map, xodr_xml=xodr_xml)
        nodes_ll: dict[str, tuple[float, float]] = {}
        for _ev, el in ET.iterparse(str(osm_path), events=("end",)):
            if el.tag == "node":
                nid = el.attrib.get("id", "")
                if nid and "lat" in el.attrib and "lon" in el.attrib:
                    lat_f, lon_f = float(el.attrib["lat"]), float(el.attrib["lon"])
                    nodes_ll[nid] = (lat_f, lon_f)
                    if any(t.attrib.get("k") == "highway" and t.attrib.get("v") == "crossing" for t in el.findall("tag")):
                        cx, cy, _ = proj(lat_f, lon_f)
                        cw_pts.append((cx, cy))
                el.clear()
            elif el.tag == "way":
                tags = {t.attrib["k"]: t.attrib["v"] for t in el.findall("tag")}
                if tags.get("here:stopping_location", "").strip().lower() == "crosswalk":
                    nds = [nd.attrib["ref"] for nd in el.findall("nd") if nd.attrib.get("ref") in nodes_ll]
                    if len(nds) >= 2:
                        p0 = proj(*nodes_ll[nds[0]])
                        p1 = proj(*nodes_ll[nds[-1]])
                        cw_pts.append((0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])))
                el.clear()

    cw_grid: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for cx, cy in cw_pts:
        cw_grid[(int(math.floor(cx / 10.0)), int(math.floor(cy / 10.0)))].append((cx, cy))

    def _is_in_crosswalk(px: float, py: float, fx: float, fy: float) -> bool:
        """
        Checks if a crosswalk spans across this divided carriageway at `(px, py)`
        using anisotropic road-aligned clearance (within `crosswalk_cut_half_m`
        longitudinally along `(fx, fy)` and within `14 m` laterally across lanes).
        """
        if not cw_grid:
            return False
        rx_c, ry_c = -fy, fx
        gx, gy = int(math.floor(px / 10.0)), int(math.floor(py / 10.0))
        for ix in (gx - 2, gx - 1, gx, gx + 1, gx + 2):
            for iy in (gy - 2, gy - 1, gy, gy + 1, gy + 2):
                for cx, cy in cw_grid.get((ix, iy), ()):
                    dx, dy = cx - px, cy - py
                    if abs(dx * fx + dy * fy) <= config.crosswalk_cut_half_m and abs(dx * rx_c + dy * ry_c) <= 14.0:
                        return True
        return False

    # Identify all one-way corridor roads (len >= min_segment_length_m)
    root = ET.fromstring(xodr_xml)
    one_way_roads: list[tuple[int, float, int]] = []
    for r in root.findall("road"):
        if int(r.get("junction", "-1")) != -1:
            continue
        rid = int(r.get("id", "0"))
        L = float(r.get("length", "0.0"))
        if L < config.min_segment_length_m:
            continue
        ls = r.find("./lanes/laneSection[1]")
        if ls is None:
            continue
        drv = [
            int(l.get("id", "0"))
            for l in ls.findall(".//lane")
            if l.get("type") == "driving" and l.get("id", "0").lstrip("-").isdigit()
        ]
        if not drv:
            continue
        if all(d < 0 for d in drv):
            one_way_roads.append((rid, L, max(drv)))  # lane -1 is leftmost
        elif all(d > 0 for d in drv):
            one_way_roads.append((rid, L, min(drv)))  # lane +1 is leftmost

    roadway_mask = (
        carla.LaneType.Driving
        | carla.LaneType.Biking
        | carla.LaneType.Sidewalk
    )

    def _append_oriented_quad_3d(
        q0: tuple[float, float, float],
        q1: tuple[float, float, float],
        q2: tuple[float, float, float],
        q3: tuple[float, float, float],
        norm: tuple[float, float, float],
        uvs_q: list[tuple[float, float]],
        target: tuple[list, list, list, list] | None = None,
    ) -> None:
        tv, tt, tn, tuv = target if target is not None else (all_v, all_t, all_n, all_uv)
        b = len(tv)
        tv.extend([q0, q1, q2, q3])
        tn.extend([norm] * 4)
        tuv.extend(uvs_q)
        e1 = (q2[0] - q0[0], q2[1] - q0[1], q2[2] - q0[2])
        e2 = (q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2])
        fx = e1[1] * e2[2] - e1[2] * e2[1]
        fy = e1[2] * e2[0] - e1[0] * e2[2]
        fz = e1[0] * e2[1] - e1[1] * e2[0]
        if (fx * norm[0] + fy * norm[1] + fz * norm[2]) >= 0.0:
            tt.append((b, b + 1, b + 2))
            tt.append((b, b + 2, b + 3))
        else:
            tt.append((b, b + 2, b + 1))
            tt.append((b, b + 3, b + 2))

    def _emit_median_strip(
        run_pts: list[tuple[float, float, float, float, float, float, bool]],
        is_planted: bool = False,
    ) -> float:
        """
        Emits a watertight curbed stone median strip from a continuous run of
        `(ax, ay, bx, by, z_ground, s, is_flush)` stations.
        Raised stations sit at `+deck_elevation_m` with 45-deg beveled curbs + skirts;
        crosswalk flush stations sit at `+flush_elevation_m` cleanly beneath zebra stripes.
        """
        if len(run_pts) < 2:
            return 0.0
        span = run_pts[-1][5] - run_pts[0][5]
        if span < 0.8:
            return 0.0

        # Split into sub-runs of contiguous raised vs flush (crosswalk) spans
        # so raised segments get clean beveled curbs & transverse end caps!
        sub_runs: list[tuple[bool, list[tuple[float, float, float, float, float, float]]]] = []
        cur_flush = run_pts[0][6]
        cur_buf: list[tuple[float, float, float, float, float, float]] = [run_pts[0][:6]]
        for pt in run_pts[1:]:
            if pt[6] != cur_flush:
                # Duplicate boundary station into both sub-runs so there's zero seam gap
                cur_buf.append(pt[:6])
                sub_runs.append((cur_flush, cur_buf))
                cur_flush = pt[6]
                cur_buf = [pt[:6]]
            else:
                cur_buf.append(pt[:6])
        if len(cur_buf) >= 2:
            sub_runs.append((cur_flush, cur_buf))

        B = config.chamfer_size_m
        z_bot_off = -config.submerge_depth_m

        for is_flush, raw_sub in sub_runs:
            if len(raw_sub) < 2:
                continue
            sub = _simplify_ribbon_stations(raw_sub, tol_xy=0.03)
            m = len(sub)
            if m < 2:
                continue
            z_off = config.flush_elevation_m if is_flush else config.deck_elevation_m

            for i in range(m - 1):
                a0x, a0y, b0x, b0y, z0, s0 = sub[i]
                a1x, a1y, b1x, b1y, z1, s1 = sub[i + 1]

                # Cross vectors from A -> B
                ab0x, ab0y = b0x - a0x, b0y - a0y
                w0 = math.hypot(ab0x, ab0y)
                ab1x, ab1y = b1x - a1x, b1y - a1y
                w1 = math.hypot(ab1x, ab1y)
                if w0 < 0.20 or w1 < 0.20:
                    continue
                u0x, u0y = ab0x / w0, ab0y / w0
                u1x, u1y = ab1x / w1, ab1y / w1

                zt0, zt1 = z0 + z_off, z1 + z_off
                zb0, zb1 = z0 + z_bot_off, z1 + z_bot_off

                if is_flush:
                    # Flush stone apron cleanly underneath zebra stripes (zero curb bump)
                    _append_oriented_quad_3d(
                        (a0x, a0y, zt0), (b0x, b0y, zt0), (b1x, b1y, zt1), (a1x, a1y, zt1),
                        (0.0, 0.0, 1.0),
                        [(s0 * 0.5, 0.0), (s0 * 0.5, w0 * 0.5), (s1 * 0.5, w1 * 0.5), (s1 * 0.5, 0.0)],
                    )
                else:
                    # Raised curbed stone median: top deck + both 45-deg chamfers + vertical curb skirts
                    b_eff0 = min(B, w0 * 0.2)
                    b_eff1 = min(B, w1 * 0.2)
                    at0 = (a0x + b_eff0 * u0x, a0y + b_eff0 * u0y, zt0)
                    at1 = (a1x + b_eff1 * u1x, a1y + b_eff1 * u1y, zt1)
                    bt0 = (b0x - b_eff0 * u0x, b0y - b_eff0 * u0y, zt0)
                    bt1 = (b1x - b_eff1 * u1x, b1y - b_eff1 * u1y, zt1)

                    ac0 = (a0x, a0y, zt0 - b_eff0)
                    ac1 = (a1x, a1y, zt1 - b_eff1)
                    bc0 = (b0x, b0y, zt0 - b_eff0)
                    bc1 = (b1x, b1y, zt1 - b_eff1)

                    ab_bot0 = (a0x, a0y, zb0)
                    ab_bot1 = (a1x, a1y, zb1)
                    bb_bot0 = (b0x, b0y, zb0)
                    bb_bot1 = (b1x, b1y, zb1)

                    # Top deck (stone or satellite-verified planted grass inset inside 14cm granite borders)
                    if is_planted and w0 > 0.55 and w1 > 0.55:
                        rim0 = min(0.14, (w0 - 2.0 * b_eff0) * 0.25)
                        rim1 = min(0.14, (w1 - 2.0 * b_eff1) * 0.25)
                        ai0 = (a0x + (b_eff0 + rim0) * u0x, a0y + (b_eff0 + rim0) * u0y, zt0)
                        ai1 = (a1x + (b_eff1 + rim1) * u1x, a1y + (b_eff1 + rim1) * u1y, zt1)
                        bi0 = (b0x - (b_eff0 + rim0) * u0x, b0y - (b_eff0 + rim0) * u0y, zt0)
                        bi1 = (b1x - (b_eff1 + rim1) * u1x, b1y - (b_eff1 + rim1) * u1y, zt1)
                        # Stone/curb outer rims on both sides
                        _append_oriented_quad_3d(
                            at0, ai0, ai1, at1, (0.0, 0.0, 1.0),
                            [(s0 * 0.5, 0.0), (s0 * 0.5, 0.25), (s1 * 0.5, 0.25), (s1 * 0.5, 0.0)],
                        )
                        _append_oriented_quad_3d(
                            bi0, bt0, bt1, bi1, (0.0, 0.0, 1.0),
                            [(s0 * 0.5, 0.0), (s0 * 0.5, 0.25), (s1 * 0.5, 0.25), (s1 * 0.5, 0.0)],
                        )
                        # Planted grass bed in center
                        _append_oriented_quad_3d(
                            ai0, bi0, bi1, ai1, (0.0, 0.0, 1.0),
                            [(ai0[0] * 0.25, ai0[1] * 0.25), (bi0[0] * 0.25, bi0[1] * 0.25),
                             (bi1[0] * 0.25, bi1[1] * 0.25), (ai1[0] * 0.25, ai1[1] * 0.25)],
                            target=(pl_v, pl_t, pl_n, pl_uv),
                        )
                    else:
                        _append_oriented_quad_3d(
                            at0, bt0, bt1, at1,
                            (0.0, 0.0, 1.0),
                            [(s0 * 0.5, 0.0), (s0 * 0.5, w0 * 0.5), (s1 * 0.5, w1 * 0.5), (s1 * 0.5, 0.0)],
                        )
                    # Side A chamfer & vertical curb face (faces -u toward carriageway A)
                    na = (-0.5 * (u0x + u1x), -0.5 * (u0y + u1y), 0.0)
                    _append_oriented_quad_3d(
                        ac0, at0, at1, ac1,
                        (na[0] * 0.707, na[1] * 0.707, 0.707),
                        [(s0 * 0.5, 0.0), (s0 * 0.5, 0.06), (s1 * 0.5, 0.06), (s1 * 0.5, 0.0)],
                    )
                    _append_oriented_quad_3d(
                        ab_bot0, ac0, ac1, ab_bot1,
                        na,
                        [(s0 * 0.5, 0.0), (s0 * 0.5, 0.25), (s1 * 0.5, 0.25), (s1 * 0.5, 0.0)],
                    )
                    # Side B chamfer & vertical curb face (faces +u toward carriageway B)
                    nb = (0.5 * (u0x + u1x), 0.5 * (u0y + u1y), 0.0)
                    _append_oriented_quad_3d(
                        bc0, bt0, bt1, bc1,
                        (nb[0] * 0.707, nb[1] * 0.707, 0.707),
                        [(s0 * 0.5, 0.0), (s0 * 0.5, 0.06), (s1 * 0.5, 0.06), (s1 * 0.5, 0.0)],
                    )
                    _append_oriented_quad_3d(
                        bb_bot0, bc0, bc1, bb_bot1,
                        nb,
                        [(s0 * 0.5, 0.0), (s0 * 0.5, 0.25), (s1 * 0.5, 0.25), (s1 * 0.5, 0.0)],
                    )

            # Watertight transverse end caps for raised median segments
            if not is_flush:
                for idx_e, idx_n in ((0, 1), (m - 1, m - 2)):
                    ae_x, ae_y, be_x, be_y, ze, _ = sub[idx_e]
                    an_x, an_y, bn_x, bn_y, _, _ = sub[idx_n]
                    tx = 0.5 * (ae_x + be_x) - 0.5 * (an_x + bn_x)
                    ty = 0.5 * (ae_y + be_y) - 0.5 * (an_y + bn_y)
                    tl = math.hypot(tx, ty)
                    ncap = (tx / tl, ty / tl, 0.0) if tl > 1e-6 else (1.0, 0.0, 0.0)
                    we = math.hypot(be_x - ae_x, be_y - ae_y)
                    _append_oriented_quad_3d(
                        (ae_x, ae_y, ze + z_bot_off),
                        (ae_x, ae_y, ze + z_off),
                        (be_x, be_y, ze + z_off),
                        (be_x, be_y, ze + z_bot_off),
                        ncap,
                        [(0.0, 0.0), (0.0, 0.25), (we * 0.5, 0.25), (we * 0.5, 0.0)],
                    )
        return span

    medians_count = 0
    total_len_m = 0.0
    median_spots: list[tuple[float, float, float, float]] = []
    # Spatial dedup grid so each physical median gap is emitted ONLY once (never twice from both carriageways!)
    covered_midpoints: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)

    def _already_covered(mx: float, my: float) -> bool:
        gx, gy = int(math.floor(mx / 4.0)), int(math.floor(my / 4.0))
        for ix in (gx - 1, gx, gx + 1):
            for iy in (gy - 1, gy, gy + 1):
                for cx, cy in covered_midpoints.get((ix, iy), ()):
                    if (mx - cx) ** 2 + (my - cy) ** 2 < 2.25:  # 1.5m radius
                        return True
        return False

    for rid, L, inner_drv in one_way_roads:
        s_start = min(config.end_setback_m, L * 0.15)
        s_end = max(s_start, L - min(config.end_setback_m, L * 0.15))
        if s_end - s_start < 1.5:
            continue
        n_steps = max(2, int(math.ceil((s_end - s_start) / config.sample_step_m)))
        # Collect continuous runs of valid median gap stations
        current_run: list[tuple[float, float, float, float, float, float, bool]] = []
        last_partner_rid = -1

        def _flush_run() -> None:
            nonlocal medians_count, planted_medians_count, total_len_m, current_run
            if len(current_run) >= 2:
                is_pl = False
                med_cls_info: dict[str, Any] | None = None
                if median_classifier is not None:
                    try:
                        med_cls_info = median_classifier(current_run)
                        surf_m = med_cls_info.get("surface", "stone") if isinstance(med_cls_info, dict) else str(med_cls_info)
                        is_pl = (surf_m == "planted")
                    except Exception:
                        is_pl = False
                span = _emit_median_strip(current_run, is_planted=is_pl)
                if span >= 0.8:
                    medians_count += 1
                    if is_pl:
                        planted_medians_count += 1
                    total_len_m += span
                    mid_st = current_run[len(current_run) // 2]
                    mx_r = 0.5 * (mid_st[0] + mid_st[2])
                    my_r = 0.5 * (mid_st[1] + mid_st[3])
                    w_r = math.hypot(mid_st[2] - mid_st[0], mid_st[3] - mid_st[1])
                    median_spots.append((mx_r, my_r, span, w_r))
                    if med_cls_info is not None:
                        median_records.append({
                            "center_xy": [round(mx_r, 1), round(my_r, 1)],
                            "span_m": round(span, 1),
                            "width_m": round(w_r, 2),
                            **med_cls_info,
                        })
                    for st in current_run:
                        smx, smy = 0.5 * (st[0] + st[2]), 0.5 * (st[1] + st[3])
                        covered_midpoints[(int(math.floor(smx / 4.0)), int(math.floor(smy / 4.0)))].append((smx, smy))
            current_run = []

        for i in range(n_steps + 1):
            s = s_start + (s_end - s_start) * (i / n_steps)
            wp_a = carla_map.get_waypoint_xodr(rid, inner_drv, s)
            if wp_a is None or wp_a.is_junction:
                _flush_run()
                continue

            ax, ay, az, lx, ly, _has_sw_a = _leftmost_road_edge(wp_a, carla_map)
            rad_a = math.radians(wp_a.transform.rotation.yaw)
            fax, fay = math.cos(rad_a), math.sin(rad_a)

            # Probe outward along left normal lx, ly to find nearest opposing carriageway B
            wp_b = None
            for d_probe in (0.7, 1.2, 1.8, 2.5, 3.3, 4.2, 5.2, 6.2, 7.2):
                px = ax + d_probe * lx
                py = ay + d_probe * ly
                cand = carla_map.get_waypoint(
                    carla.Location(x=px, y=py, z=0.0),
                    project_to_road=False,
                    lane_type=carla.LaneType.Driving | carla.LaneType.Biking | carla.LaneType.Sidewalk,
                )
                if cand is None:
                    continue
                if int(cand.road_id) == rid:
                    continue
                if cand.is_junction:
                    wp_b = None
                    break
                # Find opposing driving lane on partner road
                cand_drv = cand
                if cand_drv.lane_type != carla.LaneType.Driving:
                    cand_drv = carla_map.get_waypoint(
                        carla.Location(x=px + 1.8 * lx, y=py + 1.8 * ly, z=0.0),
                        project_to_road=True,
                        lane_type=carla.LaneType.Driving,
                    )
                if cand_drv is None or int(cand_drv.road_id) != int(cand.road_id) or cand_drv.is_junction:
                    break
                rad_b = math.radians(cand_drv.transform.rotation.yaw)
                # Must be opposing (antiparallel) carriageway
                if (fax * math.cos(rad_b) + fay * math.sin(rad_b)) > -0.78:
                    break
                wp_b = cand_drv
                break

            if wp_b is None:
                _flush_run()
                continue

            # Walk to B's leftmost edge (which faces A!)
            bx, by, bz, _lbx, _lby, _has_sw_b = _leftmost_road_edge(wp_b, carla_map)
            # Do not bridge split-level bridge ramps or grade-separated decks with a flat median
            if abs(az - bz) > 0.60:
                _flush_run()
                continue
            gap_w = (bx - ax) * lx + (by - ay) * ly
            if gap_w < config.min_gap_width_m or gap_w > config.max_gap_width_m:
                _flush_run()
                continue

            # Inset slightly from both carriageway edges so road lines remain visible
            inset = min(config.edge_inset_m, gap_w * 0.15)
            p_ax, p_ay = ax + inset * lx, ay + inset * ly
            p_bx, p_by = ax + (gap_w - inset) * lx, ay + (gap_w - inset) * ly
            mx, my = 0.5 * (p_ax + p_bx), 0.5 * (p_ay + p_by)

            # Skip if midpoint is already covered by a driving/biking/sidewalk lane or earlier median
            if _already_covered(mx, my):
                _flush_run()
                continue
            mid_occ = carla_map.get_waypoint(
                carla.Location(x=mx, y=my, z=0.0),
                project_to_road=False,
                lane_type=roadway_mask,
            )
            if mid_occ is not None:
                _flush_run()
                continue

            if current_run and int(wp_b.road_id) != last_partner_rid:
                # Allow seamless continuation if gap jumps < 1.5m; break on large discontinuity
                prev = current_run[-1]
                if math.hypot(p_ax - prev[0], p_ay - prev[1]) > 3.0:
                    _flush_run()

            last_partner_rid = int(wp_b.road_id)
            is_flush = _is_in_crosswalk(mx, my, fax, fay)
            current_run.append((p_ax, p_ay, p_bx, p_by, 0.5 * (az + bz), s, is_flush))

        _flush_run()

    if output_cmesh_path is not None and write_cmesh_file is not None and all_v:
        p = Path(output_cmesh_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_cmesh_file(p, vertices=all_v, triangles=all_t, normals=all_n, uvs=all_uv)

    if output_planted_cmesh_path is not None and write_cmesh_file is not None and pl_v:
        pp = Path(output_planted_cmesh_path)
        pp.parent.mkdir(parents=True, exist_ok=True)
        write_cmesh_file(pp, vertices=pl_v, triangles=pl_t, normals=pl_n, uvs=pl_uv)

    return {
        "vertices": all_v,
        "triangles": all_t,
        "normals": all_n,
        "uvs": all_uv,
        "planted": {
            "vertices": pl_v,
            "triangles": pl_t,
            "normals": pl_n,
            "uvs": pl_uv,
        },
        "median_spots": median_spots,
        "median_records": median_records,
        "metrics": {
            "medians": medians_count,
            "planted_medians": planted_medians_count,
            "total_length_m": round(total_len_m, 1),
            "vertices": len(all_v),
            "triangles": len(all_t),
            "planted_vertices": len(pl_v),
        },
    }


# =============================================================================
# 1.6 Multi-Road Intersection Lane Dividers & Guidance Markings
# =============================================================================


@dataclass
class JunctionLaneMarkingConfig:
    enabled: bool = True
    # Sits strictly above road asphalt (0.000 m) and red junction bike lanes
    # (0.011..0.0126 m), while staying cleanly below zebra crosswalks (0.020 m)
    # and HDLM stop lines (0.028 m).
    z_offset_m: float = 0.016
    z_layer_step_m: float = 0.0003
    z_layer_buckets: int = 4
    default_line_width_m: float = 0.12
    min_line_width_m: float = 0.08
    max_line_width_m: float = 0.28
    double_line_gap_m: float = 0.08
    dash_length_m: float = 1.25
    gap_length_m: float = 1.25
    min_dash_length_m: float = 0.40
    end_margin_m: float = 0.25
    sample_step_m: float = 0.50
    dedup_dist_m: float = 0.55
    dedup_cos_tol: float = 0.88
    max_asphalt_dz_m: float = 0.50
    smooth_junction_z: bool = True
    smooth_iterations: int = 60
    min_road_length_m: float = 0.8
    material_preset: str = "marking_white"


def _expand_roadmark_strokes(
    rm_type: str,
    width_m: float,
    double_gap_m: float,
) -> list[tuple[str, float, float]]:
    """
    Expands an OpenDRIVE `<roadMark type="...">` string into one or two
    `(style, lateral_offset_m, line_width_m)` stroke specifications where
    `style` is `"solid"` or `"broken"` and `lateral_offset_m` is measured
    outward from the road reference line (`t = 0`).
    """
    norm = " ".join(rm_type.lower().split())
    if not norm or norm == "none":
        return []
    off = 0.5 * width_m + 0.5 * double_gap_m
    if norm == "broken":
        return [("broken", 0.0, width_m)]
    if norm == "solid":
        return [("solid", 0.0, width_m)]
    if norm == "solid solid":
        return [("solid", -off, width_m), ("solid", +off, width_m)]
    if norm == "broken broken":
        return [("broken", -off, width_m), ("broken", +off, width_m)]
    if norm == "solid broken":
        return [("solid", -off, width_m), ("broken", +off, width_m)]
    if norm == "broken solid":
        return [("broken", -off, width_m), ("solid", +off, width_m)]
    if "solid" in norm:
        return [("solid", 0.0, width_m)]
    if "broken" in norm:
        return [("broken", 0.0, width_m)]
    return []


def generate_junction_lane_markings_mesh(
    carla_map: Any,
    xodr_xml: str,
    output_cmesh_path: str | Path | None = None,
    config: JunctionLaneMarkingConfig | None = None,
) -> dict[str, Any]:
    """
    Generates crisp, 3D-draped painted lane dividers and turning guidance lines
    inside multi-road OpenDRIVE intersections.

    CARLA's native OpenDRIVE mesh generator (`LibCarla/source/carla/road/Map.cpp`)
    skips `<roadMark>` mesh generation for every junction that has more than one
    connecting road (`!HasSingleConnectingRoad`), leaving complex intersections
    completely bare even when `<roadMark>` elements exist in the OpenDRIVE XML.
    This generator reads those exact OpenDRIVE `<roadMark>` entries on multi-road
    junctions (honoring piecewise `sOffset` intervals, solid/broken/double styles,
    and the `synthesize_unmarked_dividers` toggle baked into the XODR), drapes
    every stroke onto the local maximum junction asphalt elevation envelope so
    crossing roads never bury dashes, and deduplicates parallel shared edges
    across diverging connecting roads without suppressing perpendicular crossings.
    """
    if config is None:
        config = JunctionLaneMarkingConfig()

    empty_res: dict[str, Any] = {
        "vertices": [],
        "triangles": [],
        "normals": [],
        "uvs": [],
        "metrics": {
            "junctions": 0,
            "roads": 0,
            "dashes": 0,
            "solid_segments": 0,
            "skipped_duplicates": 0,
            "vertices": 0,
            "triangles": 0,
        },
    }
    if not config.enabled or carla_map is None or not xodr_xml:
        return empty_res

    root = ET.fromstring(xodr_xml)

    # Match LibCarla Map.cpp's exact HasSingleConnectingRoad rule so trivial
    # 1-road junctions (already painted by CARLA C++) are never double-painted.
    junc_croads: dict[str, set[str]] = defaultdict(set)
    for junc in root.findall("junction"):
        jid = junc.get("id", "")
        if not jid:
            continue
        for conn in junc.findall("connection"):
            cr = conn.get("connectingRoad")
            if cr:
                junc_croads[jid].add(cr)

    multi_road_jids = {jid for jid, cr_set in junc_croads.items() if len(cr_set) > 1}
    if not multi_road_jids:
        return empty_res

    # Pre-index junction roadway heights so dashes never sink beneath a slightly
    # higher crossing road's asphalt mesh OR CARLA's `MeshFactory::MergeAndSmooth`
    # Laplacian-smoothed junction surface on sloped intersections. Bounded by
    # max_asphalt_dz_m so grade-separated overpasses above a junction are never
    # pulled into the surface envelope.
    junc_z_grid: dict[tuple[int, int], list[tuple[float, float, float, float]]] = defaultdict(list)
    for wp_j in carla_map.generate_waypoints(1.5):
        if wp_j.is_junction:
            jl = wp_j.transform.location
            jhw = max(1.6, 0.5 * float(wp_j.lane_width) + 0.8)
            junc_z_grid[(int(math.floor(jl.x / 4.0)), int(math.floor(jl.y / 4.0)))].append(
                (float(jl.x), float(jl.y), float(jl.z), jhw)
            )

    # Mirror LibCarla's MeshFactory::MergeAndSmooth (resolution=2.0m, r=5.0m,
    # top-20 neighbors, same-lane x2, static-end x2, lambda=0.5) for sloped
    # multi-road junctions (z_span >= 1.5 cm). Flat junctions are skipped in O(1).
    smooth_z_grid = (
        _build_smooth_junction_z_grid(carla_map, root, smooth_iterations=config.smooth_iterations)
        if config.smooth_junction_z
        else {}
    )
    max_dz = float(config.max_asphalt_dz_m)

    def _max_junction_asphalt_z(px: float, py: float, base_z: float) -> float:
        return _query_smooth_junction_z(smooth_z_grid, junc_z_grid, px, py, base_z, max_dz=max_dz)

    # Collect all stroke tasks across multi-road junctions:
    # (priority, jid, rid, lane_id, ref_lid, fallback_lid, is_center, road_len,
    #  s_start, s_end, style, lat_offset, width_m)
    tasks: list[
        tuple[int, str, int, int, int, int | None, bool, float, float, float, str, float, float]
    ] = []

    _SKIP_LANE_TYPES = frozenset({"sidewalk", "curb"})

    for road in root.findall("road"):
        jid = road.get("junction", "-1")
        if jid == "-1" or jid not in multi_road_jids:
            continue
        rid = int(road.get("id", "0"))
        road_len = float(road.get("length", "0.0"))
        if road_len < config.min_road_length_m:
            continue

        lane_secs = road.findall("./lanes/laneSection")
        if not lane_secs:
            continue
        sec_starts = [float(ls.get("s", "0.0")) for ls in lane_secs]

        for sec_idx, ls in enumerate(lane_secs):
            sec_s0 = sec_starts[sec_idx]
            sec_s1 = sec_starts[sec_idx + 1] if (sec_idx + 1) < len(sec_starts) else road_len
            if sec_s1 - sec_s0 < 0.25:
                continue

            right_lanes = ls.findall("./right/lane")
            left_lanes = ls.findall("./left/lane")
            right_ids = sorted(
                (int(l.get("id", "0")) for l in right_lanes if int(l.get("id", "0")) < 0),
                reverse=True,
            )  # [-1, -2, ...]
            left_ids = sorted(
                int(l.get("id", "0")) for l in left_lanes if int(l.get("id", "0")) > 0
            )  # [1, 2, ...]

            candidates: list[tuple[ET.Element, int, int, int | None, bool]] = []
            center_lane = ls.find("./center/lane")
            if center_lane is not None:
                c_ref: int | None = None
                c_fb: int | None = None
                if right_ids:
                    c_ref = right_ids[0]
                    c_fb = left_ids[0] if left_ids else None
                elif left_ids:
                    c_ref = left_ids[0]
                if c_ref is not None:
                    candidates.append((center_lane, 0, c_ref, c_fb, True))

            for l_elem in right_lanes + left_lanes:
                lid = int(l_elem.get("id", "0"))
                if lid == 0:
                    continue
                if l_elem.get("type", "").lower() in _SKIP_LANE_TYPES:
                    continue
                candidates.append((l_elem, lid, lid, None, False))

            for l_elem, lid, ref_lid, fb_lid, is_center in candidates:
                rms = l_elem.findall("roadMark")
                if not rms:
                    continue
                parsed_rms: list[tuple[float, str, float]] = []
                for rm in rms:
                    try:
                        so = float(rm.get("sOffset", "0.0"))
                    except ValueError:
                        so = 0.0
                    rm_type = (rm.get("type") or "none").strip()
                    try:
                        raw_w = float(rm.get("width", str(config.default_line_width_m)))
                    except ValueError:
                        raw_w = config.default_line_width_m
                    if raw_w <= 0.0:
                        raw_w = config.default_line_width_m
                    w_clamped = max(config.min_line_width_m, min(config.max_line_width_m, raw_w))
                    parsed_rms.append((so, rm_type, w_clamped))
                parsed_rms.sort(key=lambda x: x[0])

                # Build and merge adjacent identical intervals so piecewise
                # sOffset splits with the same marking type keep smooth dash cadence.
                merged_intervals: list[list[Any]] = []
                for idx_rm, (so, rm_type, w_m) in enumerate(parsed_rms):
                    a = max(sec_s0, min(sec_s1, sec_s0 + so))
                    if idx_rm + 1 < len(parsed_rms):
                        b = max(sec_s0, min(sec_s1, sec_s0 + parsed_rms[idx_rm + 1][0]))
                    else:
                        b = sec_s1
                    if b - a < 0.15:
                        continue
                    norm_t = " ".join(rm_type.lower().split())
                    if not norm_t or norm_t == "none":
                        continue
                    if (
                        merged_intervals
                        and merged_intervals[-1][2] == norm_t
                        and abs(merged_intervals[-1][3] - w_m) < 0.005
                        and abs(a - merged_intervals[-1][1]) < 0.05
                    ):
                        merged_intervals[-1][1] = b
                    else:
                        merged_intervals.append([a, b, norm_t, w_m])

                for a, b, norm_t, w_m in merged_intervals:
                    # Trim slightly at road entry/exit boundaries so junction
                    # markings meet corridor markings cleanly without overhanging.
                    s_a = a
                    s_b = b
                    if (s_b - s_a) > 1.2:
                        if s_a <= 0.05:
                            s_a = min(s_b - 0.5, s_a + config.end_margin_m)
                        if (road_len - s_b) <= 0.05:
                            s_b = max(s_a + 0.5, s_b - config.end_margin_m)
                    if s_b - s_a < 0.20:
                        continue

                    for style, lat_off, sw_m in _expand_roadmark_strokes(
                        norm_t, w_m, config.double_line_gap_m
                    ):
                        prio = 0 if style == "solid" else 1
                        tasks.append((
                            prio,
                            jid,
                            rid,
                            lid,
                            ref_lid,
                            fb_lid,
                            is_center,
                            road_len,
                            s_a,
                            s_b,
                            style,
                            lat_off,
                            sw_m,
                        ))

    if not tasks:
        return empty_res

    # Process solid markings before broken markings so solid lane edges always
    # win spatial deduplication over synthesized broken lines on shared edges.
    tasks.sort(key=lambda t: (t[0], t[2], t[3], t[8]))

    def _sample_edge(
        rid: int,
        ref_lid: int,
        fb_lid: int | None,
        is_center: bool,
        road_len: float,
        s_val: float,
        lat_off: float,
        z_bias: float,
    ) -> tuple[float, float, float, float, float] | None:
        s_q = min(max(s_val, 0.002), max(0.002, road_len - 0.002))
        wp = carla_map.get_waypoint_xodr(rid, ref_lid, s_q)
        if wp is None and fb_lid is not None:
            wp = carla_map.get_waypoint_xodr(rid, fb_lid, s_q)
        if wp is None or wp.lane_width < 0.05:
            return None
        loc = wp.transform.location
        rad = math.radians(wp.transform.rotation.yaw)
        # In CARLA's left-handed frame, (-sin(yaw), cos(yaw)) points OUTWARD
        # from the road reference line t=0 for BOTH right (lid < 0) and left (lid > 0) lanes.
        rx, ry = -math.sin(rad), math.cos(rad)
        edge_sign = -1.0 if is_center else 1.0
        off = edge_sign * 0.5 * float(wp.lane_width) + lat_off
        ex = float(loc.x) + off * rx
        ey = float(loc.y) + off * ry
        z_base = _max_junction_asphalt_z(ex, ey, float(loc.z))
        return (ex, ey, z_base + config.z_offset_m + z_bias, rx, ry)

    # Spatial deduplication grid (0.5 m cells): stores (x, y, ux, uy, owner_key)
    # where owner_key = (rid, lid). Parallel shared edges from other connecting
    # roads are suppressed while perpendicular crossing guidelines are preserved.
    dedup_cell = 0.5
    dedup_r2 = config.dedup_dist_m ** 2
    dedup_cos = config.dedup_cos_tol
    dedup_grid: dict[tuple[int, int], list[tuple[float, float, float, float, tuple[int, int]]]] = defaultdict(list)

    def _is_parallel_duplicate(
        px: float,
        py: float,
        ux: float,
        uy: float,
        owner: tuple[int, int],
    ) -> bool:
        gx = int(math.floor(px / dedup_cell))
        gy = int(math.floor(py / dedup_cell))
        for ix in (gx - 1, gx, gx + 1):
            for iy in (gy - 1, gy, gy + 1):
                for ox, oy, oux, ouy, o_owner in dedup_grid.get((ix, iy), ()):
                    if o_owner == owner:
                        continue
                    dx = px - ox
                    dy = py - oy
                    if dx * dx + dy * dy <= dedup_r2:
                        if abs(ux * oux + uy * ouy) >= dedup_cos:
                            return True
        return False

    def _register_claimed_polyline(
        pts: list[tuple[float, float, float, float, float]],
        owner: tuple[int, int],
    ) -> None:
        if len(pts) < 2:
            return
        for i in range(len(pts)):
            p0 = pts[max(0, i - 1)]
            p1 = pts[min(len(pts) - 1, i + 1)]
            dx = p1[0] - p0[0]
            dy = p1[1] - p0[1]
            mag = math.hypot(dx, dy)
            if mag < 1e-5:
                continue
            ux, uy = dx / mag, dy / mag
            px, py = pts[i][0], pts[i][1]
            dedup_grid[(int(math.floor(px / dedup_cell)), int(math.floor(py / dedup_cell)))].append(
                (px, py, ux, uy, owner)
            )

    all_v: list[tuple[float, float, float]] = []
    all_t: list[tuple[int, int, int]] = []
    all_n: list[tuple[float, float, float]] = []
    all_uv: list[tuple[float, float]] = []

    def _append_ribbon(
        pts: list[tuple[float, float, float, float, float]],
        half_w: float,
    ) -> None:
        if len(pts) < 2:
            return
        base_idx = len(all_v)
        for ex, ey, ez, rx, ry in pts:
            lx = ex - half_w * rx
            ly = ey - half_w * ry
            rx_p = ex + half_w * rx
            ry_p = ey + half_w * ry
            all_v.append((lx, ly, ez))
            all_v.append((rx_p, ry_p, ez))
            all_n.append((0.0, 0.0, 1.0))
            all_n.append((0.0, 0.0, 1.0))
            all_uv.append((lx * 0.5, ly * 0.5))
            all_uv.append((rx_p * 0.5, ry_p * 0.5))
        for i in range(len(pts) - 1):
            i0 = base_idx + 2 * i
            i1 = base_idx + 2 * i + 1
            i2 = base_idx + 2 * i + 3
            i3 = base_idx + 2 * i + 2
            v0, v1, v2 = all_v[i0], all_v[i1], all_v[i2]
            fz = (v2[0] - v0[0]) * (v1[1] - v0[1]) - (v2[1] - v0[1]) * (v1[0] - v0[0])
            if fz >= 0.0:
                all_t.append((i0, i1, i2))
                all_t.append((i0, i2, i3))
            else:
                all_t.append((i0, i2, i1))
                all_t.append((i0, i3, i2))

    def _sample_span(
        rid: int,
        ref_lid: int,
        fb_lid: int | None,
        is_center: bool,
        road_len: float,
        s0: float,
        s1: float,
        lat_off: float,
        z_bias: float,
    ) -> list[tuple[float, float, float, float, float]]:
        span = s1 - s0
        if span < 0.05:
            return []
        n_steps = max(2, int(math.ceil(span / max(config.sample_step_m, 0.20))))
        pts: list[tuple[float, float, float, float, float]] = []
        for i in range(n_steps + 1):
            sv = s0 + (float(i) / n_steps) * span
            pt = _sample_edge(rid, ref_lid, fb_lid, is_center, road_len, sv, lat_off, z_bias)
            if pt is not None:
                pts.append(pt)
        return pts

    junctions_touched: set[str] = set()
    roads_touched: set[int] = set()
    dashes_count = 0
    solid_segments_count = 0
    dedup_skipped = 0
    cycle_len = config.dash_length_m + config.gap_length_m

    for (
        _prio,
        jid,
        rid,
        lid,
        ref_lid,
        fb_lid,
        is_center,
        road_len,
        s_a,
        s_b,
        style,
        lat_off,
        width_m,
    ) in tasks:
        half_w = 0.5 * width_m
        z_bias = config.z_layer_step_m * (rid % max(1, config.z_layer_buckets))
        owner = (rid, lid)

        if style == "broken":
            s_cur = s_a
            while s_cur < s_b:
                d_end = min(s_cur + config.dash_length_m, s_b)
                if (d_end - s_cur) >= config.min_dash_length_m:
                    dash_pts = _sample_span(
                        rid, ref_lid, fb_lid, is_center, road_len, s_cur, d_end, lat_off, z_bias
                    )
                    if len(dash_pts) >= 2:
                        dx = dash_pts[-1][0] - dash_pts[0][0]
                        dy = dash_pts[-1][1] - dash_pts[0][1]
                        mag = math.hypot(dx, dy)
                        if mag >= 0.15:
                            ux, uy = dx / mag, dy / mag
                            mid = dash_pts[len(dash_pts) // 2]
                            if _is_parallel_duplicate(mid[0], mid[1], ux, uy, owner):
                                dedup_skipped += 1
                            else:
                                _append_ribbon(dash_pts, half_w)
                                # Claim both the dash AND its trailing gap along this trajectory
                                # so an out-of-phase overlapping road cannot fill our gaps.
                                claim_end = min(s_cur + cycle_len, s_b)
                                claim_pts = _sample_span(
                                    rid, ref_lid, fb_lid, is_center, road_len, s_cur, claim_end, lat_off, z_bias
                                )
                                _register_claimed_polyline(claim_pts if len(claim_pts) >= 2 else dash_pts, owner)
                                dashes_count += 1
                                junctions_touched.add(jid)
                                roads_touched.add(rid)
                s_cur += cycle_len
        else:
            # Solid line: sample smoothly across [s_a, s_b], split only where
            # overlapping another parallel already-claimed boundary.
            full_pts = _sample_span(
                rid, ref_lid, fb_lid, is_center, road_len, s_a, s_b, lat_off, z_bias
            )
            if len(full_pts) < 2:
                continue
            cur_run: list[tuple[float, float, float, float, float]] = []

            def _flush_solid() -> None:
                nonlocal solid_segments_count
                if len(cur_run) >= 2:
                    _append_ribbon(cur_run, half_w)
                    _register_claimed_polyline(cur_run, owner)
                    solid_segments_count += 1
                    junctions_touched.add(jid)
                    roads_touched.add(rid)
                cur_run.clear()

            for i in range(len(full_pts)):
                p_prev = full_pts[max(0, i - 1)]
                p_next = full_pts[min(len(full_pts) - 1, i + 1)]
                dx = p_next[0] - p_prev[0]
                dy = p_next[1] - p_prev[1]
                mag = math.hypot(dx, dy)
                if mag < 1e-5:
                    continue
                ux, uy = dx / mag, dy / mag
                pt = full_pts[i]
                if _is_parallel_duplicate(pt[0], pt[1], ux, uy, owner):
                    dedup_skipped += 1
                    _flush_solid()
                else:
                    cur_run.append(pt)
            _flush_solid()

    if output_cmesh_path is not None and write_cmesh_file is not None and all_v:
        p = Path(output_cmesh_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_cmesh_file(p, vertices=all_v, triangles=all_t, normals=all_n, uvs=all_uv)

    return {
        "vertices": all_v,
        "triangles": all_t,
        "normals": all_n,
        "uvs": all_uv,
        "metrics": {
            "junctions": len(junctions_touched),
            "roads": len(roads_touched),
            "dashes": dashes_count,
            "solid_segments": solid_segments_count,
            "skipped_duplicates": dedup_skipped,
            "vertices": len(all_v),
            "triangles": len(all_t),
        },
    }




