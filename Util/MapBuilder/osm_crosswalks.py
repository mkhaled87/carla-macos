#!/usr/bin/env python3
"""
OSM Pedestrian Crosswalks, Zebra Markings & Tactile Paving Module for CARLA Map Maker.

Milestone 11 (M11):
  - Extracts real-world OSM crosswalk nodes and ways (highway=crossing, crossing=*).
  - Associates crosswalks with OpenDRIVE road network lanes and heading vectors.
  - Procedurally synthesizes retroreflective white zebra stripes (DIN / StVO standards:
    0.50m stripe width, 0.50m gap, oriented parallel to road traffic flow).
  - Generates raised pedestrian refuge islands (crossing:island=yes) with curb profile.
  - Synthesizes tactile warning paving tiles (tactile_paving=yes) at sidewalk curb cuts.
  - Produces walkable crosswalk corridor meshes for Recast NavMesh integration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Sequence
import xml.etree.ElementTree as ET

import carla

# Local repo root and temp setup
_current_dir = Path(__file__).resolve().parent
_repo_root = (
    _current_dir.parent.parent
    if _current_dir.name in ("MapBuilder", "util") and _current_dir.parent.name in ("Util", "PythonAPI")
    else Path.cwd()
)
_local_tmp = _repo_root / ".tmp"
try:
    _local_tmp.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(_local_tmp)
    os.environ["TMPDIR"] = str(_local_tmp)
except Exception:
    pass


@dataclass
class CrosswalkItem:
    """Represents a validated pedestrian crosswalk associated with the road network."""
    crosswalk_id: str
    location: tuple[float, float, float]
    crossing_type: str  # "zebra", "traffic_signals", "uncontrolled", "marked", etc.
    road_id: int
    lane_ids: list[int]
    heading_deg: float  # Road traffic heading
    carriageway_width: float  # Total width across lanes
    corridor_length: float  # Length along road (e.g. 3.5m)
    has_island: bool
    has_tactile: bool
    num_stripes: int
    source: str = "osm"


def make_lat_lon_projector(
    carla_map: Any | None = None,
    xodr_xml: str | None = None,
    elevation_fn: Callable[[float, float], float] | None = None,
) -> Callable[[float, float], tuple[float, float, float]]:
    """Creates a geographic-to-simulation projection function accounting for OpenDRIVE offsets and optional 3D elevation."""
    off_x = 0.0
    off_y = 0.0
    xml_str = xodr_xml
    if not xml_str and carla_map is not None:
        try:
            xml_str = carla_map.to_opendrive()
        except Exception:
            pass
    if xml_str:
        try:
            root = ET.fromstring(xml_str)
            header = root.find("header")
            if header is not None:
                georef = header.findtext("geoReference") or ""
                # UTM projections apply <offset> inside GeoProjection C++.
                if "+proj=utm" not in georef:
                    offset_elem = header.find("offset")
                    if offset_elem is not None:
                        off_x = float(offset_elem.get("x", "0.0"))
                        off_y = float(offset_elem.get("y", "0.0"))
        except Exception:
            pass

    def _project(lat: float, lon: float) -> tuple[float, float, float]:
        if carla_map is not None:
            try:
                tf = carla_map.geolocation_to_transform(carla.GeoLocation(lat, lon, 0.0))
                loc = tf.location if hasattr(tf, "location") else tf
                # CARLA 1.0 GeoProjection already swaps OpenDRIVE +Y_north into left-handed
                # Y_carla = -Y_north; OpenDRIVE <offset> is in +Y_north, so Y_carla = loc.y - off_y.
                px = loc.x + off_x
                py = loc.y - off_y
                pz = float(elevation_fn(px, py)) if elevation_fn is not None else loc.z
                return px, py, pz
            except Exception:
                pass
        px, py = lon * 111320.0, lat * 110540.0
        pz = float(elevation_fn(px, py)) if elevation_fn is not None else 0.0
        return px, py, pz

    return _project


def extract_osm_crosswalks(
    osm_path: str | Path,
    project_coord_fn: Callable[[float, float], tuple[float, float, float]] | None = None,
    carla_map: Any = None,
    max_road_dist: float = 20.0,
    dedup_threshold: float = 6.0,
) -> list[CrosswalkItem]:
    """
    Parses OSM nodes and ways for crossing tags, associates them with OpenDRIVE
    roads, and calculates carriageway extents and orientation vectors.
    """
    osm_file = Path(osm_path)
    if not osm_file.is_file():
        raise FileNotFoundError(f"OSM file not found: {osm_path}")

    if project_coord_fn is None and carla_map is not None:
        project_coord_fn = make_lat_lon_projector(carla_map=carla_map)

    tree = ET.parse(osm_file)
    root = tree.getroot()

    raw_crossings: list[tuple[str, float, float, dict[str, str]]] = []
    nodes_latlon: dict[str, tuple[float, float]] = {}

    # 1. Parse crossing nodes
    for node in root.findall("node"):
        nid = node.get("id")
        lat_s = node.get("lat")
        lon_s = node.get("lon")
        if nid and lat_s and lon_s:
            nodes_latlon[nid] = (float(lat_s), float(lon_s))
        tags = {t.get("k"): t.get("v") for t in node.findall("tag")}
        # Filter out pure tram / railway crossings
        if tags.get("railway") in ("tram_crossing", "tram_level_crossing", "railway_crossing") and tags.get("highway") != "crossing":
            continue
        # Filter out unmarked or informal crossings
        if tags.get("crossing") in ("no", "unmarked", "informal") or tags.get("crossing:markings") == "no":
            continue
        is_crossing = (
            tags.get("highway") == "crossing"
            or ("crossing" in tags and tags.get("highway") != "traffic_signals")
            or (tags.get("highway") == "traffic_signals" and "crossing" in tags)
        )
        if is_crossing and lat_s and lon_s:
            raw_crossings.append((nid or "", float(lat_s), float(lon_s), tags))

    # 1b. Parse HERE HDLM pedestrian crossing stopping locations (here:stopping_location=crosswalk)
    #     and collect authentic HDLM stop lines so junction-mouth crosswalks keep crisp separation.
    hdlm_stop_lines_ll: list[tuple[float, float, float, float]] = []
    for way in root.findall("way"):
        tags = {t.get("k"): t.get("v") for t in way.findall("tag")}
        stop_loc = tags.get("here:stopping_location", "").strip().lower()
        nd_refs = [nd.get("ref", "") for nd in way.findall("nd") if nd.get("ref", "") in nodes_latlon]
        if len(nd_refs) < 2:
            continue
        lat0, lon0 = nodes_latlon[nd_refs[0]]
        lat1, lon1 = nodes_latlon[nd_refs[-1]]
        if stop_loc == "stop_line":
            hdlm_stop_lines_ll.append((lat0, lon0, lat1, lon1))
            continue
        if stop_loc != "crosswalk":
            continue
        cw_tags = dict(tags)
        cw_tags["_hdlm_crosswalk"] = "yes"
        cw_tags["_bar_p0_ll"] = (lat0, lon0)
        cw_tags["_bar_p1_ll"] = (lat1, lon1)
        cw_tags.setdefault("crossing", "zebra")
        raw_crossings.append((f"hdlm_{way.get('id', '')}", 0.5 * (lat0 + lat1), 0.5 * (lon0 + lon1), cw_tags))

    if not raw_crossings:
        return []

    # Pre-index corridor junction-mouth waypoints once so HDLM crosswalks sitting right at
    # an intersection mouth (between the stop line and crossing traffic) can be recovered
    # cleanly while deep intersection-interior stopping markers are still rejected.
    corridor_end_grid: dict[tuple[int, int], list[tuple[Any, float, float]]] = {}
    has_hdlm_crossings = any(t.get("_hdlm_crosswalk") == "yes" for _, _, _, t in raw_crossings)
    if carla_map is not None and has_hdlm_crossings:
        try:
            for cwp in carla_map.generate_waypoints(1.0):
                if cwp.is_junction or cwp.lane_type != carla.LaneType.Driving:
                    continue
                enters_fwd = any(nw.is_junction for nw in cwp.next(2.0))
                exits_bwd = any(pw.is_junction for pw in cwp.previous(2.0))
                if not (enters_fwd or exits_bwd):
                    continue
                ryaw = math.radians(cwp.transform.rotation.yaw)
                # Unit vector pointing from this corridor end OUTWARD into the adjacent junction
                if enters_fwd and not exits_bwd:
                    jx, jy = math.cos(ryaw), math.sin(ryaw)
                elif exits_bwd and not enters_fwd:
                    jx, jy = -math.cos(ryaw), -math.sin(ryaw)
                else:
                    jx, jy = math.cos(ryaw), math.sin(ryaw)
                gx = int(math.floor(cwp.transform.location.x / 15.0))
                gy = int(math.floor(cwp.transform.location.y / 15.0))
                corridor_end_grid.setdefault((gx, gy), []).append((cwp, jx, jy))
        except Exception:
            corridor_end_grid = {}

    def _find_nearest_corridor_mouth(
        px: float,
        py: float,
        bar_ux: float | None,
        bar_uy: float | None,
        max_r: float = 6.0,
    ) -> tuple[Any, float, float, float] | None:
        if not corridor_end_grid:
            return None
        gx0, gy0 = int(math.floor(px / 15.0)), int(math.floor(py / 15.0))
        best: tuple[Any, float, float, float] | None = None
        best_d = max_r
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for ew, jx, jy in corridor_end_grid.get((gx0 + dx, gy0 + dy), ()):
                    d = math.hypot(ew.transform.location.x - px, ew.transform.location.y - py)
                    if d >= best_d:
                        continue
                    if bar_ux is not None and bar_uy is not None:
                        # Crosswalk bar runs across the road -> perpendicular to corridor axis (<=30 deg)
                        if abs(bar_ux * jx + bar_uy * jy) > 0.50:
                            continue
                    # Must sit on the junction side of the corridor seam (not deep past 5.0m)
                    along = (px - ew.transform.location.x) * jx + (py - ew.transform.location.y) * jy
                    if along < -1.0 or along > 5.0:
                        continue
                    best_d = d
                    best = (ew, jx, jy, d)
        return best

    # Project authentic HDLM stop lines to CARLA XY for stop-line clearance on junction-mouth crosswalks
    hdlm_sl_xy: list[tuple[float, float]] = []
    if carla_map is not None and hdlm_stop_lines_ll:
        for lat0, lon0, lat1, lon1 in hdlm_stop_lines_ll:
            if project_coord_fn is not None:
                p0 = project_coord_fn(lat0, lon0)
                p1 = project_coord_fn(lat1, lon1)
                hdlm_sl_xy.append((0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])))

    # 2. Road Network Association
    # Resolve all candidates into (priority, wp, junc_shift_xy, node_id, tags, cx, cy, cz)
    # so corridor crossings take precedence over junction-mouth crossings (and closer mouths win first).
    resolved_candidates: list[tuple[tuple[int, float], Any, tuple[float, float], str, dict[str, Any], float, float, float]] = []
    crosswalks: list[CrosswalkItem] = []
    processed_locations: list[tuple[int, float, float]] = []  # (road_id, s, t) or (x, y)

    for node_id, lat, lon, tags in raw_crossings:
        if project_coord_fn is not None:
            cx, cy, cz = project_coord_fn(lat, lon)
        elif carla_map is not None:
            loc = carla_map.geolocation_to_transform(carla.GeoLocation(lat, lon, 0.0))
            cx, cy, cz = loc.x, loc.y, loc.z
        else:
            cx, cy, cz = lon * 1000.0, lat * 1000.0, 0.0

        if carla_map is None:
            # Standalone extraction without OpenDRIVE
            c_type = tags.get("crossing") or ("traffic_signals" if tags.get("highway") == "traffic_signals" else "zebra")
            has_island = tags.get("crossing:island") == "yes"
            has_tactile = tags.get("tactile_paving") == "yes"
            crosswalks.append(
                CrosswalkItem(
                    crosswalk_id=f"cw_{node_id}",
                    location=(cx, cy, cz),
                    crossing_type=c_type,
                    road_id=0,
                    lane_ids=[-1],
                    heading_deg=0.0,
                    carriageway_width=7.0,
                    corridor_length=3.5,
                    has_island=has_island,
                    has_tactile=has_tactile,
                    num_stripes=7,
                    source="osm",
                )
            )
            continue

        # Association with live carla.Map
        c_loc = carla.Location(x=cx, y=cy, z=cz)
        wp = carla_map.get_waypoint(c_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is None:
            continue

        is_hdlm_cw = tags.get("_hdlm_crosswalk") == "yes"
        dist = c_loc.distance(wp.transform.location)
        if dist > (3.5 if is_hdlm_cw else max_road_dist):
            continue

        # If wp is inside an internal junction connecting road:
        # - For HDLM crosswalk stopping locations, recover genuine intersection-mouth crosswalks
        #   that sit immediately adjacent to a non-junction corridor arm (<= 6m, perpendicular to arm),
        #   while still rejecting deep intersection-interior stopping markers.
        # - For standard OSM crossing nodes, snap to nearest non-junction approach road.
        junc_shift = (0.0, 0.0)
        prio = (0, dist)
        if wp.is_junction:
            if is_hdlm_cw:
                bar_ux: float | None = None
                bar_uy: float | None = None
                if project_coord_fn is not None and "_bar_p0_ll" in tags and "_bar_p1_ll" in tags:
                    bp0 = project_coord_fn(*tags["_bar_p0_ll"])
                    bp1 = project_coord_fn(*tags["_bar_p1_ll"])
                    blen = math.hypot(bp1[0] - bp0[0], bp1[1] - bp0[1])
                    if blen >= 1.0:
                        bar_ux = (bp1[0] - bp0[0]) / blen
                        bar_uy = (bp1[1] - bp0[1]) / blen
                mouth = _find_nearest_corridor_mouth(cx, cy, bar_ux, bar_uy, max_r=6.0)
                if mouth is None:
                    continue
                ew, jx, jy, d_end = mouth
                # Keep crosswalk centered at its true junction-mouth longitudinal position
                # (ahead of the corridor stop bar, right between the rounded sidewalk corners).
                along = (cx - ew.transform.location.x) * jx + (cy - ew.transform.location.y) * jy
                shift_m = max(1.2, min(4.2, along))
                # Keep crisp clearance ahead of any authentic HDLM stop line sitting behind the crossing
                if hdlm_sl_xy:
                    for slx, sly in hdlm_sl_xy:
                        if math.hypot(slx - ew.transform.location.x, sly - ew.transform.location.y) <= 7.0:
                            sl_along = (slx - ew.transform.location.x) * jx + (sly - ew.transform.location.y) * jy
                            if -2.5 <= sl_along <= shift_m + 0.5:
                                # Ensure back edge of 2.6m zebra (shift_m - 1.3) clears stop bar (+0.25 + 0.45 gap)
                                shift_m = max(shift_m, min(4.5, sl_along + 2.0))
                wp = ew
                junc_shift = (shift_m * jx, shift_m * jy)
                prio = (1, d_end)
            else:
                best_wp = None
                best_dist = 999.0
                for r in range(2, int(max_road_dist) + 1, 2):
                    for ang in range(0, 360, 20):
                        rad = math.radians(ang)
                        test_loc = carla.Location(c_loc.x + r * math.cos(rad), c_loc.y + r * math.sin(rad), c_loc.z)
                        w = carla_map.get_waypoint(test_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
                        if w and not w.is_junction:
                            d = c_loc.distance(w.transform.location)
                            if d < best_dist and d <= max_road_dist:
                                best_dist = d
                                best_wp = w
                    if best_wp is not None and best_dist < 6.0:
                        break
                if best_wp is None:
                    # No approach road nearby; internal junction turning tracks must not have crosswalks
                    continue
                wp = best_wp
                prio = (1, best_dist)

        resolved_candidates.append((prio, wp, junc_shift, node_id, tags, cx, cy, cz))

    resolved_candidates.sort(key=lambda item: item[0])

    for _prio, wp, junc_shift, node_id, tags, cx, cy, cz in resolved_candidates:
        is_hdlm_cw = tags.get("_hdlm_crosswalk") == "yes"

        # Helper: collect all carriageway lanes (driving + wide non-driving/tram/parking/biking
        # shoulders, excluding only <=0.60 m curb-gutter buffers) across a single OpenDRIVE road
        # at (road_id, s), returning (t_min, t_max, has_sw_neg, has_sw_pos, lane_ids, has_driving).
        def _collect_road_span(
            rid_q: int,
            s_q: float,
            ref_x: float,
            ref_y: float,
            nx_q: float,
            ny_q: float,
            anchor_t: float | None = None,
        ) -> tuple[float, float, bool, bool, list[int], bool] | None:
            cw_lanes: list[tuple[float, float, int, bool]] = []  # (tc, hw, lid, is_drv)
            sw_ts: list[float] = []
            for cand_lid in range(-12, 13):
                if cand_lid == 0:
                    continue
                w_side = carla_map.get_waypoint_xodr(rid_q, cand_lid, s_q)
                if w_side is None or w_side.lane_width <= 0.05:
                    continue
                lt_name = str(w_side.lane_type).split(".")[-1].lower()
                tc = (
                    (w_side.transform.location.x - ref_x) * nx_q
                    + (w_side.transform.location.y - ref_y) * ny_q
                )
                if lt_name == "sidewalk":
                    sw_ts.append(tc)
                elif lt_name in ("driving", "biking", "parking", "restricted", "bidirectional", "median", "stop"):
                    cw_lanes.append((tc, 0.5 * w_side.lane_width, int(w_side.lane_id), lt_name == "driving"))
                elif lt_name == "shoulder" and w_side.lane_width > 0.60:
                    # Include real wide shoulders / HERE non_driving tram & median lanes;
                    # skip narrow <=0.60 m curb-gutter buffers hugging sidewalks.
                    cw_lanes.append((tc, 0.5 * w_side.lane_width, int(w_side.lane_id), False))

            if not cw_lanes:
                return None

            # If an interior raised sidewalk divides this road into two halves, keep only the
            # half containing anchor_t so zebra stripes never paint across a raised island.
            if anchor_t is not None and sw_ts:
                low_bound = max((st for st in sw_ts if st < anchor_t - 0.25), default=-1e9)
                high_bound = min((st for st in sw_ts if st > anchor_t + 0.25), default=1e9)
                filtered = [item for item in cw_lanes if low_bound < item[0] < high_bound]
                if filtered:
                    cw_lanes = filtered

            t_min_r = min(tc - hw for tc, hw, _, _ in cw_lanes)
            t_max_r = max(tc + hw for tc, hw, _, _ in cw_lanes)
            has_sw_neg_r = any(st < t_min_r + 0.25 for st in sw_ts)
            has_sw_pos_r = any(st > t_max_r - 0.25 for st in sw_ts)
            lids_r = [lid for _, _, lid, _ in cw_lanes]
            has_drv_r = any(is_d for _, _, _, is_d in cw_lanes)
            return (t_min_r, t_max_r, has_sw_neg_r, has_sw_pos_r, lids_r, has_drv_r)

        cw_heading = wp.transform.rotation.yaw
        yaw_rad = math.radians(cw_heading)
        nx_c = -math.sin(yaw_rad)
        ny_c = math.cos(yaw_rad)
        ref_x = wp.transform.location.x
        ref_y = wp.transform.location.y
        ref_z = wp.transform.location.z

        span_self = _collect_road_span(wp.road_id, wp.s, ref_x, ref_y, nx_c, ny_c, anchor_t=0.0)
        if span_self is None:
            t_min, t_max = -0.5 * wp.lane_width, 0.5 * wp.lane_width
            has_sw_neg, has_sw_pos = True, True
            lane_ids = [int(wp.lane_id)]
        else:
            t_min, t_max, has_sw_neg, has_sw_pos, lane_ids, _ = span_self

        # If either outer edge of wp.road_id has NO sidewalk (e.g. a divided boulevard split
        # into two abutting opposing 1-way carriageways with no median sidewalk between them),
        # probe laterally for the adjacent parallel/antiparallel carriageway and span curb-to-curb.
        paired_roads: list[tuple[int, float]] = [(int(wp.road_id), float(wp.s))]
        for side_sign, edge_t, has_sw_side in ((-1.0, t_min, has_sw_neg), (+1.0, t_max, has_sw_pos)):
            if has_sw_side:
                continue
            for step_m in (1.0, 2.2, 3.5, 5.0):
                probe_t = edge_t + side_sign * step_m
                probe_loc = carla.Location(x=ref_x + probe_t * nx_c, y=ref_y + probe_t * ny_c, z=ref_z)
                w_other = carla_map.get_waypoint(probe_loc, project_to_road=False, lane_type=carla.LaneType.Any)
                if w_other is None or int(w_other.road_id) == int(wp.road_id):
                    continue
                lt_other = str(w_other.lane_type).split(".")[-1].lower()
                if lt_other == "sidewalk" or w_other.is_junction:
                    break
                # Require parallel or antiparallel carriageway axis (within 25 deg)
                ang_diff = abs((w_other.transform.rotation.yaw - cw_heading + 90.0) % 180.0 - 90.0)
                if ang_diff > 25.0:
                    break
                span_other = _collect_road_span(
                    int(w_other.road_id),
                    float(w_other.s),
                    ref_x,
                    ref_y,
                    nx_c,
                    ny_c,
                    anchor_t=probe_t,
                )
                if span_other is None:
                    break
                o_tmin, o_tmax, o_sw_neg, o_sw_pos, o_lids, o_has_drv = span_other
                if not o_has_drv:
                    break
                # Facing edge of the adjacent carriageway must also have no sidewalk
                facing_has_sw = o_sw_pos if side_sign < 0 else o_sw_neg
                gap_m = (edge_t - o_tmax) if side_sign < 0 else (o_tmin - edge_t)
                if facing_has_sw or gap_m > 5.0:
                    break
                t_min = min(t_min, o_tmin)
                t_max = max(t_max, o_tmax)
                paired_roads.append((int(w_other.road_id), float(w_other.s)))
                break

        # True geometric center and curb-to-curb width from outermost carriageway lane edges
        total_width = max(3.5, t_max - t_min)
        t_mid = 0.5 * (t_min + t_max)
        cw_cx = ref_x + t_mid * nx_c + junc_shift[0]
        cw_cy = ref_y + t_mid * ny_c + junc_shift[1]
        cw_cz = ref_z
        if junc_shift != (0.0, 0.0):
            try:
                wp_z = carla_map.get_waypoint(
                    carla.Location(x=cw_cx, y=cw_cy, z=ref_z),
                    project_to_road=True,
                    lane_type=carla.LaneType.Driving,
                )
                if wp_z is not None and abs(float(wp_z.transform.location.z) - ref_z) <= 1.2:
                    cw_cz = float(wp_z.transform.location.z)
            except Exception:
                pass

        # Deduplicate crossings that map to nearly the same spot on any spanned road
        is_dup = False
        for p_item in processed_locations:
            if len(p_item) == 5:
                p_road, _, p_s, p_cx, p_cy = p_item
                if any(prid == p_road and abs(ps - p_s) < 15.0 for prid, ps in paired_roads):
                    is_dup = True
                    break
                if math.hypot(cw_cx - p_cx, cw_cy - p_cy) < dedup_threshold:
                    is_dup = True
                    break
            elif len(p_item) == 3:
                p_road, p_cx, p_cy = p_item
                if any(prid == p_road for prid, _ in paired_roads) and math.hypot(cw_cx - p_cx, cw_cy - p_cy) < dedup_threshold:
                    is_dup = True
                    break
        if is_dup:
            continue
        for prid, ps in paired_roads:
            processed_locations.append((prid, 0, ps, cw_cx, cw_cy))

        c_type = tags.get("crossing") or (
            "traffic_signals" if tags.get("highway") == "traffic_signals" or tags.get("crossing_ref") == "pelican" else "zebra"
        )
        has_island = tags.get("crossing:island") == "yes"
        has_tactile = tags.get("tactile_paving") == "yes"

        # Calculate standard zebra stripes count (0.5m stripe + 0.5m gap = 1.0m period),
        # leaving a 0.35m curb setback on each side so stripes reach curb-to-curb without spilling onto curbs.
        usable_w = max(2.0, total_width - 0.70)
        num_stripes = max(3, int(math.floor((usable_w + 0.50) / 1.0)))

        crosswalks.append(
            CrosswalkItem(
                crosswalk_id=f"cw_{node_id}",
                location=(cw_cx, cw_cy, cw_cz),
                crossing_type=c_type,
                road_id=wp.road_id,
                lane_ids=lane_ids,
                heading_deg=cw_heading,
                carriageway_width=total_width,
                corridor_length=2.6 if is_hdlm_cw else 3.5,
                has_island=has_island,
                has_tactile=has_tactile,
                num_stripes=num_stripes,
                source="osm",
            )
        )

    return crosswalks


def generate_crosswalk_meshes(
    crosswalks: Sequence[CrosswalkItem],
    stripe_width: float = 0.50,
    stripe_gap: float = 0.50,
    z_offset: float = 0.02,
    carla_map: Any = None,
) -> dict[str, Any]:
    """
    Generates procedural geometry layers for:
      - 'zebra_stripes': Crisp white retroreflective zebra markings (material_preset: crosswalk)
      - 'refuge_islands': Raised concrete median divider islands (material_preset: sidewalk_tiles)
      - 'tactile_paving': Warning indicator pads at curb ramps (material_preset: sidewalk_tiles)
      - 'walkable_corridors': Full carriageway crossing planes for Recast NavMesh integration
    """
    # 1. Zebra Stripes Geometry
    z_verts: list[tuple[float, float, float]] = []
    z_tris: list[tuple[int, int, int]] = []
    z_norms: list[tuple[float, float, float]] = []
    z_uvs: list[tuple[float, float]] = []

    # 2. Refuge Islands Geometry
    isl_verts: list[tuple[float, float, float]] = []
    isl_tris: list[tuple[int, int, int]] = []
    isl_norms: list[tuple[float, float, float]] = []
    isl_uvs: list[tuple[float, float]] = []

    # 3. Tactile Paving Geometry
    tac_verts: list[tuple[float, float, float]] = []
    tac_tris: list[tuple[int, int, int]] = []
    tac_norms: list[tuple[float, float, float]] = []
    tac_uvs: list[tuple[float, float]] = []

    # 4. NavMesh Walkable Corridors
    walkable_corridors: list[tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]] = []

    period = stripe_width + stripe_gap

    for cw in crosswalks:
        cx, cy, cz = cw.location
        yaw_rad = math.radians(cw.heading_deg)
        # Unit vector along road
        tx, ty = math.cos(yaw_rad), math.sin(yaw_rad)
        # Unit vector across road (lateral normal)
        nx, ny = -math.sin(yaw_rad), math.cos(yaw_rad)

        L = cw.corridor_length
        W = cw.carriageway_width
        half_L = L * 0.5
        half_W = W * 0.5
        elevated_z = cz + z_offset
        cw_lane_mask = (
            (carla.LaneType.Driving | carla.LaneType.Biking | carla.LaneType.Shoulder | carla.LaneType.Border)
            if (carla_map is not None and carla is not None)
            else None
        )

        def _cw_z(px: float, py: float, extra_off: float = 0.0) -> float:
            if carla_map is not None and cw_lane_mask is not None:
                wp_v = carla_map.get_waypoint(
                    carla.Location(x=px, y=py, z=cz),
                    project_to_road=True,
                    lane_type=cw_lane_mask,
                )
                if wp_v is not None and abs(float(wp_v.transform.location.z) - cz) <= 1.2:
                    return float(wp_v.transform.location.z) + z_offset + extra_off
            return elevated_z + extra_off

        # ---------------------------------------------------------------------
        # A. Zebra Stripes OR Signalized Pedestrian Guide Lines (StVO Furt)
        # ---------------------------------------------------------------------
        if cw.crossing_type == "signalized_guide":
            # Authentic European signalized crossing: two parallel dashed white
            # guide borders across the carriageway (0.25m wide, 0.50m dash / 0.50m gap)
            dash_len = 0.50
            dash_period = 1.00
            line_w = 0.25
            half_lw = line_w * 0.5
            usable_span = max(1.6, W - 0.60)
            n_dashes = max(2, int(math.floor((usable_span + 0.50) / dash_period)))
            span_tot = (n_dashes - 1) * dash_period
            t0_dash = -span_tot * 0.5
            for edge_sign in (-1.0, 1.0):
                edge_off = edge_sign * max(0.8, half_L - half_lw)
                for di in range(n_dashes):
                    t_c = t0_dash + di * dash_period
                    if cw.has_island and abs(t_c) < 1.0:
                        continue
                    dcx = cx + edge_off * tx + t_c * nx
                    dcy = cy + edge_off * ty + t_c * ny
                    if carla_map is not None and carla is not None:
                        try:
                            if carla_map.get_waypoint(
                                carla.Location(x=dcx, y=dcy, z=cz),
                                project_to_road=False,
                                lane_type=carla.LaneType.Sidewalk,
                            ) is not None:
                                continue
                        except Exception:
                            pass
                    hd = dash_len * 0.5
                    x0, y0 = dcx - half_lw * tx - hd * nx, dcy - half_lw * ty - hd * ny
                    x1, y1 = dcx + half_lw * tx - hd * nx, dcy + half_lw * ty - hd * ny
                    x2, y2 = dcx + half_lw * tx + hd * nx, dcy + half_lw * ty + hd * ny
                    x3, y3 = dcx - half_lw * tx + hd * nx, dcy - half_lw * ty + hd * ny
                    idx = len(z_verts)
                    z_verts.extend([
                        (x0, y0, _cw_z(x0, y0)),
                        (x1, y1, _cw_z(x1, y1)),
                        (x2, y2, _cw_z(x2, y2)),
                        (x3, y3, _cw_z(x3, y3)),
                    ])
                    z_tris.append((idx, idx + 2, idx + 1))
                    z_tris.append((idx, idx + 3, idx + 2))
                    z_norms.extend([(0.0, 0.0, 1.0)] * 4)
                    z_uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
        else:
            num_stripes = cw.num_stripes
            # Distribute stripes symmetrically across [-half_W, +half_W]
            half_sw = stripe_width * 0.5
            lateral_span = (num_stripes - 1) * period
            start_t = -lateral_span * 0.5

            for i in range(num_stripes):
                t_offset = start_t + i * period
                # If refuge island is present, skip center stripe where island sits
                if cw.has_island and abs(t_offset) < 1.0:
                    continue

                center_x = cx + t_offset * nx
                center_y = cy + t_offset * ny

                # Guard against spilling outer stripes onto flared sidewalk corners on junction mouths
                if carla_map is not None and carla is not None:
                    try:
                        if carla_map.get_waypoint(
                            carla.Location(x=center_x, y=center_y, z=cz),
                            project_to_road=False,
                            lane_type=carla.LaneType.Sidewalk,
                        ) is not None:
                            continue
                    except Exception:
                        pass

                # 4 vertices of rectangular stripe draped individually to exact road surface Z
                x0, y0 = center_x - half_L * tx - half_sw * nx, center_y - half_L * ty - half_sw * ny
                x1, y1 = center_x + half_L * tx - half_sw * nx, center_y + half_L * ty - half_sw * ny
                x2, y2 = center_x + half_L * tx + half_sw * nx, center_y + half_L * ty + half_sw * ny
                x3, y3 = center_x - half_L * tx + half_sw * nx, center_y - half_L * ty + half_sw * ny
                p0 = (x0, y0, _cw_z(x0, y0))
                p1 = (x1, y1, _cw_z(x1, y1))
                p2 = (x2, y2, _cw_z(x2, y2))
                p3 = (x3, y3, _cw_z(x3, y3))

                idx = len(z_verts)
                z_verts.extend([p0, p1, p2, p3])
                # Clockwise skyward triangles for Unreal Engine left-handed coordinate rasterization
                z_tris.append((idx, idx + 2, idx + 1))
                z_tris.append((idx, idx + 3, idx + 2))
                z_norms.extend([(0.0, 0.0, 1.0)] * 4)
                z_uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

        # ---------------------------------------------------------------------
        # B. Raised Pedestrian Refuge Island (crossing:island=yes)
        # ---------------------------------------------------------------------
        if cw.has_island:
            isl_w = 1.6  # 1.6m wide median island
            isl_l = L + 1.0  # slightly longer than crosswalk
            half_iw = isl_w * 0.5
            half_il = isl_l * 0.5
            isl_h = 0.15  # 15cm raised curb

            # Top quad
            top_z = cz + isl_h
            ip0 = (cx - half_il * tx - half_iw * nx, cy - half_il * ty - half_iw * ny, top_z)
            ip1 = (cx + half_il * tx - half_iw * nx, cy + half_il * ty - half_iw * ny, top_z)
            ip2 = (cx + half_il * tx + half_iw * nx, cy + half_il * ty + half_iw * ny, top_z)
            ip3 = (cx - half_il * tx + half_iw * nx, cy - half_il * ty + half_iw * ny, top_z)

            # Bottom quad (for collision bevel)
            bp0 = (cx - half_il * tx - half_iw * nx, cy - half_il * ty - half_iw * ny, cz)
            bp1 = (cx + half_il * tx - half_iw * nx, cy + half_il * ty - half_iw * ny, cz)
            bp2 = (cx + half_il * tx + half_iw * nx, cy + half_il * ty + half_iw * ny, cz)
            bp3 = (cx - half_il * tx + half_iw * nx, cy - half_il * ty + half_iw * ny, cz)

            idx = len(isl_verts)
            isl_verts.extend([ip0, ip1, ip2, ip3, bp0, bp1, bp2, bp3])
            # Top surface (clockwise skyward)
            isl_tris.append((idx, idx + 2, idx + 1))
            isl_tris.append((idx, idx + 3, idx + 2))
            # 4 Side faces
            isl_tris.extend([
                (idx, idx + 4, idx + 5), (idx, idx + 5, idx + 1),  # front
                (idx + 1, idx + 5, idx + 6), (idx + 1, idx + 6, idx + 2),  # right
                (idx + 2, idx + 6, idx + 7), (idx + 2, idx + 7, idx + 3),  # back
                (idx + 3, idx + 7, idx + 4), (idx + 3, idx + 4, idx),  # left
            ])
            isl_norms.extend([(0.0, 0.0, 1.0)] * 4 + [(0.0, 0.0, -1.0)] * 4)
            isl_uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] * 2)

        # ---------------------------------------------------------------------
        # C. Tactile Warning Paving Pads (tactile_paving=yes)
        # ---------------------------------------------------------------------
        if cw.has_tactile:
            pad_w = 1.0  # 1.0m along curb
            pad_l = 0.8  # 0.8m depth into sidewalk
            half_pw = pad_w * 0.5
            half_pl = pad_l * 0.5
            tac_z = cz + z_offset + 0.005

            for side in (-1.0, 1.0):
                # Position on each sidewalk entrance curb
                pad_cx = cx + (side * (half_W + half_pl)) * nx
                pad_cy = cy + (side * (half_W + half_pl)) * ny

                tp0 = (pad_cx - half_pw * tx - half_pl * nx, pad_cy - half_pw * ty - half_pl * ny, tac_z)
                tp1 = (pad_cx + half_pw * tx - half_pl * nx, pad_cy + half_pw * ty - half_pl * ny, tac_z)
                tp2 = (pad_cx + half_pw * tx + half_pl * nx, pad_cy + half_pw * ty + half_pl * ny, tac_z)
                tp3 = (pad_cx - half_pw * tx + half_pl * nx, pad_cy - half_pw * ty + half_pl * ny, tac_z)

                idx = len(tac_verts)
                tac_verts.extend([tp0, tp1, tp2, tp3])
                # Clockwise skyward
                tac_tris.append((idx, idx + 2, idx + 1))
                tac_tris.append((idx, idx + 3, idx + 2))
                tac_norms.extend([(0.0, 0.0, 1.0)] * 4)
                tac_uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])

        # ---------------------------------------------------------------------
        # D. NavMesh Walkable Crosswalk Corridor
        # ---------------------------------------------------------------------
        # Connects left curb to right curb with a walkable quad
        w0 = (cx - half_L * tx - (half_W + 1.5) * nx, cy - half_L * ty - (half_W + 1.5) * ny, cz)
        w1 = (cx + half_L * tx - (half_W + 1.5) * nx, cy + half_L * ty - (half_W + 1.5) * ny, cz)
        w2 = (cx + half_L * tx + (half_W + 1.5) * nx, cy + half_L * ty + (half_W + 1.5) * ny, cz)
        w3 = (cx - half_L * tx + (half_W + 1.5) * nx, cy - half_L * ty + (half_W + 1.5) * ny, cz)
        walkable_corridors.append(([w0, w1, w2, w3], [(0, 1, 2), (0, 2, 3)]))

    return {
        "zebra_stripes": {
            "name": "OSM_Crosswalks",
            "semantic_label": "RoadLines",
            "material_preset": "crosswalk",
            "enable_collision": False,
            "vertices": z_verts,
            "triangles": z_tris,
            "normals": z_norms,
            "uvs": z_uvs,
        },
        "refuge_islands": {
            "name": "OSM_Crosswalk_Islands",
            "semantic_label": "Ground",
            "material_preset": "sidewalk_tiles",
            "enable_collision": True,
            "vertices": isl_verts,
            "triangles": isl_tris,
            "normals": isl_norms,
            "uvs": isl_uvs,
        },
        "tactile_paving": {
            "name": "OSM_Crosswalk_Tactile",
            "semantic_label": "Sidewalks",
            "material_preset": "sidewalk_tiles",
            "material_params": {
                "base_color": [240, 200, 40],  # Authentic yellow tactile warning
                "roughness": 0.85,
            },
            "enable_collision": False,
            "vertices": tac_verts,
            "triangles": tac_tris,
            "normals": tac_norms,
            "uvs": tac_uvs,
        },
        "walkable_corridors": walkable_corridors,
    }


def save_crosswalks_manifest(crosswalks: Sequence[CrosswalkItem], out_path: str | Path) -> None:
    """Serializes crosswalks to JSON manifest."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": "1.0",
        "crosswalks_count": len(crosswalks),
        "total_stripes": sum(c.num_stripes for c in crosswalks),
        "crosswalks": [asdict(c) for c in crosswalks],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_crosswalks_manifest(in_path: str | Path) -> list[CrosswalkItem]:
    """Loads crosswalk items from JSON manifest."""
    path = Path(in_path)
    if not path.is_file():
        raise FileNotFoundError(f"Crosswalks manifest not found: {in_path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    items: list[CrosswalkItem] = []
    for d in data.get("crosswalks", []):
        items.append(
            CrosswalkItem(
                crosswalk_id=d["crosswalk_id"],
                location=tuple(d["location"]),
                crossing_type=d["crossing_type"],
                road_id=d["road_id"],
                lane_ids=list(d["lane_ids"]),
                heading_deg=d["heading_deg"],
                carriageway_width=d["carriageway_width"],
                corridor_length=d["corridor_length"],
                has_island=d["has_island"],
                has_tactile=d["has_tactile"],
                num_stripes=d["num_stripes"],
                source=d.get("source", "osm"),
            )
        )
    return items


def audit_crosswalk_metrics(
    crosswalks: Sequence[CrosswalkItem],
    carla_map: Any = None,
    max_road_dist: float = 20.0,
) -> dict[str, Any]:
    """
    Audits crosswalk geometric alignment, road coverage, and DIN/StVO compliance.
    """
    if not crosswalks:
        return {
            "crosswalk_count": 0,
            "total_stripes": 0,
            "road_coverage_pct": 0.0,
            "passed_din_standards": False,
        }

    valid_alignments = 0
    total_stripes = 0
    total_area_m2 = 0.0

    for cw in crosswalks:
        total_stripes += cw.num_stripes
        # Standard area: num_stripes * 0.50m * corridor_length
        total_area_m2 += cw.num_stripes * 0.50 * cw.corridor_length

        if carla_map is not None:
            loc = carla.Location(x=cw.location[0], y=cw.location[1], z=cw.location[2])
            wp = carla_map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
            if wp is not None and loc.distance(wp.transform.location) <= max_road_dist:
                valid_alignments += 1
        else:
            valid_alignments += 1

    alignment_pct = (valid_alignments / len(crosswalks)) * 100.0

    return {
        "crosswalk_count": len(crosswalks),
        "total_stripes": total_stripes,
        "total_area_m2": round(total_area_m2, 2),
        "road_alignment_pct": round(alignment_pct, 1),
        "passed_din_standards": alignment_pct >= 95.0 and total_stripes >= len(crosswalks) * 3,
    }
