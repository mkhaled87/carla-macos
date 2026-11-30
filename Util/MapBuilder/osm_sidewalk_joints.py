#!/usr/bin/env python3
"""
Continuous Sidewalk Joint Generator for CARLA Map Maker.

Bridges missing sidewalks around intersections, junctions, T-junction straight-through
edges, road bends, and corridor transitions by tracing the exact 2D boundary contour
of the drivable asphalt envelope (corridor + junction lanes + gutter buffers).

Key guarantees:
  - Zero traffic hindrance: joints are derived strictly from the exterior contour of
    the asphalt envelope (and validated against raw driving lanes), so central medians
    never extend across cross-traffic lanes and open road mouths are never capped.
  - Natural intersection curvature: curb joints follow the exact turning-lane geometry
    around every corner, smoothly spliced into adjacent corridor sidewalk endpoints.
  - Watertight UE CW-wound 3D geometry: elevated walkable deck (matching CARLA's
    0.1524 m sidewalk height), beveled inner curb + gutter, and submerged skirts.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence
import xml.etree.ElementTree as ET

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore

try:
    from Util.MapBuilder.osm_curbs import CurbRunPoint, extract_sidewalk_curb_runs
    from Util.MapBuilder.cmesh import write_cmesh_file
except ImportError:
    from osm_curbs import CurbRunPoint, extract_sidewalk_curb_runs  # type: ignore
    try:
        from cmesh import write_cmesh_file  # type: ignore
    except ImportError:
        write_cmesh_file = None  # type: ignore


NON_SIDEWALK_LANE_TYPES = frozenset({
    "driving",
    "biking",
    "shoulder",
    "parking",
    "bidirectional",
    "restricted",
    "stop",
    "border",
})


@dataclass
class SidewalkJointConfig:
    enabled: bool = True
    res_m: float = 0.15                  # Raster contour resolution (15 cm)
    junction_gutter_pad_m: float = 0.38  # Pad junction lanes to match corridor gutter shoulder
    open_end_ext_m: float = 8.0          # Virtual exit corridor at unlinked road mouths
    min_arc_length_m: float = 0.40       # Ignore sub-40 cm micro-slivers
    max_arc_length_m: float = 68.0       # Max continuous joint span around a single wide plaza/junction
    sample_step_m: float = 0.50          # Output mesh sampling interval
    deck_elevation_m: float = 0.1518     # -0.6mm below LibCarla 0.1524m deck -> zero Z-fighting
    curb_elevation_m: float = 0.1542     # -0.8mm below osm_curbs 0.1550m curb -> zero Z-fighting
    gutter_elevation_m: float = 0.0112   # -0.8mm below osm_curbs 0.0120m gutter -> zero Z-fighting
    gutter_width_m: float = 0.34         # Seals road asphalt seam cleanly around tight corners
    chamfer_size_m: float = 0.03         # 3 cm 45-deg curb bevel
    submerge_depth_m: float = 0.08       # Foundation skirt drop (-8 cm)
    min_sidewalk_width_m: float = 0.35   # Minimum clamped width on narrow islands/medians
    smooth_iters: int = 8                # Smooths staircase noise without pulling off tight asphalt corners
    cluster_radius_m: float = 60.0       # Spatial clustering radius for local rasters
    cluster_margin_m: float = 22.0       # Extra bbox padding around each cluster
    water_clearance_m: float = 0.45      # River/water setback margin so joints never overhang water


@dataclass
class _SidewalkEndpoint:
    ep_id: int
    run_id: int
    is_start: bool
    cx: float
    cy: float
    ox: float
    oy: float
    z: float
    tx: float       # Unit tangent pointing OUT of the sidewalk run into the gap
    ty: float
    nx: float       # Unit normal pointing FROM sidewalk INTO roadway asphalt
    ny: float
    side_sign: int  # -1 if road is on (tx,ty) x (nx,ny) < 0 side (EXIT along +L), +1 if ENTER
    width: float


@dataclass
class SidewalkJointArc:
    start_ep_id: int
    end_ep_id: int
    curb_pts: list[tuple[float, float]]   # Ordered inner curb curve from P -> Q
    outer_pts: list[tuple[float, float]]  # Ordered outer edge curve from P -> Q
    normals_in: list[tuple[float, float]] # Unit road-facing normals along curb_pts
    z_vals: list[float]
    length_m: float


def _normalize(vx: float, vy: float) -> tuple[float, float]:
    L = math.hypot(vx, vy)
    if L < 1e-8:
        return (1.0, 0.0)
    return (vx / L, vy / L)


def _polyline_length(pts: Sequence[tuple[float, float]]) -> float:
    return sum(
        math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        for i in range(len(pts) - 1)
    )


def _resample_polyline(pts: Sequence[tuple[float, float]], step: float) -> list[tuple[float, float]]:
    if len(pts) < 2:
        return list(pts)
    cum = [0.0]
    for i in range(len(pts) - 1):
        cum.append(cum[-1] + math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]))
    total = cum[-1]
    if total < 1e-4:
        return [pts[0], pts[-1]]
    n_seg = max(2, int(round(total / max(step, 0.1))))
    out: list[tuple[float, float]] = [pts[0]]
    j = 0
    for k in range(1, n_seg):
        target = total * (k / n_seg)
        while j < len(cum) - 2 and cum[j + 1] < target:
            j += 1
        seg_l = max(cum[j + 1] - cum[j], 1e-8)
        t = max(0.0, min(1.0, (target - cum[j]) / seg_l))
        out.append((
            pts[j][0] + t * (pts[j + 1][0] - pts[j][0]),
            pts[j][1] + t * (pts[j + 1][1] - pts[j][1]),
        ))
    out.append(pts[-1])
    return out


def _sample_road_asphalt_ribbons(
    carla_map: Any,
    xodr_xml_content: str,
    config: SidewalkJointConfig,
) -> tuple[
    list[tuple[tuple[float, float, float, float], list[tuple[float, float, float, float]], bool]],
    list[tuple[tuple[float, float, float, float], list[tuple[float, float]]]],
]:
    """
    Samples all non-sidewalk lane ribbons from OpenDRIVE and synthesizes virtual
    traffic-exit polygons at unlinked open driving-lane ends.

    Returns:
      - lane_ribbons: list of (bbox, [(lx, ly, rx, ry), ...], is_driving_raw)
        Note: junction non-sidewalk lanes are returned BOTH padded (+junction_gutter_pad_m,
        is_driving_raw=False) and raw driving (is_driving_raw=True).
      - virtual_exits: list of (bbox, 4-corner polygon) for unlinked open driving mouths.
    """
    root = ET.fromstring(xodr_xml_content)
    lane_ribbons: list[tuple[tuple[float, float, float, float], list[tuple[float, float, float, float]], bool]] = []
    virtual_exits: list[tuple[tuple[float, float, float, float], list[tuple[float, float]]]] = []

    for road in root.findall("road"):
        rid = int(road.get("id", "0"))
        jid = int(road.get("junction", "-1"))
        length = float(road.get("length", "0.0"))
        if length < 0.2:
            continue

        link = road.find("link")
        has_pred = link is not None and link.find("predecessor") is not None
        has_succ = link is not None and link.find("successor") is not None
        is_junc = jid != -1

        ls = road.find("./lanes/laneSection[1]")
        if ls is None:
            continue

        step = 0.5 if (is_junc or length <= 40.0) else 1.0
        n_steps = max(2, int(math.ceil(length / step)))

        for side in ("left", "right"):
            side_el = ls.find(side)
            if side_el is None:
                continue
            for lane in side_el.findall("lane"):
                ltype = lane.get("type", "")
                if ltype not in NON_SIDEWALK_LANE_TYPES:
                    continue
                lid = int(lane.get("id", "0"))
                is_drv = ltype == "driving"
                pad = config.junction_gutter_pad_m if is_junc else 0.0

                raw_strip: list[tuple[float, float, float, float]] = []
                pad_strip: list[tuple[float, float, float, float]] = []
                first_wp = None
                last_wp = None

                for i in range(n_steps + 1):
                    s = min(float(i) * step, length)
                    # Clamp slightly inside [0, length] to avoid libcarla end epsilon misses
                    s_q = min(max(s, 0.01), max(0.01, length - 0.01))
                    wp = carla_map.get_waypoint_xodr(rid, lid, s_q)
                    if wp is None or wp.lane_width < 0.05:
                        continue
                    if first_wp is None:
                        first_wp = wp
                    last_wp = wp
                    loc = wp.transform.location
                    yaw = math.radians(wp.transform.rotation.yaw)
                    px, py = -math.sin(yaw), math.cos(yaw)
                    hw = 0.5 * wp.lane_width
                    raw_strip.append((
                        loc.x - hw * px, loc.y - hw * py,
                        loc.x + hw * px, loc.y + hw * py,
                    ))
                    if pad > 0.0:
                        hw_p = hw + pad
                        pad_strip.append((
                            loc.x - hw_p * px, loc.y - hw_p * py,
                            loc.x + hw_p * px, loc.y + hw_p * py,
                        ))

                if len(raw_strip) >= 2:
                    xs = [p[0] for p in raw_strip] + [p[2] for p in raw_strip]
                    ys = [p[1] for p in raw_strip] + [p[3] for p in raw_strip]
                    bbox = (min(xs), min(ys), max(xs), max(ys))
                    lane_ribbons.append((bbox, raw_strip, is_drv))
                    if pad_strip:
                        xs_p = [p[0] for p in pad_strip] + [p[2] for p in pad_strip]
                        ys_p = [p[1] for p in pad_strip] + [p[3] for p in pad_strip]
                        lane_ribbons.append(((min(xs_p), min(ys_p), max(xs_p), max(ys_p)), pad_strip, False))

                # Virtual traffic-exit corridor at open unlinked driving-lane mouths
                if is_drv and config.open_end_ext_m > 0.5 and first_wp is not None and last_wp is not None:
                    ext_l = config.open_end_ext_m
                    for is_start_end, wp_end, linked in (
                        (True, first_wp, has_pred),
                        (False, last_wp, has_succ),
                    ):
                        if linked:
                            continue
                        loc = wp_end.transform.location
                        yaw = math.radians(wp_end.transform.rotation.yaw)
                        fx, fy = math.cos(yaw), math.sin(yaw)
                        # In CARLA RHT, right lanes (lid < 0) travel along +s; left lanes (lid > 0) along -s
                        if (is_start_end and lid < 0) or ((not is_start_end) and lid > 0):
                            out_fx, out_fy = -fx, -fy
                        else:
                            out_fx, out_fy = fx, fy
                        px, py = -out_fy, out_fx
                        hw = 0.5 * wp_end.lane_width + 0.35
                        q0 = (loc.x - hw * px, loc.y - hw * py)
                        q1 = (loc.x + hw * px, loc.y + hw * py)
                        q2 = (loc.x + ext_l * out_fx + hw * px, loc.y + ext_l * out_fy + hw * py)
                        q3 = (loc.x + ext_l * out_fx - hw * px, loc.y + ext_l * out_fy - hw * py)
                        poly = [q0, q1, q2, q3]
                        xs = [p[0] for p in poly]
                        ys = [p[1] for p in poly]
                        virtual_exits.append(((min(xs), min(ys), max(xs), max(ys)), poly))

    return lane_ribbons, virtual_exits


def _extract_open_sidewalk_endpoints(
    runs: Sequence[Sequence[CurbRunPoint]],
) -> tuple[
    list[_SidewalkEndpoint],
    list[tuple[tuple[float, float, float, float], list[tuple[float, float, float, float]]]],
]:
    """
    Extracts open sidewalk endpoints and sidewalk ribbon strips (trimmed slightly back
    from endpoints for existing-sidewalk overlap testing).
    """
    endpoints: list[_SidewalkEndpoint] = []
    sw_ribbons: list[tuple[tuple[float, float, float, float], list[tuple[float, float, float, float]]]] = []
    next_ep_id = 0

    for run_id, run in enumerate(runs):
        if len(run) < 2:
            continue

        # Build sidewalk ribbon (trimmed 1 step at each end so endpoints stay cleanly uncovered)
        trim = 1 if len(run) >= 4 else 0
        sub_run = run[trim : len(run) - trim] if trim else run
        strip: list[tuple[float, float, float, float]] = []
        for p in sub_run:
            hw = 0.5 * p.lane_width
            strip.append((
                p.x + hw * p.inner_ux, p.y + hw * p.inner_uy,
                p.x - hw * p.inner_ux, p.y - hw * p.inner_uy,
            ))
        if len(strip) >= 2:
            xs = [q[0] for q in strip] + [q[2] for q in strip]
            ys = [q[1] for q in strip] + [q[3] for q in strip]
            sw_ribbons.append(((min(xs), min(ys), max(xs), max(ys)), strip))

        # Start endpoint (run[0], outward tangent points from run[1] -> run[0])
        p0, p1 = run[0], run[1]
        c0x = p0.x + 0.5 * p0.lane_width * p0.inner_ux
        c0y = p0.y + 0.5 * p0.lane_width * p0.inner_uy
        o0x = p0.x - 0.5 * p0.lane_width * p0.inner_ux
        o0y = p0.y - 0.5 * p0.lane_width * p0.inner_uy
        c1x = p1.x + 0.5 * p1.lane_width * p1.inner_ux
        c1y = p1.y + 0.5 * p1.lane_width * p1.inner_uy
        t0x, t0y = _normalize(c0x - c1x, c0y - c1y)
        cross0 = t0x * p0.inner_uy - t0y * p0.inner_ux
        endpoints.append(_SidewalkEndpoint(
            ep_id=next_ep_id,
            run_id=run_id,
            is_start=True,
            cx=c0x, cy=c0y, ox=o0x, oy=o0y, z=p0.z,
            tx=t0x, ty=t0y, nx=p0.inner_ux, ny=p0.inner_uy,
            side_sign=-1 if cross0 < 0.0 else 1,
            width=p0.lane_width,
        ))
        next_ep_id += 1

        # End endpoint (run[-1], outward tangent points from run[-2] -> run[-1])
        pn, pm = run[-1], run[-2]
        cnx = pn.x + 0.5 * pn.lane_width * pn.inner_ux
        cny = pn.y + 0.5 * pn.lane_width * pn.inner_uy
        onx = pn.x - 0.5 * pn.lane_width * pn.inner_ux
        ony = pn.y - 0.5 * pn.lane_width * pn.inner_uy
        cmx = pm.x + 0.5 * pm.lane_width * pm.inner_ux
        cmy = pm.y + 0.5 * pm.lane_width * pm.inner_uy
        tnx, tny = _normalize(cnx - cmx, cny - cmy)
        crossn = tnx * pn.inner_uy - tny * pn.inner_ux
        endpoints.append(_SidewalkEndpoint(
            ep_id=next_ep_id,
            run_id=run_id,
            is_start=False,
            cx=cnx, cy=cny, ox=onx, oy=ony, z=pn.z,
            tx=tnx, ty=tny, nx=pn.inner_ux, ny=pn.inner_uy,
            side_sign=-1 if crossn < 0.0 else 1,
            width=pn.lane_width,
        ))
        next_ep_id += 1

    # Filter out already-flush corridor-to-corridor sidewalk joins (< 0.40 m apart, collinear)
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, ep in enumerate(endpoints):
        grid[(int(math.floor(ep.cx / 5.0)), int(math.floor(ep.cy / 5.0)))].append(idx)

    already_flush: set[int] = set()
    for i, a in enumerate(endpoints):
        if i in already_flush:
            continue
        gx0, gy0 = int(math.floor(a.cx / 5.0)), int(math.floor(a.cy / 5.0))
        for gx in (gx0 - 1, gx0, gx0 + 1):
            for gy in (gy0 - 1, gy0, gy0 + 1):
                for j in grid.get((gx, gy), ()):
                    if j <= i or j in already_flush:
                        continue
                    b = endpoints[j]
                    if a.run_id == b.run_id or a.side_sign == b.side_sign:
                        continue
                    if math.hypot(a.cx - b.cx, a.cy - b.cy) < 0.40:
                        if (a.tx * b.tx + a.ty * b.ty) < -0.70:
                            already_flush.add(i)
                            already_flush.add(j)
                            break
                if i in already_flush:
                    break
            if i in already_flush:
                break

    open_eps = [ep for idx, ep in enumerate(endpoints) if idx not in already_flush]
    return open_eps, sw_ribbons


def _cluster_endpoints(
    endpoints: Sequence[_SidewalkEndpoint],
    radius_m: float = 55.0,
) -> list[list[_SidewalkEndpoint]]:
    n = len(endpoints)
    if n == 0:
        return []
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    cell = max(10.0, radius_m)
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, ep in enumerate(endpoints):
        grid[(int(math.floor(ep.cx / cell)), int(math.floor(ep.cy / cell)))].append(i)

    r2 = radius_m * radius_m
    for i, a in enumerate(endpoints):
        gx0, gy0 = int(math.floor(a.cx / cell)), int(math.floor(a.cy / cell))
        for gx in (gx0 - 1, gx0, gx0 + 1):
            for gy in (gy0 - 1, gy0, gy0 + 1):
                for j in grid.get((gx, gy), ()):
                    if j <= i:
                        continue
                    b = endpoints[j]
                    dx, dy = a.cx - b.cx, a.cy - b.cy
                    if dx * dx + dy * dy <= r2:
                        _union(i, j)

    groups: dict[int, list[_SidewalkEndpoint]] = defaultdict(list)
    for i, ep in enumerate(endpoints):
        groups[_find(i)].append(ep)
    return [g for g in groups.values() if len(g) >= 2]


def _smooth_and_clamp_curb(
    pts: list[tuple[float, float]],
    mask_asphalt: np.ndarray,
    x0: float,
    y0: float,
    res: float,
    iters: int = 6,
) -> list[tuple[float, float]]:
    """
    Applies Laplacian smoothing to interior curb vertices while pinning endpoints.
    Any interior vertex that sits inside `mask_asphalt == 1` is pushed outward along
    its local outward normal (-n_in, where n_in = (+ty, -tx)) until clear of asphalt.
    """
    if len(pts) <= 2:
        return list(pts)
    h, w = mask_asphalt.shape
    cur = list(pts)
    for _ in range(iters):
        nxt = [cur[0]]
        for i in range(1, len(cur) - 1):
            mx = 0.25 * cur[i - 1][0] + 0.50 * cur[i][0] + 0.25 * cur[i + 1][0]
            my = 0.25 * cur[i - 1][1] + 0.50 * cur[i][1] + 0.25 * cur[i + 1][1]
            ix = int(round((mx - x0) / res))
            iy = int(round((my - y0) / res))
            if 0 <= ix < w and 0 <= iy < h and mask_asphalt[iy, ix] == 0:
                nxt.append((mx, my))
            else:
                # Try pushing outward from asphalt along -n_in = (-ty, +tx)
                tx, ty = _normalize(cur[i + 1][0] - cur[i - 1][0], cur[i + 1][1] - cur[i - 1][1])
                out_x, out_y = -ty, tx
                pushed = cur[i]
                for step_k in (1, 2, 3):
                    qx = mx + step_k * res * out_x
                    qy = my + step_k * res * out_y
                    qix = int(round((qx - x0) / res))
                    qiy = int(round((qy - y0) / res))
                    if 0 <= qix < w and 0 <= qiy < h and mask_asphalt[qiy, qix] == 0:
                        pushed = (qx, qy)
                        break
                nxt.append(pushed)
        nxt.append(cur[-1])
        cur = nxt
    return cur


def _remove_outer_bowties(
    curb_pts: Sequence[tuple[float, float]],
    outer_pts: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """
    Eliminates inner-corner self-intersections (bowties) on the outer sidewalk curve
    when the inner curb radius is tighter than the sidewalk width. Pins outer_pts[0]
    and outer_pts[-1] so the joint stitches cleanly to adjacent corridor sidewalks.
    """
    n = len(outer_pts)
    if n <= 2:
        return outer_pts
    out = list(outer_pts)
    for _ in range(8):
        changed = False
        for i in range(n - 1):
            cdx = curb_pts[i + 1][0] - curb_pts[i][0]
            cdy = curb_pts[i + 1][1] - curb_pts[i][1]
            odx = out[i + 1][0] - out[i][0]
            ody = out[i + 1][1] - out[i][1]
            # Negative dot product means outer segment reversed direction (folded over itself)
            if (cdx * odx + cdy * ody) < -1e-4:
                mx = 0.5 * (out[i][0] + out[i + 1][0])
                my = 0.5 * (out[i][1] + out[i + 1][1])
                if i > 0:
                    out[i] = (mx, my)
                if i + 1 < n - 1:
                    out[i + 1] = (mx, my)
                changed = True
        if not changed:
            break
    return out


def extract_sidewalk_joint_arcs(
    carla_map: Any,
    xodr_xml_content: str,
    config: SidewalkJointConfig | None = None,
    cycleways: list[Any] | None = None,
    region_bbox: tuple[float, float, float, float] | None = None,
    water_polygons: Sequence[Sequence[tuple[float, float]]] | None = None,
) -> tuple[list[SidewalkJointArc], dict[str, Any]]:
    """
    Computes continuous sidewalk joint arcs across all intersections, junctions,
    and corridor gaps using local asphalt-envelope contour tracing.
    """
    if config is None:
        config = SidewalkJointConfig()
    if carla_map is None or cv2 is None:
        return [], {"joints": 0, "reason": "carla_map or cv2 unavailable"}

    runs = extract_sidewalk_curb_runs(
        carla_map=carla_map,
        xodr_xml_content=xodr_xml_content,
        step=config.sample_step_m,
        cycleways=cycleways,
    )
    open_eps, sw_ribbons = _extract_open_sidewalk_endpoints(runs)
    if region_bbox is not None:
        rx0, ry0, rx1, ry1 = region_bbox
        open_eps = [ep for ep in open_eps if rx0 <= ep.cx <= rx1 and ry0 <= ep.cy <= ry1]

    if len(open_eps) < 2:
        return [], {"joints": 0, "open_endpoints": len(open_eps)}

    lane_ribbons, virtual_exits = _sample_road_asphalt_ribbons(carla_map, xodr_xml_content, config)

    # Spatial index over ribbons & virtual exits (100 m cells) for fast cluster queries
    cell_sz = 100.0
    lane_grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (bb, _, _) in enumerate(lane_ribbons):
        for gx in range(int(math.floor(bb[0] / cell_sz)), int(math.floor(bb[2] / cell_sz)) + 1):
            for gy in range(int(math.floor(bb[1] / cell_sz)), int(math.floor(bb[3] / cell_sz)) + 1):
                lane_grid[(gx, gy)].append(idx)

    exit_grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (bb, _) in enumerate(virtual_exits):
        for gx in range(int(math.floor(bb[0] / cell_sz)), int(math.floor(bb[2] / cell_sz)) + 1):
            for gy in range(int(math.floor(bb[1] / cell_sz)), int(math.floor(bb[3] / cell_sz)) + 1):
                exit_grid[(gx, gy)].append(idx)

    sw_grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (bb, _) in enumerate(sw_ribbons):
        for gx in range(int(math.floor(bb[0] / cell_sz)), int(math.floor(bb[2] / cell_sz)) + 1):
            for gy in range(int(math.floor(bb[1] / cell_sz)), int(math.floor(bb[3] / cell_sz)) + 1):
                sw_grid[(gx, gy)].append(idx)

    water_polys_indexed: list[tuple[tuple[float, float, float, float], list[tuple[float, float]]]] = []
    water_grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    if water_polygons:
        for poly in water_polygons:
            if not poly or len(poly) < 3:
                continue
            xs_w = [float(p[0]) for p in poly]
            ys_w = [float(p[1]) for p in poly]
            bb_w = (min(xs_w), min(ys_w), max(xs_w), max(ys_w))
            w_idx = len(water_polys_indexed)
            water_polys_indexed.append((bb_w, [(float(p[0]), float(p[1])) for p in poly]))
            for gx in range(int(math.floor(bb_w[0] / cell_sz)), int(math.floor(bb_w[2] / cell_sz)) + 1):
                for gy in range(int(math.floor(bb_w[1] / cell_sz)), int(math.floor(bb_w[3] / cell_sz)) + 1):
                    water_grid[(gx, gy)].append(w_idx)

    clusters = _cluster_endpoints(open_eps, radius_m=config.cluster_radius_m)
    res = config.res_m
    margin = config.cluster_margin_m

    arcs: list[SidewalkJointArc] = []
    used_eps: set[int] = set()
    rejected_stats = defaultdict(int)

    # Guard giant merged urban clusters by tiling into overlapping windows if bbox > 260 m
    work_clusters: list[tuple[list[_SidewalkEndpoint], tuple[float, float, float, float]]] = []
    for cl in clusters:
        xs = [ep.cx for ep in cl]
        ys = [ep.cy for ep in cl]
        bx0, by0, bx1, by1 = min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin
        if (bx1 - bx0) <= 260.0 and (by1 - by0) <= 260.0:
            work_clusters.append((cl, (bx0, by0, bx1, by1)))
        else:
            # Subdivide large dense city core into 180 m tiles with 40 m overlap
            tile_step = 180.0
            tile_ov = 40.0
            tx = bx0
            while tx < bx1:
                ty = by0
                while ty < by1:
                    wx0, wy0 = tx - tile_ov, ty - tile_ov
                    wx1, wy1 = tx + tile_step + tile_ov, ty + tile_step + tile_ov
                    sub = [ep for ep in cl if wx0 + 10.0 <= ep.cx <= wx1 - 10.0 and wy0 + 10.0 <= ep.cy <= wy1 - 10.0]
                    if len(sub) >= 2:
                        work_clusters.append((sub, (wx0, wy0, wx1, wy1)))
                    ty += tile_step
                tx += tile_step

    def _fill_ribbon(mask: np.ndarray, strip: list[tuple[float, float, float, float]], x0: float, y0: float) -> None:
        h, w = mask.shape
        for i in range(len(strip) - 1):
            a = strip[i]
            b = strip[i + 1]
            poly = np.array([
                [int(round((a[0] - x0) / res)), int(round((a[1] - y0) / res))],
                [int(round((a[2] - x0) / res)), int(round((a[3] - y0) / res))],
                [int(round((b[2] - x0) / res)), int(round((b[3] - y0) / res))],
                [int(round((b[0] - x0) / res)), int(round((b[1] - y0) / res))],
            ], dtype=np.int32)
            if poly[:, 0].max() < 0 or poly[:, 0].min() >= w or poly[:, 1].max() < 0 or poly[:, 1].min() >= h:
                continue
            cv2.fillConvexPoly(mask, poly, 1)

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    for cl_eps, (x0, y0, x1, y1) in work_clusters:
        W = int(math.ceil((x1 - x0) / res)) + 1
        H = int(math.ceil((y1 - y0) / res)) + 1
        if W < 10 or H < 10 or W * H > 12_000_000:
            continue

        mask_asphalt = np.zeros((H, W), dtype=np.uint8)
        mask_drv_raw = np.zeros((H, W), dtype=np.uint8)
        mask_sw = np.zeros((H, W), dtype=np.uint8)
        mask_vexit = np.zeros((H, W), dtype=np.uint8)
        mask_water = np.zeros((H, W), dtype=np.uint8)

        # Gather overlapping ribbons from spatial grid
        gx0, gx1 = int(math.floor(x0 / cell_sz)), int(math.floor(x1 / cell_sz))
        gy0, gy1 = int(math.floor(y0 / cell_sz)), int(math.floor(y1 / cell_sz))

        seen_l: set[int] = set()
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for idx in lane_grid.get((gx, gy), ()):
                    if idx in seen_l:
                        continue
                    seen_l.add(idx)
                    bb, strip, is_drv_raw = lane_ribbons[idx]
                    if bb[2] < x0 or bb[0] > x1 or bb[3] < y0 or bb[1] > y1:
                        continue
                    _fill_ribbon(mask_asphalt, strip, x0, y0)
                    if is_drv_raw:
                        _fill_ribbon(mask_drv_raw, strip, x0, y0)

        seen_e: set[int] = set()
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for idx in exit_grid.get((gx, gy), ()):
                    if idx in seen_e:
                        continue
                    seen_e.add(idx)
                    bb, poly_w = virtual_exits[idx]
                    if bb[2] < x0 or bb[0] > x1 or bb[3] < y0 or bb[1] > y1:
                        continue
                    poly = np.array(
                        [[int(round((px - x0) / res)), int(round((py - y0) / res))] for px, py in poly_w],
                        dtype=np.int32,
                    )
                    cv2.fillConvexPoly(mask_asphalt, poly, 1)
                    cv2.fillConvexPoly(mask_vexit, poly, 1)

        seen_s: set[int] = set()
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for idx in sw_grid.get((gx, gy), ()):
                    if idx in seen_s:
                        continue
                    seen_s.add(idx)
                    bb, strip = sw_ribbons[idx]
                    if bb[2] < x0 or bb[0] > x1 or bb[3] < y0 or bb[1] > y1:
                        continue
                    _fill_ribbon(mask_sw, strip, x0, y0)

        if water_polys_indexed:
            seen_w: set[int] = set()
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    for idx in water_grid.get((gx, gy), ()):
                        if idx in seen_w:
                            continue
                        seen_w.add(idx)
                        bb, poly_w = water_polys_indexed[idx]
                        if bb[2] < x0 or bb[0] > x1 or bb[3] < y0 or bb[1] > y1:
                            continue
                        poly = np.array(
                            [[int(round((px - x0) / res)), int(round((py - y0) / res))] for px, py in poly_w],
                            dtype=np.int32,
                        )
                        cv2.fillPoly(mask_water, [poly], 1)
            if mask_water.any() and config.water_clearance_m > 0.0:
                w_rad = max(1, int(round(config.water_clearance_m / res)))
                w_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * w_rad + 1, 2 * w_rad + 1))
                mask_water = cv2.dilate(mask_water, w_k)

        # Dilate virtual-exit mask slightly so contour walks hugging a phantom dead-end
        # exit corridor (e.g. riverside dead-end stubs or disconnected arms) are cleanly
        # detected and rejected instead of generating 20-40 m hanging U-turn peninsulas.
        if mask_vexit.any():
            ve_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            mask_vexit = cv2.dilate(mask_vexit, ve_k)

        # Seal sub-35cm numerical cracks between adjacent lanes
        mask_asphalt = cv2.morphologyEx(mask_asphalt, cv2.MORPH_CLOSE, close_k)
        # Erode raw driving mask by 1 px (0.15 m) for interior safety checks so curb vertices
        # sitting right on the geometric outer edge of a lane without a gutter buffer do not
        # trigger false-positive 1-pixel raster grazes while real encroachments are still caught.
        erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask_drv_core = cv2.erode(mask_drv_raw, erode_k)

        # Extract all contours (outer boundaries + interior islands/courtyards)
        contours, _ = cv2.findContours(mask_asphalt, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue

        # Convert contours to oriented world polylines where walking forward (+idx)
        # ALWAYS keeps mask_asphalt == 1 in direction n_in = (+ty, -tx) (side_sign == -1).
        oriented_loops: list[list[tuple[float, float]]] = []
        loop_normals: list[list[tuple[float, float]]] = []
        loop_tangents: list[list[tuple[float, float]]] = []

        for cnt in contours:
            if len(cnt) < 8:
                continue
            pts_px = cnt[:, 0, :]  # (N, 2) in (ix, iy)
            # Subsample slightly to ~0.45 m spacing before orienting to reduce pixel staircase noise
            step_v = max(1, int(round(0.45 / res)))
            pts_sub = pts_px[::step_v]
            if len(pts_sub) < 6:
                continue
            world_pts = [(x0 + float(p[0]) * res, y0 + float(p[1]) * res) for p in pts_sub]
            n_v = len(world_pts)

            # Vote which side has mask_asphalt == 1
            votes_neg = 0  # n = (+ty, -tx) hits asphalt
            votes_pos = 0  # n = (-ty, +tx) hits asphalt
            stride = max(1, n_v // 40)
            for i in range(0, n_v, stride):
                p_prev = world_pts[(i - 1) % n_v]
                p_next = world_pts[(i + 1) % n_v]
                tx, ty = _normalize(p_next[0] - p_prev[0], p_next[1] - p_prev[1])
                # Candidate n_neg = (+ty, -tx) -> t x n_neg = -1
                for sign_flag, (nx, ny) in ((-1, (ty, -tx)), (1, (-ty, tx))):
                    qx = world_pts[i][0] + 0.45 * nx
                    qy = world_pts[i][1] + 0.45 * ny
                    ix = int(round((qx - x0) / res))
                    iy = int(round((qy - y0) / res))
                    if 0 <= ix < W and 0 <= iy < H and mask_asphalt[iy, ix] > 0:
                        if sign_flag == -1:
                            votes_neg += 1
                        else:
                            votes_pos += 1
            if votes_neg == 0 and votes_pos == 0:
                continue
            if votes_pos > votes_neg:
                world_pts.reverse()

            tangs: list[tuple[float, float]] = []
            norms: list[tuple[float, float]] = []
            shifted_pts: list[tuple[float, float]] = []
            for i in range(n_v):
                p_prev = world_pts[(i - 1) % n_v]
                p_next = world_pts[(i + 1) % n_v]
                tx, ty = _normalize(p_next[0] - p_prev[0], p_next[1] - p_prev[1])
                nx, ny = ty, -tx  # Always points into mask_asphalt == 1!
                tangs.append((tx, ty))
                norms.append((nx, ny))
                # cv2.findContours traces pixel centers 0.5 px INSIDE mask_asphalt == 1;
                # shift outward by 0.65 * res onto the true geometric curb boundary.
                shifted_pts.append((
                    world_pts[i][0] - 0.65 * res * nx,
                    world_pts[i][1] - 0.65 * res * ny,
                ))

            oriented_loops.append(shifted_pts)
            loop_tangents.append(tangs)
            loop_normals.append(norms)

        if not oriented_loops:
            continue

        # Project cluster endpoints onto oriented contour loops
        # loop_id -> list[(vertex_idx, ep, role)]
        loop_hits: dict[int, list[tuple[int, _SidewalkEndpoint, str]]] = defaultdict(list)

        for ep in cl_eps:
            if ep.ep_id in used_eps:
                continue
            # Require endpoint to be well inside this tile (not near tile border)
            if ep.cx < x0 + 8.0 or ep.cx > x1 - 8.0 or ep.cy < y0 + 8.0 or ep.cy > y1 - 8.0:
                continue

            best_d = 2.5
            best_match: tuple[int, int, str] | None = None
            role = "EXIT" if ep.side_sign == -1 else "ENTER"

            for l_idx, wpts in enumerate(oriented_loops):
                norms = loop_normals[l_idx]
                tangs = loop_tangents[l_idx]
                for v_idx, (wx, wy) in enumerate(wpts):
                    d = math.hypot(wx - ep.cx, wy - ep.cy)
                    if d >= best_d:
                        continue
                    # Road-facing normal must agree (prevents snapping across a narrow median!)
                    if (norms[v_idx][0] * ep.nx + norms[v_idx][1] * ep.ny) < 0.25:
                        continue
                    # Tangent compatibility: EXIT leaves along +tang; ENTER arrives along +tang (opp ep.t)
                    tdot = tangs[v_idx][0] * ep.tx + tangs[v_idx][1] * ep.ty
                    if role == "EXIT" and tdot < -0.35:
                        continue
                    if role == "ENTER" and tdot > 0.35:
                        continue
                    best_d = d
                    best_match = (l_idx, v_idx, role)

            if best_match is not None:
                loop_hits[best_match[0]].append((best_match[1], ep, best_match[2]))

        # Walk each loop cyclically: every EXIT -> next ENTER is a candidate sidewalk joint!
        for l_idx, hits in loop_hits.items():
            if len(hits) < 2:
                continue
            hits.sort(key=lambda h: h[0])
            wpts = oriented_loops[l_idx]
            n_v = len(wpts)

            for k in range(len(hits)):
                idx_a, ep_a, role_a = hits[k]
                idx_b, ep_b, role_b = hits[(k + 1) % len(hits)]
                if role_a != "EXIT" or role_b != "ENTER":
                    continue
                if ep_a.ep_id in used_eps or ep_b.ep_id in used_eps:
                    continue
                if ep_a.run_id == ep_b.run_id:
                    rejected_stats["same_run"] += 1
                    continue

                # Extract cyclic contour vertices from idx_a -> idx_b
                if idx_b >= idx_a:
                    raw_arc = wpts[idx_a : idx_b + 1]
                else:
                    raw_arc = wpts[idx_a:] + wpts[: idx_b + 1]

                # Guard against contours running along the tile border
                touches_border = any(
                    px <= x0 + 1.5 or px >= x1 - 1.5 or py <= y0 + 1.5 or py >= y1 - 1.5
                    for px, py in raw_arc
                )
                if touches_border:
                    rejected_stats["tile_border"] += 1
                    continue

                arc_len = _polyline_length(raw_arc)
                if arc_len < config.min_arc_length_m:
                    rejected_stats["too_short"] += 1
                    continue
                if arc_len > config.max_arc_length_m:
                    rejected_stats["too_long"] += 1
                    continue

                # Reject arcs that trace around a phantom virtual-exit dead-end corridor
                # (eliminates 20-40 m hanging U-turn peninsulas at riverside stubs & disconnected arms).
                if len(raw_arc) >= 3 and mask_vexit.any():
                    ve_hits = 0
                    for px, py in raw_arc[1:-1]:
                        ix = int(round((px - x0) / res))
                        iy = int(round((py - y0) / res))
                        if 0 <= ix < W and 0 <= iy < H and mask_vexit[iy, ix] > 0:
                            ve_hits += 1
                    if ve_hits >= 4 or (ve_hits / max(len(raw_arc) - 2, 1)) >= 0.15:
                        rejected_stats["virtual_exit_loop"] += 1
                        continue

                # Reject arcs that walk along an ALREADY existing corridor sidewalk
                if len(raw_arc) >= 3:
                    sw_overlap = 0
                    interior = raw_arc[1:-1]
                    for px, py in interior:
                        # Check slightly outward from curb into the sidewalk body
                        ix = int(round((px - x0) / res))
                        iy = int(round((py - y0) / res))
                        if 0 <= ix < W and 0 <= iy < H and mask_sw[iy, ix] > 0:
                            sw_overlap += 1
                    if (sw_overlap / max(len(interior), 1)) >= 0.45:
                        rejected_stats["already_sidewalk"] += 1
                        continue

                # Splice exact corridor sidewalk curb endpoints & trim micro-hooks near splice.
                # If an endpoint sits inside mask_drv_core (because a junction turning lane flares
                # wider than the corridor road), anchor at the exterior contour point instead of
                # diving backward across the flared driving lane.
                ix_a = int(round((ep_a.cx - x0) / res))
                iy_a = int(round((ep_a.cy - y0) / res))
                a_in_drv = 0 <= ix_a < W and 0 <= iy_a < H and mask_drv_core[iy_a, ix_a] > 0
                start_c = raw_arc[0] if a_in_drv else (ep_a.cx, ep_a.cy)

                ix_b = int(round((ep_b.cx - x0) / res))
                iy_b = int(round((ep_b.cy - y0) / res))
                b_in_drv = 0 <= ix_b < W and 0 <= iy_b < H and mask_drv_core[iy_b, ix_b] > 0
                end_c = raw_arc[-1] if b_in_drv else (ep_b.cx, ep_b.cy)

                # Detect collinear stepped corridor transitions where a 2-4 m missing-sidewalk sliver
                # creates a deep rectangular notch in mask_asphalt (e.g., Unter den Linden Road 1445/1406).
                # Replace the >120 deg / >1.35x detour inward hairpin with a direct cubic Hermite S-step!
                chord_len = math.hypot(end_c[0] - start_c[0], end_c[1] - start_c[1])
                n_dot_eps = ep_a.nx * ep_b.nx + ep_a.ny * ep_b.ny
                raw_turn_deg = 0.0
                for ti in range(1, len(raw_arc) - 1):
                    v1x = raw_arc[ti][0] - raw_arc[ti - 1][0]
                    v1y = raw_arc[ti][1] - raw_arc[ti - 1][1]
                    v2x = raw_arc[ti + 1][0] - raw_arc[ti][0]
                    v2y = raw_arc[ti + 1][1] - raw_arc[ti][1]
                    l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                    if l1 > 1e-4 and l2 > 1e-4:
                        dt = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
                        raw_turn_deg += math.degrees(math.acos(dt))

                detour_ratio = arc_len / max(chord_len, 0.1)
                used_direct_s_step = False
                if (
                    n_dot_eps > 0.85
                    and 0.4 <= chord_len <= 12.0
                    and (detour_ratio > 1.35 or raw_turn_deg > 120.0)
                ):
                    # Direct cubic Hermite S-curve from start_c (tangent ep_a.t) to end_c (tangent -ep_b.t)
                    n_h = max(6, int(math.ceil(chord_len / max(config.sample_step_m, 0.25))))
                    t_mag = 0.45 * chord_len
                    m0x, m0y = ep_a.tx * t_mag, ep_a.ty * t_mag
                    m1x, m1y = -ep_b.tx * t_mag, -ep_b.ty * t_mag
                    s_curve: list[tuple[float, float]] = []
                    for hi in range(n_h + 1):
                        u = hi / n_h
                        u2 = u * u
                        u3 = u2 * u
                        h00 = 2.0 * u3 - 3.0 * u2 + 1.0
                        h10 = u3 - 2.0 * u2 + u
                        h01 = -2.0 * u3 + 3.0 * u2
                        h11 = u3 - u2
                        s_curve.append((
                            h00 * start_c[0] + h10 * m0x + h01 * end_c[0] + h11 * m1x,
                            h00 * start_c[1] + h10 * m0y + h01 * end_c[1] + h11 * m1y,
                        ))
                    curb_final = _resample_polyline(s_curve, step=config.sample_step_m)
                    used_direct_s_step = True
                elif detour_ratio > 2.6 and raw_turn_deg > 240.0:
                    # Reject pathological U-turn hairpin loops
                    rejected_stats["hairpin_loop"] += 1
                    continue
                else:
                    trimmed = [
                        p for p in raw_arc
                        if math.hypot(p[0] - start_c[0], p[1] - start_c[1]) > 0.45
                        and math.hypot(p[0] - end_c[0], p[1] - end_c[1]) > 0.45
                    ]
                    curb_raw = [start_c] + trimmed + [end_c]
                    curb_dense = _resample_polyline(curb_raw, step=config.sample_step_m)
                    curb_smooth = _smooth_and_clamp_curb(
                        curb_dense, mask_asphalt, x0, y0, res, iters=config.smooth_iters
                    )
                    curb_final = _resample_polyline(curb_smooth, step=config.sample_step_m)

                # Reject joints whose curb walks over water polygons
                if mask_water.any() and len(curb_final) >= 2:
                    w_hits = 0
                    for px, py in curb_final:
                        ix = int(round((px - x0) / res))
                        iy = int(round((py - y0) / res))
                        if 0 <= ix < W and 0 <= iy < H and mask_water[iy, ix] > 0:
                            w_hits += 1
                    if (w_hits / len(curb_final)) >= 0.15:
                        rejected_stats["over_water"] += 1
                        continue

                # Hard driving-lane safety gate: NEVER allow any interior curb vertex inside driving core
                hits_drv = False
                for px, py in curb_final[1:-1]:
                    ix = int(round((px - x0) / res))
                    iy = int(round((py - y0) / res))
                    if 0 <= ix < W and 0 <= iy < H and mask_drv_core[iy, ix] > 0:
                        hits_drv = True
                        break
                if hits_drv:
                    rejected_stats["hits_driving"] += 1
                    continue

                # Compute road-facing unit normals along curb_final, smoothly blended to endpoints
                m = len(curb_final)
                normals_in: list[tuple[float, float]] = []
                for i in range(m):
                    if i == 0:
                        normals_in.append((ep_a.nx, ep_a.ny))
                    elif i == m - 1:
                        normals_in.append((ep_b.nx, ep_b.ny))
                    else:
                        tx, ty = _normalize(
                            curb_final[i + 1][0] - curb_final[i - 1][0],
                            curb_final[i + 1][1] - curb_final[i - 1][1],
                        )
                        normals_in.append((ty, -tx))  # Points into asphalt (side_sign == -1)

                # Ray-march outward along -n_in to clamp sidewalk width safely against:
                #   (1) opposing road asphalt (mask_asphalt == 1),
                #   (2) existing corridor sidewalks (mask_sw == 1), and
                #   (3) the exact analytical cut-face half-spaces of BOTH adjacent corridor
                #       sidewalks (ep_a and ep_b), so the joint fits dead-flush between them
                #       without ever protruding behind a corridor sidewalk's cut face!
                outer_pts: list[tuple[float, float]] = []
                z_vals: list[float] = []

                # Outward end-cap cut-face constraints:
                # For a point P on the joint side of ep_a's cut face, dot(P - c_a, t_out_a) >= 0.
                # Only apply each cut-face plane when the joint actually leaves in front of that face
                # (i.e. ep_b lies in the positive half-space of ep_a's cut face, or close to a corner).
                use_plane_a = (not a_in_drv) and (
                    (ep_b.cx - ep_a.cx) * ep_a.tx + (ep_b.cy - ep_a.cy) * ep_a.ty > -0.2
                )
                use_plane_b = (not b_in_drv) and (
                    (ep_a.cx - ep_b.cx) * ep_b.tx + (ep_a.cy - ep_b.cy) * ep_b.ty > -0.2
                )

                for i in range(m):
                    frac = i / max(m - 1, 1)
                    z_vals.append(ep_a.z + frac * (ep_b.z - ep_a.z))
                    if i == 0 and not a_in_drv:
                        outer_pts.append((ep_a.ox, ep_a.oy))
                        continue
                    if i == m - 1 and not b_in_drv:
                        outer_pts.append((ep_b.ox, ep_b.oy))
                        continue
                    w_target = ep_a.width + frac * (ep_b.width - ep_a.width)
                    cx_i, cy_i = curb_final[i]
                    out_x, out_y = -normals_in[i][0], -normals_in[i][1]
                    w_safe = w_target

                    # Analytical clamp against corridor A cut-face plane: dot(c + d*out - c_a, t_a) >= 0
                    if use_plane_a:
                        num_a = (cx_i - ep_a.cx) * ep_a.tx + (cy_i - ep_a.cy) * ep_a.ty
                        den_a = out_x * ep_a.tx + out_y * ep_a.ty
                        if num_a >= -0.05 and den_a < -1e-4:
                            d_hit_a = max(0.0, num_a / (-den_a))
                            if d_hit_a < w_safe:
                                w_safe = d_hit_a

                    # Analytical clamp against corridor B cut-face plane: dot(c + d*out - c_b, t_b) >= 0
                    if use_plane_b:
                        num_b = (cx_i - ep_b.cx) * ep_b.tx + (cy_i - ep_b.cy) * ep_b.ty
                        den_b = out_x * ep_b.tx + out_y * ep_b.ty
                        if num_b >= -0.05 and den_b < -1e-4:
                            d_hit_b = max(0.0, num_b / (-den_b))
                            if d_hit_b < w_safe:
                                w_safe = d_hit_b

                    # Step outward in 0.15 m increments; stop before hitting opposing asphalt,
                    # existing sidewalk, or river/water polygons (global water clipping)
                    steps_r = int(math.ceil(w_safe / res))
                    for sr in range(1, steps_r + 1):
                        dist_r = min(w_safe, sr * res)
                        qx = cx_i + dist_r * out_x
                        qy = cy_i + dist_r * out_y
                        ix = int(round((qx - x0) / res))
                        iy = int(round((qy - y0) / res))
                        if 0 <= ix < W and 0 <= iy < H:
                            if mask_water[iy, ix] > 0:
                                w_safe = max(0.05, dist_r - res)
                                break
                            if sr >= 2 and mask_asphalt[iy, ix] > 0:
                                w_safe = max(config.min_sidewalk_width_m, dist_r - 0.25)
                                break
                            if sr >= 2 and mask_sw[iy, ix] > 0:
                                w_safe = max(0.15, dist_r - res)
                                break
                    outer_pts.append((cx_i + w_safe * out_x, cy_i + w_safe * out_y))

                outer_pts = _remove_outer_bowties(curb_final, outer_pts)

                # Clamp endpoint outer vertices too if they would fall inside water
                if mask_water.any():
                    for oi in range(len(outer_pts)):
                        opx, opy = outer_pts[oi]
                        ix = int(round((opx - x0) / res))
                        iy = int(round((opy - y0) / res))
                        if 0 <= ix < W and 0 <= iy < H and mask_water[iy, ix] > 0:
                            cpx, cpy = curb_final[oi]
                            dx_o, dy_o = opx - cpx, opy - cpy
                            d_len = math.hypot(dx_o, dy_o)
                            if d_len > 1e-4:
                                ux, uy = dx_o / d_len, dy_o / d_len
                                safe_d = 0.0
                                for step_k in range(1, int(math.ceil(d_len / res)) + 1):
                                    td = min(d_len, step_k * res)
                                    tix = int(round((cpx + td * ux - x0) / res))
                                    tiy = int(round((cpy + td * uy - y0) / res))
                                    if 0 <= tix < W and 0 <= tiy < H and mask_water[tiy, tix] > 0:
                                        break
                                    safe_d = td
                                outer_pts[oi] = (cpx + safe_d * ux, cpy + safe_d * uy)
                    # Reject degenerate water-pinched slivers
                    avg_w = sum(
                        math.hypot(outer_pts[i][0] - curb_final[i][0], outer_pts[i][1] - curb_final[i][1])
                        for i in range(len(curb_final))
                    ) / max(len(curb_final), 1)
                    if avg_w < 0.20:
                        rejected_stats["over_water"] += 1
                        continue

                # Verify outer edge also stays completely off driving lane cores
                outer_hits_drv = False
                for px, py in outer_pts[1:-1]:
                    ix = int(round((px - x0) / res))
                    iy = int(round((py - y0) / res))
                    if 0 <= ix < W and 0 <= iy < H and mask_drv_core[iy, ix] > 0:
                        outer_hits_drv = True
                        break
                if outer_hits_drv:
                    rejected_stats["outer_hits_driving"] += 1
                    continue

                arcs.append(SidewalkJointArc(
                    start_ep_id=ep_a.ep_id,
                    end_ep_id=ep_b.ep_id,
                    curb_pts=curb_final,
                    outer_pts=outer_pts,
                    normals_in=normals_in,
                    z_vals=z_vals,
                    length_m=_polyline_length(curb_final),
                ))
                used_eps.add(ep_a.ep_id)
                used_eps.add(ep_b.ep_id)

    metrics = {
        "open_endpoints": len(open_eps),
        "matched_endpoints": len(used_eps),
        "joints": len(arcs),
        "total_joint_length_m": round(sum(a.length_m for a in arcs), 2),
        "rejected": dict(rejected_stats),
    }
    return arcs, metrics


def _simplify_joint_arc(
    arc: SidewalkJointArc,
    tol_xy: float = 0.025,
    tol_z: float = 0.01,
    max_angle_deg: float = 3.0,
) -> SidewalkJointArc:
    """
    Adaptive Douglas-Peucker simplification for a sidewalk joint arc.
    Collapses redundant straight-line samples while keeping curved intersection
    corners and width transitions within tight tolerances (`tol_xy` = 2.5 cm).
    """
    n = len(arc.curb_pts)
    if n <= 2:
        return arc

    # Cumulative arc length along curb for linear interpolation parameter t
    cum = [0.0] * n
    for i in range(1, n):
        cum[i] = cum[i - 1] + math.hypot(
            arc.curb_pts[i][0] - arc.curb_pts[i - 1][0],
            arc.curb_pts[i][1] - arc.curb_pts[i - 1][1],
        )

    tol_xy2 = tol_xy * tol_xy
    cos_tol = math.cos(math.radians(max_angle_deg))

    keep = [False] * n
    keep[0] = True
    keep[n - 1] = True

    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a <= 1:
            continue
        ds = cum[b] - cum[a]
        inv_ds = (1.0 / ds) if ds > 1e-6 else 0.0
        cax, cay = arc.curb_pts[a]
        cbx, cby = arc.curb_pts[b]
        oax, oay = arc.outer_pts[a]
        obx, oby = arc.outer_pts[b]
        za, zb = arc.z_vals[a], arc.z_vals[b]
        nax, nay = arc.normals_in[a]
        nbx, nby = arc.normals_in[b]

        max_err = -1.0
        split_idx = -1
        for k in range(a + 1, b):
            t = (cum[k] - cum[a]) * inv_ds if inv_ds > 0.0 else (k - a) / (b - a)

            ecx = arc.curb_pts[k][0] - (cax + t * (cbx - cax))
            ecy = arc.curb_pts[k][1] - (cay + t * (cby - cay))
            d2_c = ecx * ecx + ecy * ecy

            eox = arc.outer_pts[k][0] - (oax + t * (obx - oax))
            eoy = arc.outer_pts[k][1] - (oay + t * (oby - oay))
            d2_o = eox * eox + eoy * eoy

            dz = abs(arc.z_vals[k] - (za + t * (zb - za)))

            nx = nax + t * (nbx - nax)
            ny = nay + t * (nby - nay)
            nlen = math.hypot(nx, ny)
            ndot = (
                (arc.normals_in[k][0] * nx + arc.normals_in[k][1] * ny) / nlen
                if nlen > 1e-6
                else 1.0
            )

            if (d2_c > tol_xy2) or (d2_o > tol_xy2) or (dz > tol_z) or (ndot < cos_tol):
                err = max(
                    math.sqrt(max(d2_c, d2_o)) / max(tol_xy, 1e-6),
                    dz / max(tol_z, 1e-6),
                    (1.0 - ndot) / max(1.0 - cos_tol, 1e-6),
                )
                if err > max_err:
                    max_err = err
                    split_idx = k

        if split_idx != -1:
            keep[split_idx] = True
            stack.append((a, split_idx))
            stack.append((split_idx, b))

    idxs = [i for i in range(n) if keep[i]]
    return SidewalkJointArc(
        start_ep_id=arc.start_ep_id,
        end_ep_id=arc.end_ep_id,
        curb_pts=[arc.curb_pts[i] for i in idxs],
        outer_pts=[arc.outer_pts[i] for i in idxs],
        normals_in=[arc.normals_in[i] for i in idxs],
        z_vals=[arc.z_vals[i] for i in idxs],
        length_m=arc.length_m,
    )


def build_sidewalk_joints_geometry(
    arcs: Sequence[SidewalkJointArc],
    config: SidewalkJointConfig | None = None,
    split_curbs: bool = True,
) -> dict[str, Any]:
    """
    Builds watertight UE CW-wound 3D meshes for sidewalk joint decks + inner curbs + skirts.
    Uses adaptive arc simplification and shared-vertex quad strips for compact geometry.

    When ``split_curbs=True`` (default), returns top deck + outer skirt in the top-level
    ``vertices/triangles/normals/uvs`` (for ``MI_Sidewalk_Apartment``) and the beveled inner
    curb + drainage gutter in ``curbs`` (for ``MI_Curb_01``), matching corridor sidewalks 1:1.
    """
    if config is None:
        config = SidewalkJointConfig()

    deck_verts: list[tuple[float, float, float]] = []
    deck_tris: list[tuple[int, int, int]] = []
    deck_norms: list[tuple[float, float, float]] = []
    deck_uvs: list[tuple[float, float]] = []

    curb_verts: list[tuple[float, float, float]] = []
    curb_tris: list[tuple[int, int, int]] = []
    curb_norms: list[tuple[float, float, float]] = []
    curb_uvs: list[tuple[float, float]] = []

    z_deck = config.deck_elevation_m
    z_curb = config.curb_elevation_m
    z_gut = config.gutter_elevation_m
    z_bot = -config.submerge_depth_m
    B = config.chamfer_size_m
    W_gut = config.gutter_width_m

    def _emit_oriented_tri_idx(
        v_buf: list[tuple[float, float, float]],
        t_buf: list[tuple[int, int, int]],
        ia: int,
        ib: int,
        ic: int,
        norm: tuple[float, float, float],
    ) -> None:
        a, b, c = v_buf[ia], v_buf[ib], v_buf[ic]
        # UE CW front-face normal for (a, b, c) is Cross(c - a, b - a)
        e1x, e1y, e1z = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        e2x, e2y, e2z = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        fx = e1y * e2z - e1z * e2y
        fy = e1z * e2x - e1x * e2z
        fz = e1x * e2y - e1y * e2x
        if (fx * fx + fy * fy + fz * fz) < 1e-10:
            return
        if (fx * norm[0] + fy * norm[1] + fz * norm[2]) >= 0.0:
            t_buf.append((ia, ib, ic))
        else:
            t_buf.append((ia, ic, ib))

    def _append_oriented_strip(
        v_buf: list[tuple[float, float, float]],
        t_buf: list[tuple[int, int, int]],
        n_buf: list[tuple[float, float, float]],
        uv_buf: list[tuple[float, float]],
        edge_a: list[tuple[float, float, float]],
        edge_b: list[tuple[float, float, float]],
        norms: list[tuple[float, float, float]],
        uv_a: list[tuple[float, float]],
        uv_b: list[tuple[float, float]],
    ) -> None:
        m = len(edge_a)
        if m < 2:
            return
        base_idx = len(v_buf)
        for i in range(m):
            v_buf.append(edge_a[i])
            v_buf.append(edge_b[i])
            n_buf.append(norms[i])
            n_buf.append(norms[i])
            uv_buf.append(uv_a[i])
            uv_buf.append(uv_b[i])
        for i in range(m - 1):
            i0 = base_idx + 2 * i      # a0
            i1 = base_idx + 2 * i + 1  # b0
            i2 = base_idx + 2 * i + 3  # b1
            i3 = base_idx + 2 * i + 2  # a1
            n_mid = (
                norms[i][0] + norms[i + 1][0],
                norms[i][1] + norms[i + 1][1],
                norms[i][2] + norms[i + 1][2],
            )
            # Independently orient each triangle so pinched corners never flip!
            _emit_oriented_tri_idx(v_buf, t_buf, i0, i1, i2, n_mid)
            _emit_oriented_tri_idx(v_buf, t_buf, i0, i2, i3, n_mid)

    # Target buffers for curb strips (separate layer when split_curbs=True)
    cv_buf = curb_verts if split_curbs else deck_verts
    ct_buf = curb_tris if split_curbs else deck_tris
    cn_buf = curb_norms if split_curbs else deck_norms
    cuv_buf = curb_uvs if split_curbs else deck_uvs

    for raw_arc in arcs:
        if len(raw_arc.curb_pts) < 2:
            continue
        arc = _simplify_joint_arc(raw_arc)
        m = len(arc.curb_pts)
        if m < 2:
            continue

        s_vals: list[float] = [0.0]
        for i in range(1, m):
            s_vals.append(
                s_vals[-1] + math.hypot(
                    arc.curb_pts[i][0] - arc.curb_pts[i - 1][0],
                    arc.curb_pts[i][1] - arc.curb_pts[i - 1][1],
                )
            )

        ct_pts: list[tuple[float, float, float]] = []
        ot_pts: list[tuple[float, float, float]] = []
        cb_pts: list[tuple[float, float, float]] = []
        gi_pts: list[tuple[float, float, float]] = []
        go_pts: list[tuple[float, float, float]] = []
        gd_pts: list[tuple[float, float, float]] = []
        ob_pts: list[tuple[float, float, float]] = []
        in_norms: list[tuple[float, float, float]] = []
        out_norms: list[tuple[float, float, float]] = []
        cham_norms: list[tuple[float, float, float]] = []
        widths: list[float] = []

        for i in range(m):
            cx, cy = arc.curb_pts[i]
            ox, oy = arc.outer_pts[i]
            nx, ny = arc.normals_in[i]
            z = arc.z_vals[i]
            ct_pts.append((cx - B * nx, cy - B * ny, z + z_deck))
            ot_pts.append((ox, oy, z + z_deck))
            cb_pts.append((cx + 0.01 * nx, cy + 0.01 * ny, z + z_curb - B))
            gi_pts.append((cx + 0.01 * nx, cy + 0.01 * ny, z + z_gut))
            go_pts.append((cx + W_gut * nx, cy + W_gut * ny, z + z_gut))
            gd_pts.append((cx + W_gut * nx, cy + W_gut * ny, z + z_bot))
            ob_pts.append((ox, oy, z + z_bot))
            in_norms.append((nx, ny, 0.0))
            out_norms.append((-nx, -ny, 0.0))
            cham_norms.append((nx * 0.7071, ny * 0.7071, 0.7071))
            widths.append(math.hypot(ox - cx, oy - cy))

        up_norms = [(0.0, 0.0, 1.0)] * m
        # 1. Walkable Top Sidewalk Deck (MI_Sidewalk_Apartment tiled pavement)
        _append_oriented_strip(
            deck_verts, deck_tris, deck_norms, deck_uvs,
            ct_pts, ot_pts, up_norms,
            [(s * 0.5, 0.0) for s in s_vals],
            [(s_vals[i] * 0.5, widths[i] * 0.5) for i in range(m)],
        )
        # 2. Inner 45-degree Curb Chamfer (MI_Curb_01 granite curb)
        _append_oriented_strip(
            cv_buf, ct_buf, cn_buf, cuv_buf,
            cb_pts, ct_pts, cham_norms,
            [(s * 2.0, 0.0) for s in s_vals],
            [(s * 2.0, 0.2) for s in s_vals],
        )
        # 3. Inner Vertical Curb Face
        _append_oriented_strip(
            cv_buf, ct_buf, cn_buf, cuv_buf,
            gi_pts, cb_pts, in_norms,
            [(s * 2.0, 0.0) for s in s_vals],
            [(s * 2.0, 0.8) for s in s_vals],
        )
        # 4. Inner Gutter Channel + Submerged Drop
        _append_oriented_strip(
            cv_buf, ct_buf, cn_buf, cuv_buf,
            go_pts, gi_pts, up_norms,
            [(s * 2.0, 0.0) for s in s_vals],
            [(s * 2.0, 0.5) for s in s_vals],
        )
        _append_oriented_strip(
            cv_buf, ct_buf, cn_buf, cuv_buf,
            gd_pts, go_pts, in_norms,
            [(s * 2.0, 0.0) for s in s_vals],
            [(s * 2.0, 0.2) for s in s_vals],
        )
        # 5. Outer Vertical Skirt Drop (sidewalk outer foundation skirt)
        _append_oriented_strip(
            deck_verts, deck_tris, deck_norms, deck_uvs,
            ob_pts, ot_pts, out_norms,
            [(s * 1.0, 0.0) for s in s_vals],
            [(s * 1.0, 0.5) for s in s_vals],
        )

    return {
        "vertices": deck_verts,
        "triangles": deck_tris,
        "normals": deck_norms,
        "uvs": deck_uvs,
        "curbs": {
            "vertices": curb_verts,
            "triangles": curb_tris,
            "normals": curb_norms,
            "uvs": curb_uvs,
        },
    }


def generate_sidewalk_joints_mesh(
    carla_map: Any,
    xodr_xml_content: str,
    output_cmesh_path: Path | None = None,
    config: SidewalkJointConfig | None = None,
    cycleways: list[Any] | None = None,
    water_polygons: Sequence[Sequence[tuple[float, float]]] | None = None,
    output_curbs_cmesh_path: Path | None = None,
) -> dict[str, Any]:
    """End-to-end sidewalk joint extractor, 3D mesh builder, and optional .cmesh writer."""
    if config is None:
        config = SidewalkJointConfig()
    arcs, metrics = extract_sidewalk_joint_arcs(
        carla_map=carla_map,
        xodr_xml_content=xodr_xml_content,
        config=config,
        cycleways=cycleways,
        water_polygons=water_polygons,
    )
    geom = build_sidewalk_joints_geometry(arcs, config=config, split_curbs=True)
    geom["arcs"] = arcs
    geom["metrics"] = metrics

    if output_cmesh_path is not None and write_cmesh_file is not None and geom["vertices"]:
        output_cmesh_path.parent.mkdir(parents=True, exist_ok=True)
        write_cmesh_file(
            output_cmesh_path,
            vertices=geom["vertices"],
            triangles=geom["triangles"],
            normals=geom["normals"],
            uvs=geom["uvs"],
        )

    curbs_g = geom.get("curbs")
    if output_curbs_cmesh_path is not None and write_cmesh_file is not None and curbs_g and curbs_g["vertices"]:
        output_curbs_cmesh_path.parent.mkdir(parents=True, exist_ok=True)
        write_cmesh_file(
            output_curbs_cmesh_path,
            vertices=curbs_g["vertices"],
            triangles=curbs_g["triangles"],
            normals=curbs_g["normals"],
            uvs=curbs_g["uvs"],
        )

    return geom


def generate_junction_fill_mesh(
    carla_map: Any,
    xodr_xml_content: str,
    output_cmesh_path: Path | None = None,
    res_m: float = 0.50,
    z_offset_m: float = -0.010,
    cap_length_m: float = 5.0,
    arm_snap_m: float = 3.5,
) -> dict[str, Any]:
    """
    Generates skyward-wound (UE front-facing) asphalt fill patches for all
    enclosed interior holes and morphological-closing wedges inside OpenDRIVE
    junctions — matching LibCarla's `GenerateJunctionFill()` geometry with
    correct upward-facing normals and world-space UVs so `.carlamap` bundles
    render seamless junction asphalt even on unpatched CARLA server binaries.
    """
    all_verts: list[tuple[float, float, float]] = []
    all_tris: list[tuple[int, int, int]] = []
    all_norms: list[tuple[float, float, float]] = []
    all_uvs: list[tuple[float, float]] = []

    if carla_map is None or cv2 is None or not xodr_xml_content:
        return {
            "vertices": all_verts,
            "triangles": all_tris,
            "normals": all_norms,
            "uvs": all_uvs,
            "junctions_filled": 0,
            "filled_cells": 0,
        }

    root = ET.fromstring(xodr_xml_content)

    # Parse road metadata: junction id, length, pred/succ road ids
    road_junc: dict[int, int] = {}
    road_len: dict[int, float] = {}
    road_links: dict[int, list[int]] = {}
    for relem in root.findall("road"):
        try:
            rid = int(relem.get("id", "-1"))
            jid = int(relem.get("junction", "-1"))
            rlen = float(relem.get("length", "0.0"))
        except ValueError:
            continue
        road_junc[rid] = jid
        road_len[rid] = rlen
        lks: list[int] = []
        link_el = relem.find("link")
        if link_el is not None:
            for tag in ("predecessor", "successor"):
                el = link_el.find(tag)
                if el is not None and el.get("elementType") == "road":
                    try:
                        lks.append(int(el.get("elementId", "-1")))
                    except ValueError:
                        pass
        road_links[rid] = lks

    # Parse junction -> (connecting_roads, arm_candidates)
    junc_conns: dict[int, set[int]] = defaultdict(set)
    junc_arms: dict[int, set[int]] = defaultdict(set)
    for jelem in root.findall("junction"):
        try:
            jid = int(jelem.get("id", "-1"))
        except ValueError:
            continue
        if jid < 0:
            continue
        for conn in jelem.findall("connection"):
            try:
                crid = int(conn.get("connectingRoad", "-1"))
                irid = int(conn.get("incomingRoad", "-1"))
            except ValueError:
                continue
            if crid >= 0:
                junc_conns[jid].add(crid)
                for lrid in road_links.get(crid, ()):
                    if road_junc.get(lrid, -1) == -1:
                        junc_arms[jid].add(lrid)
            if irid >= 0 and road_junc.get(irid, -1) == -1:
                junc_arms[jid].add(irid)

    if not junc_conns:
        return {
            "vertices": all_verts,
            "triangles": all_tris,
            "normals": all_norms,
            "uvs": all_uvs,
            "junctions_filled": 0,
            "filled_cells": 0,
        }

    # Pre-sample all non-sidewalk lane quads for junction connecting roads
    conn_road_set: set[int] = {crid for crids in junc_conns.values() for crid in crids}
    road_quads: dict[int, list[list[tuple[float, float]]]] = defaultdict(list)
    road_endpoints: dict[int, list[tuple[float, float]]] = defaultdict(list)
    road_z_avg: dict[int, float] = {}
    road_xyz_samples: dict[int, list[tuple[float, float, float]]] = defaultdict(list)

    def _sample_lane_quads(rid: int, step_m: float = 1.5) -> None:
        rlen = road_len.get(rid, 0.0)
        if rlen < 0.1:
            return
        n_steps = max(2, int(math.ceil(rlen / step_m)) + 1)
        s_vals = [rlen * i / (n_steps - 1) for i in range(n_steps)]
        # Probe active non-sidewalk lane IDs at mid-s
        mid_s = 0.5 * rlen
        active_lids: list[int] = []
        for lid in range(-12, 13):
            if lid == 0:
                continue
            w = carla_map.get_waypoint_xodr(rid, lid, mid_s)
            if w is None or w.lane_width <= 0.05:
                continue
            lt = str(w.lane_type).split(".")[-1].lower()
            if lt in NON_SIDEWALK_LANE_TYPES:
                active_lids.append(lid)
        if not active_lids:
            return

        z_sum, z_cnt = 0.0, 0
        for lid in active_lids:
            pts: list[tuple[float, float, float, float, float]] = []  # (x, y, px, py, hw)
            for sv in s_vals:
                w = carla_map.get_waypoint_xodr(rid, lid, min(max(sv, 0.01), max(0.01, rlen - 0.01)))
                if w is None or w.lane_width <= 0.05:
                    continue
                loc = w.transform.location
                yaw = math.radians(w.transform.rotation.yaw)
                px, py = -math.sin(yaw), math.cos(yaw)
                pts.append((loc.x, loc.y, px, py, 0.5 * w.lane_width))
                road_xyz_samples[rid].append((loc.x, loc.y, loc.z))
                z_sum += loc.z
                z_cnt += 1
            if len(pts) < 2:
                continue
            road_endpoints[rid].append((pts[0][0], pts[0][1]))
            road_endpoints[rid].append((pts[-1][0], pts[-1][1]))
            for i in range(len(pts) - 1):
                x0, y0, px0, py0, hw0 = pts[i]
                x1, y1, px1, py1, hw1 = pts[i + 1]
                # Ensure consistent perpendicular orientation along segment
                if px0 * px1 + py0 * py1 < 0.0:
                    px1, py1 = -px1, -py1
                road_quads[rid].append([
                    (x0 - hw0 * px0, y0 - hw0 * py0),
                    (x0 + hw0 * px0, y0 + hw0 * py0),
                    (x1 + hw1 * px1, y1 + hw1 * py1),
                    (x1 - hw1 * px1, y1 - hw1 * py1),
                ])
        if z_cnt > 0:
            road_z_avg[rid] = z_sum / z_cnt

    for crid in conn_road_set:
        _sample_lane_quads(crid)

    def _arm_cap_quad(arm_rid: int, corr_ends: list[tuple[float, float]]) -> list[tuple[float, float]] | None:
        rlen = road_len.get(arm_rid, 0.0)
        if rlen < 0.2 or not corr_ends:
            return None
        # Find arm's ref-line-ish endpoints using its closest lane to centerline
        w_start = None
        w_end = None
        for lid in (-1, 1, -2, 2, -3, 3):
            ws = carla_map.get_waypoint_xodr(arm_rid, lid, min(0.05, rlen * 0.5))
            we = carla_map.get_waypoint_xodr(arm_rid, lid, max(0.05, rlen - 0.05))
            if ws is not None and we is not None:
                w_start, w_end = ws, we
                break
        if w_start is None or w_end is None:
            return None

        def _min_dist(loc: Any) -> float:
            return min(math.hypot(loc.x - ex, loc.y - ey) for ex, ey in corr_ends)

        ds = _min_dist(w_start.transform.location)
        de = _min_dist(w_end.transform.location)
        if min(ds, de) > arm_snap_m + 3.0:
            return None
        at_end = de < ds
        s_c = max(0.05, rlen - 0.05) if at_end else min(0.05, rlen * 0.5)
        s_in = max(0.05, rlen - 1.05) if at_end else min(rlen - 0.05, 1.05)

        # Outward vector pointing from arm interior INTO the junction
        w_c = carla_map.get_waypoint_xodr(arm_rid, w_start.lane_id, s_c)
        w_i = carla_map.get_waypoint_xodr(arm_rid, w_start.lane_id, s_in)
        if w_c is None or w_i is None:
            return None
        ox, oy = _normalize(
            w_c.transform.location.x - w_i.transform.location.x,
            w_c.transform.location.y - w_i.transform.location.y,
        )
        if math.hypot(ox, oy) < 0.5:
            return None
        nx, ny = -oy, ox

        ref_x, ref_y = w_c.transform.location.x, w_c.transform.location.y
        t_min, t_max = 1e9, -1e9
        c_min = c_max = None
        for lid in range(-12, 13):
            if lid == 0:
                continue
            wl = carla_map.get_waypoint_xodr(arm_rid, lid, s_c)
            if wl is None or wl.lane_width <= 0.05:
                continue
            lt = str(wl.lane_type).split(".")[-1].lower()
            if lt not in NON_SIDEWALK_LANE_TYPES:
                continue
            lx, ly = wl.transform.location.x, wl.transform.location.y
            yaw = math.radians(wl.transform.rotation.yaw)
            px, py = -math.sin(yaw), math.cos(yaw)
            hw = 0.5 * wl.lane_width
            for cx, cy in ((lx - hw * px, ly - hw * py), (lx + hw * px, ly + hw * py)):
                t = (cx - ref_x) * nx + (cy - ref_y) * ny
                if t < t_min:
                    t_min = t
                    c_min = (cx, cy)
                if t > t_max:
                    t_max = t
                    c_max = (cx, cy)
        if c_min is None or c_max is None or (t_max - t_min) < 0.5:
            return None
        # Extrude backward along the arm road (away from the junction, over the arm's own
        # already-paved asphalt) so the cap seals the junction mouth against the outside
        # flood-fill without masking out unpaved cells inside the junction itself.
        return [
            (c_min[0] - cap_length_m * ox, c_min[1] - cap_length_m * oy),
            (c_max[0] - cap_length_m * ox, c_max[1] - cap_length_m * oy),
            (c_max[0] + 0.15 * ox, c_max[1] + 0.15 * oy),
            (c_min[0] + 0.15 * ox, c_min[1] + 0.15 * oy),
        ]

    junctions_filled = 0
    total_filled_cells = 0

    for jid, crids in sorted(junc_conns.items()):
        corr_quads: list[list[tuple[float, float]]] = []
        corr_ends: list[tuple[float, float]] = []
        z_vals: list[float] = []
        junc_xyz: list[tuple[float, float, float]] = []
        for crid in crids:
            corr_quads.extend(road_quads.get(crid, ()))
            corr_ends.extend(road_endpoints.get(crid, ()))
            junc_xyz.extend(road_xyz_samples.get(crid, ()))
            if crid in road_z_avg:
                z_vals.append(road_z_avg[crid])
        if not corr_quads:
            continue

        cap_quads: list[list[tuple[float, float]]] = []
        for arid in junc_arms.get(jid, ()):
            cq = _arm_cap_quad(arid, corr_ends)
            if cq is not None:
                cap_quads.append(cq)

        all_pts = [p for q in corr_quads for p in q] + [p for q in cap_quads for p in q]
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        extent = max(max_x - min_x, max_y - min_y)
        close_radius = max(8.0, min(20.0, 0.12 * extent))
        margin = int(math.ceil(close_radius / res_m)) + 4
        x0 = min_x - margin * res_m
        y0 = min_y - margin * res_m
        W = int(math.ceil((max_x - min_x) / res_m)) + 2 * margin
        H = int(math.ceil((max_y - min_y) / res_m)) + 2 * margin
        if W < 4 or H < 4 or W * H > 4_000_000:
            continue

        mask_corr = np.zeros((H, W), dtype=np.uint8)
        for q in corr_quads:
            poly = np.array(
                [[int(round((px - x0) / res_m)), int(round((py - y0) / res_m))] for px, py in q],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(mask_corr, poly, 1)

        mask_cap = np.zeros((H, W), dtype=np.uint8)
        for q in cap_quads:
            poly = np.array(
                [[int(round((px - x0) / res_m)), int(round((py - y0) / res_m))] for px, py in q],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(mask_cap, poly, 1)

        blocked = (mask_corr | mask_cap).astype(np.uint8)

        # Morphological closing on corridor coverage (matching Map.cpp:2226-2271)
        r_px = max(1, int(round(close_radius / res_m)))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))
        closed = cv2.morphologyEx(mask_corr, cv2.MORPH_CLOSE, k_close)
        closing_fill = (closed & (1 - blocked)).astype(np.uint8)

        # Flood-fill open cells from grid border to find enclosed interior holes
        barrier = (blocked | closing_fill).astype(np.uint8)
        open_cells = (1 - barrier).astype(np.uint8)
        ff = open_cells.copy()
        ff_mask = np.zeros((H + 2, W + 2), dtype=np.uint8)
        cv2.floodFill(ff, ff_mask, (0, 0), 2)
        hole_fill = (ff == 1).astype(np.uint8)

        fill_mask = (closing_fill | hole_fill).astype(np.uint8)
        if not np.any(fill_mask):
            continue

        # Tuck 1 cell (0.50 m) underneath adjacent corridor/cap asphalt to seal curved edges
        # without bleeding outside the junction envelope into sidewalks/terrain.
        k3 = np.ones((3, 3), dtype=np.uint8)
        fill_mask = (fill_mask | (cv2.dilate(fill_mask, k3) & blocked)).astype(np.uint8)

        # Emit indexed grid mesh with skyward UE CW winding, tilted-plane 3D elevation, and world-aligned UVs
        base_z = (sum(z_vals) / len(z_vals) if z_vals else 0.0) + z_offset_m
        plane_c0, plane_c1, plane_c2, plane_mx, plane_my = base_z, 0.0, 0.0, 0.0, 0.0
        if len(junc_xyz) >= 3:
            pts_arr = np.array(junc_xyz, dtype=np.float64)
            z_span_j = float(pts_arr[:, 2].max() - pts_arr[:, 2].min())
            if z_span_j > 0.01:
                plane_mx = float(pts_arr[:, 0].mean())
                plane_my = float(pts_arr[:, 1].mean())
                A = np.column_stack([
                    np.ones(len(pts_arr)),
                    pts_arr[:, 0] - plane_mx,
                    pts_arr[:, 1] - plane_my,
                ])
                try:
                    coeffs, _, _, _ = np.linalg.lstsq(A, pts_arr[:, 2], rcond=None)
                    if abs(coeffs[1]) <= 0.15 and abs(coeffs[2]) <= 0.15:
                        plane_c0 = float(coeffs[0]) + z_offset_m
                        plane_c1 = float(coeffs[1])
                        plane_c2 = float(coeffs[2])
                except Exception:
                    pass
        ys_idx, xs_idx = np.nonzero(fill_mask)
        if len(xs_idx) == 0:
            continue

        v_map: dict[tuple[int, int], int] = {}

        def _get_v(gx: int, gy: int) -> int:
            key = (gx, gy)
            vi = v_map.get(key)
            if vi is not None:
                return vi
            vx = x0 + gx * res_m
            vy = y0 + gy * res_m
            vz = plane_c0 + plane_c1 * (vx - plane_mx) + plane_c2 * (vy - plane_my)
            vi = len(all_verts)
            all_verts.append((vx, vy, vz))
            all_norms.append((0.0, 0.0, 1.0))
            all_uvs.append((vx * 0.25, vy * 0.25))
            v_map[key] = vi
            return vi

        for cy_i, cx_i in zip(ys_idx.tolist(), xs_idx.tolist()):
            i00 = _get_v(cx_i, cy_i)
            i10 = _get_v(cx_i + 1, cy_i)
            i11 = _get_v(cx_i + 1, cy_i + 1)
            i01 = _get_v(cx_i, cy_i + 1)
            # UE skyward front-face winding in .cmesh: (V1-V0)x(V2-V0).z < 0
            all_tris.append((i00, i11, i10))
            all_tris.append((i00, i01, i11))

        junctions_filled += 1
        total_filled_cells += len(xs_idx)

    if output_cmesh_path is not None and write_cmesh_file is not None and all_verts:
        output_cmesh_path.parent.mkdir(parents=True, exist_ok=True)
        write_cmesh_file(
            output_cmesh_path,
            vertices=all_verts,
            triangles=all_tris,
            normals=all_norms,
            uvs=all_uvs,
        )

    return {
        "vertices": all_verts,
        "triangles": all_tris,
        "normals": all_norms,
        "uvs": all_uvs,
        "junctions_filled": junctions_filled,
        "filled_cells": total_filled_cells,
    }
