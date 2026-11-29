"""
osm_railways.py — Global 3D Railway & Elevated Viaduct Generator for CARLA MapBuilder.

Generates realistic, AD-safe 3D railway infrastructure directly from OSM `railway=*` ways
for any city/map:
  1. `OSM_Railways_Viaduct`  — Dressed stone/masonry elevated viaduct decks (`layer >= 1` or
                               `bridge=yes|viaduct`), overhanging fascia girders, stone side
                               parapets (suppressed on interior parallel-track seams), and
                               haunched masonry piers grounded to riverbed/ground while
                               strictly avoiding every OpenDRIVE driving lane, bike lane,
                               shoulder, and sidewalk. Guarantees >= 5.25 m vertical clearance
                               underneath every viaduct soffit over crossing roads.
  2. `OSM_Railways_Ballast`  — Trapezoidal crushed-stone ballast bed on viaducts and
                               ground-level (`layer=0`) rail tracks (flushed at level crossings).
  3. `OSM_Railways_Sleepers` — Weathered timber/concrete cross-ties at realistic spacing.
  4. `OSM_Railways_Rails`    — Twin 1.435 m standard-gauge metallic steel rails + sleek
                               overhead catenary masts along elevated viaduct corridors
                               (omitted inside building/station footprints).

Underground railway tunnels (`tunnel=yes` or `layer <= -1`) are cleanly skipped.
"""

from __future__ import annotations

import math
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    import carla  # type: ignore
except ImportError:
    carla = None  # type: ignore


RAILWAY_TYPES = frozenset({"rail", "light_rail", "narrow_gauge", "preserved", "monorail"})
BRIDGE_VALUES = frozenset({"yes", "viaduct", "arch", "trestle", "cantilever", "movable"})


@dataclass
class RailwayConfig:
    sample_step_m: float = 4.0
    deck_width_m: float = 4.6
    deck_thickness_m: float = 1.05
    parapet_width_m: float = 0.30
    parapet_height_m: float = 0.82
    min_road_clearance_m: float = 5.35       # Soffit clearance above crossing roads/ground
    viaduct_ground_clearance_m: float = 5.35 # Nominal soffit height above ground
    pier_spacing_m: float = 18.0
    pier_thickness_m: float = 1.75
    pier_width_m: float = 3.6
    ballast_top_w_m: float = 2.8
    ballast_bot_w_m: float = 3.6
    ballast_height_m: float = 0.22
    sleeper_spacing_m: float = 1.05
    sleeper_width_m: float = 2.40
    sleeper_length_m: float = 0.24
    sleeper_height_m: float = 0.11
    track_gauge_m: float = 1.435             # Standard international rail gauge
    rail_width_m: float = 0.08
    rail_height_m: float = 0.14
    catenary_spacing_m: float = 38.0
    catenary_height_m: float = 5.6


# =============================================================================
# Geometry Primitives (Unreal Engine LH outward-facing winding convention)
# =============================================================================

def _append_oriented_tri(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    norms: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
    desired_n: tuple[float, float, float],
    uv_a: tuple[float, float],
    uv_b: tuple[float, float],
    uv_c: tuple[float, float],
) -> None:
    """
    Appends a flat-shaded triangle oriented outward toward `desired_n` in UE LH coordinates
    (front-facing when RH cross product `(b - a) x (c - a)` has NEGATIVE dot with `desired_n`).
    """
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    cx = uy * vz - uz * vy
    cy = uz * vx - ux * vz
    cz = ux * vy - uy * vx
    nlen = math.sqrt(cx * cx + cy * cy + cz * cz)
    if nlen < 1e-8:
        return
    dot = cx * desired_n[0] + cy * desired_n[1] + cz * desired_n[2]
    if dot > 0.0:
        b, c = c, b
        uv_b, uv_c = uv_c, uv_b
        cx, cy, cz = -cx, -cy, -cz
    nx, ny, nz = -cx / nlen, -cy / nlen, -cz / nlen
    base = len(verts)
    verts.extend([a, b, c])
    norms.extend([(nx, ny, nz)] * 3)
    uvs.extend([uv_a, uv_b, uv_c])
    tris.append((base, base + 1, base + 2))


def _append_oriented_quad(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    norms: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
    desired_n: tuple[float, float, float],
    uv_scale: float = 3.0,
) -> None:
    w_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) + abs(p1[2] - p0[2]) * 0.25
    h_len = math.hypot(p3[0] - p0[0], p3[1] - p0[1]) + abs(p3[2] - p0[2])
    u1 = max(0.05, w_len / uv_scale)
    v1 = max(0.05, h_len / uv_scale)
    _append_oriented_tri(verts, tris, norms, uvs, p0, p1, p2, desired_n, (0.0, 0.0), (u1, 0.0), (u1, v1))
    _append_oriented_tri(verts, tris, norms, uvs, p0, p2, p3, desired_n, (0.0, 0.0), (u1, v1), (0.0, v1))


def _append_box_prism(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    norms: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    cx: float,
    cy: float,
    z_bot: float,
    z_top: float,
    fwd_x: float,
    fwd_y: float,
    half_len: float,
    half_wid: float,
    uv_scale: float = 3.0,
    emit_bottom: bool = False,
) -> None:
    """Emits an oriented rectangular prism centered at `(cx, cy)` spanning `[z_bot, z_top]`."""
    if z_top <= z_bot + 0.005:
        return
    rx, ry = -fwd_y, fwd_x
    c00 = (cx - half_len * fwd_x - half_wid * rx, cy - half_len * fwd_y - half_wid * ry)
    c10 = (cx + half_len * fwd_x - half_wid * rx, cy + half_len * fwd_y - half_wid * ry)
    c11 = (cx + half_len * fwd_x + half_wid * rx, cy + half_len * fwd_y + half_wid * ry)
    c01 = (cx - half_len * fwd_x + half_wid * rx, cy - half_len * fwd_y + half_wid * ry)

    b0, b1, b2, b3 = (c00[0], c00[1], z_bot), (c10[0], c10[1], z_bot), (c11[0], c11[1], z_bot), (c01[0], c01[1], z_bot)
    t0, t1, t2, t3 = (c00[0], c00[1], z_top), (c10[0], c10[1], z_top), (c11[0], c11[1], z_top), (c01[0], c01[1], z_top)

    _append_oriented_quad(verts, tris, norms, uvs, b0, b1, t1, t0, (-rx, -ry, 0.0), uv_scale)
    _append_oriented_quad(verts, tris, norms, uvs, b1, b2, t2, t1, (fwd_x, fwd_y, 0.0), uv_scale)
    _append_oriented_quad(verts, tris, norms, uvs, b2, b3, t3, t2, (rx, ry, 0.0), uv_scale)
    _append_oriented_quad(verts, tris, norms, uvs, b3, b0, t0, t3, (-fwd_x, -fwd_y, 0.0), uv_scale)
    _append_oriented_quad(verts, tris, norms, uvs, t0, t1, t2, t3, (0.0, 0.0, 1.0), uv_scale)
    if emit_bottom:
        _append_oriented_quad(verts, tris, norms, uvs, b0, b3, b2, b1, (0.0, 0.0, -1.0), uv_scale)


def _append_beam_segment(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    norms: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    out_nx: float,
    out_ny: float,
    half_w: float,
    half_h: float,
    uv_scale: float = 2.5,
    emit_bottom: bool = True,
) -> None:
    """Emits a rectangular cross-section beam from 3D point `p0` to `p1`."""
    lx, ly = out_nx * half_w, out_ny * half_w
    a0 = (p0[0] - lx, p0[1] - ly, p0[2] - half_h)
    a1 = (p0[0] + lx, p0[1] + ly, p0[2] - half_h)
    a2 = (p0[0] + lx, p0[1] + ly, p0[2] + half_h)
    a3 = (p0[0] - lx, p0[1] - ly, p0[2] + half_h)

    b0 = (p1[0] - lx, p1[1] - ly, p1[2] - half_h)
    b1 = (p1[0] + lx, p1[1] + ly, p1[2] - half_h)
    b2 = (p1[0] + lx, p1[1] + ly, p1[2] + half_h)
    b3 = (p1[0] - lx, p1[1] - ly, p1[2] + half_h)

    _append_oriented_quad(verts, tris, norms, uvs, a3, b3, b2, a2, (0.0, 0.0, 1.0), uv_scale)
    if emit_bottom:
        _append_oriented_quad(verts, tris, norms, uvs, a0, a1, b1, b0, (0.0, 0.0, -1.0), uv_scale)
    _append_oriented_quad(verts, tris, norms, uvs, a1, b1, b2, a2, (out_nx, out_ny, 0.0), uv_scale)
    _append_oriented_quad(verts, tris, norms, uvs, a0, a3, b3, b0, (-out_nx, -out_ny, 0.0), uv_scale)


def _point_in_poly_2d(px: float, py: float, poly: Sequence[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    if n < 3:
        return False
    p1x, p1y = poly[0]
    for i in range(n + 1):
        p2x, p2y = poly[i % n]
        if min(p1y, p2y) < py <= max(p1y, p2y) and px <= max(p1x, p2x):
            if p1y != p2y:
                xi = (py - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
            if p1x == p2x or px <= xi:
                inside = not inside
        p1x, p1y = p2x, p2y
    return inside


def _find_asset_texture(filename: str) -> Path | None:
    here = Path(__file__).resolve().parent
    candidates = [
        here / "assets" / "facades" / filename,
        here.parent.parent / "Util" / "MapBuilder" / "assets" / "facades" / filename,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _find_granite_texture() -> Path | None:
    return _find_asset_texture("bridge_granite_masonry.png")


def _pt_to_seg_dist2(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    abx, aby = bx - ax, by - ay
    ab2 = abx * abx + aby * aby
    t = 0.0 if ab2 < 1e-9 else max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / ab2))
    qx, qy = ax + t * abx, ay + t * aby
    return (px - qx) ** 2 + (py - qy) ** 2


def extract_elevated_railway_corridors(
    osm_xml_or_path: str | Path,
    project_xy_fn: Callable[[float, float], tuple[float, float]],
) -> list[list[tuple[float, float]]]:
    """
    Extracts 2D polylines of all elevated railway viaducts (`layer >= 1` or `bridge=yes|viaduct`,
    excluding tunnels). Used by lighting/vegetation placement to prevent tall streetlamp poles
    or trees from poking up through elevated railway decks.
    """
    if isinstance(osm_xml_or_path, Path) or (
        isinstance(osm_xml_or_path, str) and not osm_xml_or_path.strip().startswith("<")
    ):
        root = ET.parse(str(osm_xml_or_path)).getroot()
    else:
        root = ET.fromstring(osm_xml_or_path)

    nodes_xy: dict[str, tuple[float, float]] = {}
    for n in root.findall("node"):
        nid = n.get("id")
        lat_s, lon_s = n.get("lat"), n.get("lon")
        if nid and lat_s and lon_s:
            nodes_xy[nid] = project_xy_fn(float(lat_s), float(lon_s))

    corridors: list[list[tuple[float, float]]] = []
    for w in root.findall("way"):
        tags = {t.get("k", ""): t.get("v", "") for t in w.findall("tag")}
        rw = tags.get("railway", "").strip().lower()
        if rw not in RAILWAY_TYPES:
            continue
        tun = tags.get("tunnel", "").strip().lower()
        try:
            layer_i = int(float(tags.get("layer", "0")))
        except ValueError:
            layer_i = 0
        if tun in ("yes", "building_passage", "avalanche_protector") or layer_i < 0:
            continue
        br = tags.get("bridge", "").strip().lower()
        if layer_i >= 1 or br in BRIDGE_VALUES:
            nds = [nd.get("ref", "") for nd in w.findall("nd") if nd.get("ref", "") in nodes_xy]
            if len(nds) >= 2:
                corridors.append([nodes_xy[r] for r in nds])
    return corridors


def point_under_elevated_railway(
    px: float,
    py: float,
    corridors: Sequence[Sequence[tuple[float, float]]],
    half_width_m: float = 3.2,
) -> bool:
    """Returns True if `(px, py)` lies underneath an elevated railway viaduct deck."""
    thr2 = half_width_m * half_width_m
    for line in corridors:
        for i in range(len(line) - 1):
            if _pt_to_seg_dist2(px, py, line[i][0], line[i][1], line[i + 1][0], line[i + 1][1]) <= thr2:
                return True
    return False


# =============================================================================
# Main Railway & Viaduct Layer Builder
# =============================================================================

def generate_railways_layers(
    osm_xml_or_path: str | Path,
    carla_map: Any,
    project_xy_fn: Callable[[float, float], tuple[float, float]],
    elevation_model: Any = None,
    textures_dir: Path | None = None,
    config: RailwayConfig | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Parses OSM `railway=*` ways and builds 3D railway & elevated viaduct layers:
      - `viaduct`  (`OSM_Railways_Viaduct`): stone/masonry decks, parapets, haunched piers
      - `ballast`  (`OSM_Railways_Ballast`): crushed stone ballast bed
      - `sleepers` (`OSM_Railways_Sleepers`): weathered cross-ties
      - `rails`    (`OSM_Railways_Rails`): twin standard-gauge steel rails + catenary masts

    Returns dict mapping key -> layer dict plus `"metrics"` summary.
    """
    if config is None:
        config = RailwayConfig()

    if isinstance(osm_xml_or_path, Path) or (
        isinstance(osm_xml_or_path, str) and not osm_xml_or_path.strip().startswith("<")
    ):
        root = ET.parse(str(osm_xml_or_path)).getroot()
    else:
        root = ET.fromstring(osm_xml_or_path)

    has_elev = elevation_model is not None and getattr(elevation_model, "has_elevation", False)
    water_z = float(elevation_model.water_z) if has_elev else -0.15
    riverbed_z = water_z - 2.2

    def _ground_z(px: float, py: float) -> float:
        return float(elevation_model.sample_ground_z(px, py)) if has_elev else 0.0

    def _in_water(px: float, py: float) -> bool:
        return bool(elevation_model.is_in_water(px, py)) if has_elev else False

    # 1. Parse OSM nodes (with optional `ele`), railway ways, and building footprints (for catenary clearance)
    nodes_xy: dict[str, tuple[float, float]] = {}
    nodes_ele: dict[str, float] = {}
    z_ref = float(elevation_model.z_ref) if has_elev else 0.0

    for n in root.findall("node"):
        nid = n.get("id")
        lat_s, lon_s = n.get("lat"), n.get("lon")
        if nid and lat_s and lon_s:
            nodes_xy[nid] = project_xy_fn(float(lat_s), float(lon_s))
            for t in n.findall("tag"):
                if t.get("k") == "ele":
                    try:
                        nodes_ele[nid] = float(t.get("v", "")) - z_ref
                    except ValueError:
                        pass

    # Extract railway ways & building bboxes (to suppress catenary masts inside train sheds)
    rail_ways: list[tuple[str, list[tuple[float, float]], list[float | None], bool]] = []
    bldg_polys: list[tuple[tuple[float, float, float, float], list[tuple[float, float]]]] = []

    for w in root.findall("way"):
        wid = w.get("id", "")
        tags = {t.get("k", ""): t.get("v", "") for t in w.findall("tag")}
        nds = [nd.get("ref", "") for nd in w.findall("nd") if nd.get("ref", "") in nodes_xy]
        if len(nds) < 2:
            continue
        pts = [nodes_xy[r] for r in nds]

        if ("building" in tags or "building:part" in tags) and len(pts) >= 4:
            poly = pts[:-1] if pts[0] == pts[-1] else pts
            if len(poly) >= 3:
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                bldg_polys.append(((min(xs), min(ys), max(xs), max(ys)), poly))

        rw = tags.get("railway", "").strip().lower()
        if rw not in RAILWAY_TYPES:
            continue

        # Skip underground tunnels cleanly
        tun = tags.get("tunnel", "").strip().lower()
        try:
            layer_i = int(float(tags.get("layer", "0")))
        except ValueError:
            layer_i = 0
        if tun in ("yes", "building_passage", "avalanche_protector") or layer_i < 0:
            continue

        br = tags.get("bridge", "").strip().lower()
        is_elevated = (layer_i >= 1) or (br in BRIDGE_VALUES)
        eles = [nodes_ele.get(r) for r in nds]
        rail_ways.append((wid, pts, eles, is_elevated))

    if not rail_ways:
        return {"metrics": {"elevated_ways": 0, "ground_ways": 0, "total_length_m": 0.0, "piers": 0}}

    def _in_any_building(px: float, py: float) -> bool:
        for (bx0, by0, bx1, by1), poly in bldg_polys:
            if bx0 <= px <= bx1 and by0 <= py <= by1:
                if _point_in_poly_2d(px, py, poly):
                    return True
        return False

    # Precompute 2D spatial segments for ALL elevated rail ways so we can suppress interior
    # parapets if two elevated tracks run immediately adjacent (< 5.2 m)
    all_elev_segs: list[tuple[int, float, float, float, float]] = []
    for idx_w, (_wid, pts, _eles, is_elev) in enumerate(rail_ways):
        if not is_elev:
            continue
        for i in range(len(pts) - 1):
            all_elev_segs.append((idx_w, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]))

    def _has_parallel_viaduct_on_side(self_idx: int, px: float, py: float, nx: float, ny: float) -> bool:
        qx = px + 2.8 * nx
        qy = py + 2.8 * ny
        thr2 = 2.85 * 2.85
        for oid, ax, ay, bx, by in all_elev_segs:
            if oid == self_idx:
                continue
            if _pt_to_seg_dist2(qx, qy, ax, ay, bx, by) <= thr2:
                return True
        return False

    # Helper: check road height & road occupancy via CARLA OpenDRIVE map
    road_all_mask = (
        (
            carla.LaneType.Driving
            | carla.LaneType.Biking
            | carla.LaneType.Shoulder
            | carla.LaneType.Parking
            | carla.LaneType.Median
            | carla.LaneType.Sidewalk
            | carla.LaneType.Border
            | carla.LaneType.Bidirectional
        )
        if carla is not None
        else None
    )
    road_drv_mask = (
        (carla.LaneType.Driving | carla.LaneType.Biking | carla.LaneType.Shoulder)
        if carla is not None
        else None
    )

    def _road_z_at(px: float, py: float) -> float | None:
        if carla_map is None or carla is None:
            return None
        loc = carla.Location(x=px, y=py, z=0.0)
        wp = carla_map.get_waypoint(loc, project_to_road=False, lane_type=road_all_mask)
        if wp is not None:
            return float(wp.transform.location.z)
        wp_d = carla_map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp_d is not None:
            d = math.hypot(px - wp_d.transform.location.x, py - wp_d.transform.location.y)
            if d < 0.5 * float(wp_d.lane_width) + 2.2:
                return float(wp_d.transform.location.z)
        return None

    def _pier_footprint_hits_road(cx: float, cy: float, fx: float, fy: float, half_l: float, half_w: float) -> bool:
        if carla_map is None or carla is None:
            return False
        rx, ry = -fy, fx
        # Probe center, 4 corners (+0.9m clearance buffer!), and 4 edge midpoints
        hl = half_l + 0.9
        hw = half_w + 0.9
        probes = (
            (cx, cy),
            (cx + hl * fx + hw * rx, cy + hl * fy + hw * ry),
            (cx + hl * fx - hw * rx, cy + hl * fy - hw * ry),
            (cx - hl * fx + hw * rx, cy - hl * fy + hw * ry),
            (cx - hl * fx - hw * rx, cy - hl * fy - hw * ry),
            (cx + hl * fx, cy + hl * fy),
            (cx - hl * fx, cy - hl * fy),
            (cx + hw * rx, cy + hw * ry),
            (cx - hw * rx, cy - hw * ry),
        )
        for px, py in probes:
            loc = carla.Location(x=px, y=py, z=0.0)
            if carla_map.get_waypoint(loc, project_to_road=False, lane_type=road_all_mask) is not None:
                return True
            wp_d = carla_map.get_waypoint(loc, project_to_road=True, lane_type=road_drv_mask)
            if wp_d is not None:
                d = math.hypot(px - wp_d.transform.location.x, py - wp_d.transform.location.y)
                if d < 0.5 * float(wp_d.lane_width) + 1.1:
                    return True
        return False

    # Mesh accumulators
    vi_v: list[tuple[float, float, float]] = []
    vi_t: list[tuple[int, int, int]] = []
    vi_n: list[tuple[float, float, float]] = []
    vi_uv: list[tuple[float, float]] = []

    ba_v: list[tuple[float, float, float]] = []
    ba_t: list[tuple[int, int, int]] = []
    ba_n: list[tuple[float, float, float]] = []
    ba_uv: list[tuple[float, float]] = []

    sl_v: list[tuple[float, float, float]] = []
    sl_t: list[tuple[int, int, int]] = []
    sl_n: list[tuple[float, float, float]] = []
    sl_uv: list[tuple[float, float]] = []

    rl_v: list[tuple[float, float, float]] = []
    rl_t: list[tuple[int, int, int]] = []
    rl_n: list[tuple[float, float, float]] = []
    rl_uv: list[tuple[float, float]] = []

    elevated_ways_cnt = 0
    ground_ways_cnt = 0
    total_len_m = 0.0
    piers_cnt = 0
    catenary_cnt = 0

    half_deck = 0.5 * config.deck_width_m
    half_bal_top = 0.5 * config.ballast_top_w_m
    half_bal_bot = 0.5 * config.ballast_bot_w_m
    half_gauge = 0.5 * config.track_gauge_m
    half_rw = 0.5 * config.rail_width_m
    half_rh = 0.5 * config.rail_height_m
    half_sl_w = 0.5 * config.sleeper_width_m
    half_sl_l = 0.5 * config.sleeper_length_m

    for way_idx, (wid, raw_pts, raw_eles, is_elevated) in enumerate(rail_ways):
        # Cumulative arc length along raw way
        cum = [0.0]
        for i in range(1, len(raw_pts)):
            cum.append(cum[-1] + math.hypot(raw_pts[i][0] - raw_pts[i - 1][0], raw_pts[i][1] - raw_pts[i - 1][1]))
        total_l = cum[-1]
        if total_l < 2.0:
            continue
        total_len_m += total_l
        if is_elevated:
            elevated_ways_cnt += 1
        else:
            ground_ways_cnt += 1

        # Resample evenly at `sample_step_m`
        n_seg = max(2, int(math.ceil(total_l / config.sample_step_m)))
        pts_2d: list[tuple[float, float]] = []
        s_vals: list[float] = []
        seg_i = 0
        for k in range(n_seg + 1):
            ts = total_l * (k / n_seg)
            while seg_i < len(raw_pts) - 2 and cum[seg_i + 1] < ts:
                seg_i += 1
            ds = max(cum[seg_i + 1] - cum[seg_i], 1e-6)
            t = max(0.0, min(1.0, (ts - cum[seg_i]) / ds))
            pts_2d.append((
                raw_pts[seg_i][0] + t * (raw_pts[seg_i + 1][0] - raw_pts[seg_i][0]),
                raw_pts[seg_i][1] + t * (raw_pts[seg_i + 1][1] - raw_pts[seg_i][1]),
            ))
            s_vals.append(ts)

        # Compute tangents & lateral right/left normals at each station
        fwds: list[tuple[float, float]] = []
        for k in range(n_seg + 1):
            p_prev = pts_2d[max(0, k - 1)]
            p_next = pts_2d[min(n_seg, k + 1)]
            dx, dy = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
            dl = math.hypot(dx, dy)
            fwds.append((dx / dl, dy / dl) if dl > 1e-5 else (1.0, 0.0))

        # Compute smooth 3D rail elevation profile z_deck[k]
        # Deterministic micro-offset (<=1.6cm) prevents Z-fighting at track merges/switches
        z_jit = 0.004 * (way_idx % 5)
        z_floor: list[float] = []
        z_req: list[float] = []
        on_road_flags: list[bool] = []

        for k, (px, py) in enumerate(pts_2d):
            gz = _ground_z(px, py)
            rz = _road_z_at(px, py)
            on_road_flags.append(rz is not None)
            if is_elevated:
                base_f = max(gz, water_z + 1.5)
                if rz is not None:
                    base_f = max(base_f, rz)
                z_floor.append(base_f)
                # Deck top = soffit clearance + deck thickness
                z_req.append(base_f + config.min_road_clearance_m + config.deck_thickness_m)
            else:
                z_floor.append(rz if rz is not None else gz)
                z_req.append((rz if rz is not None else gz) + 0.02)

        if is_elevated:
            # Real railway viaducts maintain nearly dead-level grades (<= 1.2%) across rivers
            # and valleys: take a rolling upper envelope (~48m half-window) over `z_req` so river
            # crossings never dip into a rollercoaster wave, then smooth widely (~72m half-window)
            # and strictly preserve overhead road clearance!
            env_w = 24
            z_env = [
                max(z_req[max(0, k - env_w) : min(n_seg, k + env_w) + 1])
                for k in range(n_seg + 1)
            ]
            sm_w = 30
            z_deck: list[float] = []
            for k in range(n_seg + 1):
                lo = max(0, k - sm_w)
                hi = min(n_seg, k + sm_w)
                avg_z = sum(z_env[lo : hi + 1]) / (hi - lo + 1)
                z_deck.append(max(avg_z, z_req[k]) + z_jit)
        else:
            z_deck = [z + z_jit for z in z_req]

        # ---------------------------------------------------------------------
        # A. Elevated Viaduct Deck, Fascia Girders, Parapets, Piers & Catenary
        # ---------------------------------------------------------------------
        if is_elevated:
            dk_t = config.deck_thickness_m
            pw = config.parapet_width_m
            ph = config.parapet_height_m
            overhang = 0.16

            for k in range(n_seg):
                p0, p1 = pts_2d[k], pts_2d[k + 1]
                fx0, fy0 = fwds[k]
                fx1, fy1 = fwds[k + 1]
                rx0, ry0 = -fy0, fx0
                rx1, ry1 = -fy1, fx1
                z0, z1 = z_deck[k], z_deck[k + 1]
                zs0, zs1 = z0 - dk_t, z1 - dk_t

                # Top deck slab corners (left = -r, right = +r)
                Lt0 = (p0[0] - half_deck * rx0, p0[1] - half_deck * ry0, z0)
                Lt1 = (p1[0] - half_deck * rx1, p1[1] - half_deck * ry1, z1)
                Rt0 = (p0[0] + half_deck * rx0, p0[1] + half_deck * ry0, z0)
                Rt1 = (p1[0] + half_deck * rx1, p1[1] + half_deck * ry1, z1)

                # Slightly inset soffit underside gives realistic overhanging viaduct cornice
                w_sof = half_deck - overhang
                Lb0 = (p0[0] - w_sof * rx0, p0[1] - w_sof * ry0, zs0)
                Lb1 = (p1[0] - w_sof * rx1, p1[1] - w_sof * ry1, zs1)
                Rb0 = (p0[0] + w_sof * rx0, p0[1] + w_sof * ry0, zs0)
                Rb1 = (p1[0] + w_sof * rx1, p1[1] + w_sof * ry1, zs1)

                # Deck top, soffit bottom, left & right cantilevered fascia walls
                _append_oriented_quad(vi_v, vi_t, vi_n, vi_uv, Lt0, Lt1, Rt1, Rt0, (0.0, 0.0, 1.0), uv_scale=3.5)
                _append_oriented_quad(vi_v, vi_t, vi_n, vi_uv, Lb0, Rb0, Rb1, Lb1, (0.0, 0.0, -1.0), uv_scale=4.0)
                _append_oriented_quad(vi_v, vi_t, vi_n, vi_uv, Lb0, Lb1, Lt1, Lt0, (-rx0, -ry0, 0.0), uv_scale=3.0)
                _append_oriented_quad(vi_v, vi_t, vi_n, vi_uv, Rb0, Rb1, Rt1, Rt0, (rx0, ry0, 0.0), uv_scale=3.0)

                # End caps on first & last segment
                if k == 0:
                    _append_oriented_quad(vi_v, vi_t, vi_n, vi_uv, Lb0, Rb0, Rt0, Lt0, (-fx0, -fy0, 0.0), uv_scale=3.0)
                if k == n_seg - 1:
                    _append_oriented_quad(vi_v, vi_t, vi_n, vi_uv, Rb1, Lb1, Lt1, Rt1, (fx1, fy1, 0.0), uv_scale=3.0)

                # Outer stone parapet walls (suppress on interior side if sibling viaduct runs alongside)
                mx = 0.5 * (p0[0] + p1[0])
                my = 0.5 * (p0[1] + p1[1])
                if not _has_parallel_viaduct_on_side(way_idx, mx, my, -rx0, -ry0):
                    pL0 = (Lt0[0] + 0.5 * pw * rx0, Lt0[1] + 0.5 * pw * ry0, z0 + 0.5 * ph)
                    pL1 = (Lt1[0] + 0.5 * pw * rx1, Lt1[1] + 0.5 * pw * ry1, z1 + 0.5 * ph)
                    _append_beam_segment(vi_v, vi_t, vi_n, vi_uv, pL0, pL1, -rx0, -ry0, 0.5 * pw, 0.5 * ph, uv_scale=2.5, emit_bottom=False)
                if not _has_parallel_viaduct_on_side(way_idx, mx, my, rx0, ry0):
                    pR0 = (Rt0[0] - 0.5 * pw * rx0, Rt0[1] - 0.5 * pw * ry0, z0 + 0.5 * ph)
                    pR1 = (Rt1[0] - 0.5 * pw * rx1, Rt1[1] - 0.5 * pw * ry1, z1 + 0.5 * ph)
                    _append_beam_segment(vi_v, vi_t, vi_n, vi_uv, pR0, pR1, rx0, ry0, 0.5 * pw, 0.5 * ph, uv_scale=2.5, emit_bottom=False)

            # Viaduct Masonry Piers + Haunched Arch Capitals (strictly outside ALL roads & sidewalks!)
            if total_l >= 10.0:
                n_bays = max(1, int(round(total_l / config.pier_spacing_m)))
                p_hl = 0.5 * config.pier_thickness_m
                p_hw = 0.5 * config.pier_width_m
                placed_pier_s: list[float] = []

                for b in range(n_bays + 1):
                    # Inset end piers slightly from way endpoints so connected ways don't double-pier
                    if b == 0:
                        target_s = min(3.5, 0.25 * total_l)
                    elif b == n_bays:
                        target_s = max(total_l - 3.5, 0.75 * total_l)
                    else:
                        target_s = total_l * (b / n_bays)

                    # Try exact target_s first, then small shifts along track if a road blocks it
                    chosen_k: int | None = None
                    for shift_m in (0.0, -2.5, 2.5, -5.0, 5.0):
                        cand_s = target_s + shift_m
                        if cand_s < 1.5 or cand_s > total_l - 1.5:
                            continue
                        if any(abs(cand_s - ps) < 9.0 for ps in placed_pier_s):
                            continue
                        ck = min(range(n_seg + 1), key=lambda i: abs(s_vals[i] - cand_s))
                        cx, cy = pts_2d[ck]
                        fx, fy = fwds[ck]
                        if _in_any_building(cx, cy):
                            continue
                        if not _pier_footprint_hits_road(cx, cy, fx, fy, p_hl, p_hw):
                            chosen_k = ck
                            break

                    if chosen_k is None:
                        continue

                    placed_pier_s.append(s_vals[chosen_k])
                    cx, cy = pts_2d[chosen_k]
                    fx, fy = fwds[chosen_k]
                    z_sof = z_deck[chosen_k] - dk_t
                    in_w = _in_water(cx, cy)
                    z_bot = riverbed_z if in_w else (_ground_z(cx, cy) - 2.0)

                    # Main vertical masonry pier shaft
                    _append_box_prism(
                        vi_v, vi_t, vi_n, vi_uv,
                        cx, cy, z_bot, z_sof + 0.15,
                        fx, fy, p_hl, p_hw, uv_scale=3.0,
                    )
                    # Stepped arch haunch / capital flaring into the viaduct soffit (Stadtbahn silhouette!)
                    _append_box_prism(
                        vi_v, vi_t, vi_n, vi_uv,
                        cx, cy, z_sof - 0.95, z_sof + 0.12,
                        fx, fy, p_hl + 0.65, p_hw + 0.18, uv_scale=2.5, emit_bottom=True,
                    )
                    # Wider stone plinth at ground / river waterline
                    if in_w:
                        _append_box_prism(
                            vi_v, vi_t, vi_n, vi_uv,
                            cx, cy, riverbed_z, water_z + 0.70,
                            fx, fy, p_hl + 0.40, p_hw + 0.40, uv_scale=3.0,
                        )
                    else:
                        gz_p = _ground_z(cx, cy)
                        _append_box_prism(
                            vi_v, vi_t, vi_n, vi_uv,
                            cx, cy, gz_p - 1.8, gz_p + 0.55,
                            fx, fy, p_hl + 0.25, p_hw + 0.25, uv_scale=3.0,
                        )
                    piers_cnt += 1

            # Overhead steel catenary masts + cantilever arms along viaduct (outside station buildings)
            if total_l >= 20.0:
                n_cat = max(1, int(total_l / config.catenary_spacing_m))
                for c_i in range(n_cat):
                    cs = (c_i + 0.5) * (total_l / n_cat)
                    ck = min(range(n_seg + 1), key=lambda i: abs(s_vals[i] - cs))
                    px, py = pts_2d[ck]
                    if _in_any_building(px, py):
                        continue
                    fx, fy = fwds[ck]
                    rx, ry = -fy, fx
                    # Put mast on outer right side (or left if right has a sibling viaduct)
                    side = 1.0 if not _has_parallel_viaduct_on_side(way_idx, px, py, rx, ry) else -1.0
                    mx = px + side * (half_deck - 0.35) * rx
                    my = py + side * (half_deck - 0.35) * ry
                    z_base = z_deck[ck]
                    z_top = z_base + config.catenary_height_m
                    # Vertical steel H-mast
                    _append_box_prism(
                        rl_v, rl_t, rl_n, rl_uv,
                        mx, my, z_base, z_top,
                        fx, fy, 0.11, 0.11, uv_scale=2.0,
                    )
                    # Horizontal overhead cantilever arm spanning over track centerline
                    arm_end = (px - side * 0.35 * rx, py - side * 0.35 * ry, z_top - 0.45)
                    arm_start = (mx, my, z_top - 0.45)
                    _append_beam_segment(
                        rl_v, rl_t, rl_n, rl_uv,
                        arm_start, arm_end, fx, fy, 0.055, 0.055, uv_scale=2.0,
                    )
                    # Diagonal tension stay from mast top to arm midpoint
                    stay_start = (mx, my, z_top - 0.08)
                    stay_end = (px + side * 0.65 * rx, py + side * 0.65 * ry, z_top - 0.45)
                    _append_beam_segment(
                        rl_v, rl_t, rl_n, rl_uv,
                        stay_start, stay_end, fx, fy, 0.032, 0.032, uv_scale=2.0,
                    )
                    catenary_cnt += 1

        # ---------------------------------------------------------------------
        # B. Crushed-Stone Ballast Bed (trapezoidal cross-section)
        # ---------------------------------------------------------------------
        bal_h = config.ballast_height_m
        for k in range(n_seg):
            # On ground-level tracks, skip raised ballast shoulders directly inside a road level-crossing
            if not is_elevated and (on_road_flags[k] or on_road_flags[k + 1]):
                continue
            p0, p1 = pts_2d[k], pts_2d[k + 1]
            rx0, ry0 = -fwds[k][1], fwds[k][0]
            rx1, ry1 = -fwds[k + 1][1], fwds[k + 1][0]
            z0, z1 = z_deck[k], z_deck[k + 1]

            bL0 = (p0[0] - half_bal_bot * rx0, p0[1] - half_bal_bot * ry0, z0 - 0.02)
            bL1 = (p1[0] - half_bal_bot * rx1, p1[1] - half_bal_bot * ry1, z1 - 0.02)
            bR0 = (p0[0] + half_bal_bot * rx0, p0[1] + half_bal_bot * ry0, z0 - 0.02)
            bR1 = (p1[0] + half_bal_bot * rx1, p1[1] + half_bal_bot * ry1, z1 - 0.02)

            tL0 = (p0[0] - half_bal_top * rx0, p0[1] - half_bal_top * ry0, z0 + bal_h)
            tL1 = (p1[0] - half_bal_top * rx1, p1[1] - half_bal_top * ry1, z1 + bal_h)
            tR0 = (p0[0] + half_bal_top * rx0, p0[1] + half_bal_top * ry0, z0 + bal_h)
            tR1 = (p1[0] + half_bal_top * rx1, p1[1] + half_bal_top * ry1, z1 + bal_h)

            _append_oriented_quad(ba_v, ba_t, ba_n, ba_uv, tL0, tL1, tR1, tR0, (0.0, 0.0, 1.0), uv_scale=2.5)
            _append_oriented_quad(ba_v, ba_t, ba_n, ba_uv, bL0, bL1, tL1, tL0, (-rx0, -ry0, 0.6), uv_scale=2.5)
            _append_oriented_quad(ba_v, ba_t, ba_n, ba_uv, bR0, bR1, tR1, tR0, (rx0, ry0, 0.6), uv_scale=2.5)

        # ---------------------------------------------------------------------
        # C. Weathered Timber / Concrete Cross-Ties (Sleepers)
        # ---------------------------------------------------------------------
        n_sleep = max(2, int(total_l / config.sleeper_spacing_m))
        seg_k = 0
        for si in range(n_sleep):
            ts = (si + 0.5) * (total_l / n_sleep)
            while seg_k < n_seg - 1 and s_vals[seg_k + 1] < ts:
                seg_k += 1
            ds = max(s_vals[seg_k + 1] - s_vals[seg_k], 1e-6)
            t = max(0.0, min(1.0, (ts - s_vals[seg_k]) / ds))
            if not is_elevated and (on_road_flags[seg_k] or on_road_flags[seg_k + 1]):
                continue
            sx = pts_2d[seg_k][0] + t * (pts_2d[seg_k + 1][0] - pts_2d[seg_k][0])
            sy = pts_2d[seg_k][1] + t * (pts_2d[seg_k + 1][1] - pts_2d[seg_k][1])
            sz = z_deck[seg_k] + t * (z_deck[seg_k + 1] - z_deck[seg_k]) + bal_h - 0.02
            fx, fy = fwds[seg_k]
            _append_box_prism(
                sl_v, sl_t, sl_n, sl_uv,
                sx, sy, sz, sz + config.sleeper_height_m,
                fx, fy, half_sl_l, half_sl_w, uv_scale=1.5, emit_bottom=False,
            )

        # ---------------------------------------------------------------------
        # D. Twin Standard-Gauge Metallic Steel Rails (1.435 m gauge)
        # ---------------------------------------------------------------------
        rail_z_off = bal_h + config.sleeper_height_m - 0.02 + half_rh
        for k in range(n_seg):
            p0, p1 = pts_2d[k], pts_2d[k + 1]
            rx0, ry0 = -fwds[k][1], fwds[k][0]
            rx1, ry1 = -fwds[k + 1][1], fwds[k + 1][0]
            # Ground-level grade crossings embed rails flush at road surface
            z_off_k = (0.015 if (not is_elevated and (on_road_flags[k] or on_road_flags[k + 1])) else rail_z_off)
            z0 = z_deck[k] + z_off_k
            z1 = z_deck[k + 1] + z_off_k
            for side in (-1.0, 1.0):
                rp0 = (p0[0] + side * half_gauge * rx0, p0[1] + side * half_gauge * ry0, z0)
                rp1 = (p1[0] + side * half_gauge * rx1, p1[1] + side * half_gauge * ry1, z1)
                _append_beam_segment(
                    rl_v, rl_t, rl_n, rl_uv,
                    rp0, rp1, rx0, ry0, half_rw, half_rh, uv_scale=2.0, emit_bottom=False,
                )

    # -------------------------------------------------------------------------
    # Package Layers & PBR Materials
    # -------------------------------------------------------------------------
    layers: dict[str, dict[str, Any]] = {}

    def _stage_texture(filename: str) -> str | None:
        src = _find_asset_texture(filename)
        if src is not None and textures_dir is not None:
            textures_dir.mkdir(parents=True, exist_ok=True)
            dst = textures_dir / filename
            shutil.copy2(src, dst)
            return str(dst.resolve())
        return None

    if vi_v:
        granite_dst = _stage_texture("bridge_granite_masonry.png")
        mat_preset = "custom_pbr"
        if granite_dst is not None:
            mat_params: dict[str, Any] = {
                "albedo_texture_path": granite_dst,
                "base_color": [228, 220, 208],
                "roughness": 0.87,
                "metallic": 0.03,
            }
        else:
            mat_params = {"base_color": [146, 140, 132], "roughness": 0.87, "metallic": 0.03}
        layers["viaduct"] = {
            "name": "OSM_Railways_Viaduct",
            "mesh_file": "Meshes/osm_railways_viaduct.cmesh",
            "vertices": vi_v,
            "triangles": vi_t,
            "normals": vi_n,
            "uvs": vi_uv,
            "material_preset": mat_preset,
            "material_params": mat_params,
            "semantic_label": "Bridge",
            "enable_collision": True,
        }

    if ba_v:
        ballast_dst = _stage_texture("rail_ballast_gravel.png")
        ba_params: dict[str, Any] = {"base_color": [255, 255, 255], "roughness": 0.95, "metallic": 0.02}
        if ballast_dst is not None:
            ba_params["albedo_texture_path"] = ballast_dst
        layers["ballast"] = {
            "name": "OSM_Railways_Ballast",
            "mesh_file": "Meshes/osm_railways_ballast.cmesh",
            "vertices": ba_v,
            "triangles": ba_t,
            "normals": ba_n,
            "uvs": ba_uv,
            "material_preset": "custom_pbr" if ballast_dst else "gravel",
            "material_params": ba_params,
            "semantic_label": "RailTrack",
            "enable_collision": True,
        }

    if sl_v:
        wood_dst = _stage_texture("rail_wood_sleeper.png")
        sl_params: dict[str, Any] = {"base_color": [255, 255, 255], "roughness": 0.90, "metallic": 0.03}
        if wood_dst is not None:
            sl_params["albedo_texture_path"] = wood_dst
        layers["sleepers"] = {
            "name": "OSM_Railways_Sleepers",
            "mesh_file": "Meshes/osm_railways_sleepers.cmesh",
            "vertices": sl_v,
            "triangles": sl_t,
            "normals": sl_n,
            "uvs": sl_uv,
            "material_preset": "custom_pbr" if wood_dst else "fence_wood",
            "material_params": sl_params,
            "semantic_label": "RailTrack",
            "enable_collision": False,
        }

    if rl_v:
        steel_dst = _stage_texture("rail_steel_metal.png")
        rl_params: dict[str, Any] = {"base_color": [175, 182, 192], "roughness": 0.28, "metallic": 0.92}
        if steel_dst is not None:
            rl_params["albedo_texture_path"] = steel_dst
        layers["rails"] = {
            "name": "OSM_Railways_Rails",
            "mesh_file": "Meshes/osm_railways_rails.cmesh",
            "vertices": rl_v,
            "triangles": rl_t,
            "normals": rl_n,
            "uvs": rl_uv,
            "material_preset": "fence_metal",
            "material_params": rl_params,
            "semantic_label": "RailTrack",
            "enable_collision": False,
        }

    layers["metrics"] = {
        "elevated_ways": elevated_ways_cnt,
        "ground_ways": ground_ways_cnt,
        "total_length_m": round(total_len_m, 1),
        "piers": piers_cnt,
        "catenary_masts": catenary_cnt,
        "viaduct_tris": len(vi_t),
        "ballast_tris": len(ba_t),
        "sleepers_tris": len(sl_t),
        "rails_tris": len(rl_t),
    }
    return layers
