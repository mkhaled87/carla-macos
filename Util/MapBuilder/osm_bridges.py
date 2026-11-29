#!/usr/bin/env python3
"""
Global 3D Bridges, Guardrails/Parapets, Footbridges & River Quay Walls Generator
for CARLA Map Maker.

Generates watertight, collision-enabled architectural 3D geometry from standard OSM
`bridge=yes` (roads & footways) and `natural=water` / `waterway=riverbank` polygons:
  - `OSM_Bridges_Structure`: dressed-granite/concrete structural bridge decks, fascia
    girders, river piers with waterline plinths, abutments, arched pedestrian footbridges,
    and vertical river/canal quay retaining walls with overhanging granite coping stones.
  - `OSM_Bridges_Railings`: dark architectural steel bridge guardrails/parapets (on both
    outer edges of road bridges, automatically suppressing interior edges between parallel
    dual-carriageway spans), footbridge railings, and riverside quay safety railings.
  - `extract_bridge_exclusion_zones()`: global helper used by `osm_vegetation.py` so trees
    and bushes are never placed on bridge decks or over water.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import shutil
from typing import Any, Callable, Sequence
import xml.etree.ElementTree as ET

try:
    import carla  # type: ignore
except ImportError:
    carla = None  # type: ignore

try:
    from Util.MapBuilder.cmesh import write_cmesh_file
except ImportError:
    try:
        from cmesh import write_cmesh_file
    except ImportError:
        write_cmesh_file = None  # type: ignore


@dataclass
class BridgeQuayConfig:
    deck_depth_m: float = 0.90          # Structural girder depth below road surface
    parapet_plinth_w_m: float = 0.24    # Granite parapet curb base width
    parapet_plinth_h_m: float = 0.22    # Granite parapet curb base height above sidewalk
    railing_height_m: float = 1.12      # Total railing top height above bridge sidewalk
    railing_post_spacing_m: float = 2.2 # Vertical steel stanchion spacing on bridges
    pier_spacing_m: float = 24.0        # Spacing between river piers on long bridges
    pier_thickness_m: float = 1.60      # Pier longitudinal thickness along bridge
    footbridge_width_m: float = 3.20    # Default walkable pedestrian footbridge width
    footbridge_arch_m: float = 1.60     # Mid-span parabolic arch rise over water
    quay_coping_width_m: float = 0.70   # Overhanging granite quay capstone width
    quay_coping_thick_m: float = 0.14   # Granite quay capstone thickness
    quay_apron_width_m: float = 4.20    # Landward granite embankment apron behind coping
    quay_railing_spacing_m: float = 2.6 # Vertical post spacing along quay walls
    sample_step_m: float = 2.5          # Longitudinal sampling along bridge spans


# =============================================================================
# Geometry Primitives (Verified Unreal Engine LH CW Front-Face Winding)
# =============================================================================

def _find_granite_texture() -> Path | None:
    here = Path(__file__).resolve().parent
    for cand in (
        here / "assets" / "facades" / "bridge_granite_masonry.png",
        here.parent.parent / "Util" / "MapBuilder" / "assets" / "facades" / "bridge_granite_masonry.png",
    ):
        if cand.is_file():
            return cand
    return None


def _point_in_polygon_2d(pt: tuple[float, float], poly: Sequence[tuple[float, float]]) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_int:
                inside = not inside
    return inside


def _append_oriented_tri(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    norms: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    uv0: tuple[float, float],
    uv1: tuple[float, float],
    uv2: tuple[float, float],
    outward_hint: tuple[float, float, float],
) -> None:
    """Appends a triangle oriented for Unreal Engine LH front-face visibility along `outward_hint`."""
    e1x, e1y, e1z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    e2x, e2y, e2z = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    cx = e1y * e2z - e1z * e2y
    cy = e1z * e2x - e1x * e2z
    cz = e1x * e2y - e1y * e2x
    clen = math.sqrt(cx * cx + cy * cy + cz * cz)
    if clen < 1e-7:
        return
    nx, ny, nz = cx / clen, cy / clen, cz / clen
    if (nx * outward_hint[0] + ny * outward_hint[1] + nz * outward_hint[2]) >= 0.0:
        out_n = (nx, ny, nz)
        base = len(verts)
        verts.extend([p0, p2, p1])
        norms.extend([out_n, out_n, out_n])
        uvs.extend([uv0, uv2, uv1])
        tris.append((base, base + 1, base + 2))
    else:
        out_n = (-nx, -ny, -nz)
        base = len(verts)
        verts.extend([p0, p1, p2])
        norms.extend([out_n, out_n, out_n])
        uvs.extend([uv0, uv1, uv2])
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
    outward_hint: tuple[float, float, float],
    uv_scale: float = 3.0,
) -> None:
    """Appends a quad (p0->p1->p2->p3) facing `outward_hint` with world-metric UVs."""
    w_len = math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2)
    h_len = math.sqrt((p3[0] - p0[0]) ** 2 + (p3[1] - p0[1]) ** 2 + (p3[2] - p0[2]) ** 2)
    u1 = w_len / max(uv_scale, 0.1)
    v1 = h_len / max(uv_scale, 0.1)
    _append_oriented_tri(verts, tris, norms, uvs, p0, p1, p2, (0.0, 0.0), (u1, 0.0), (u1, v1), outward_hint)
    _append_oriented_tri(verts, tris, norms, uvs, p0, p2, p3, (0.0, 0.0), (u1, v1), (0.0, v1), outward_hint)


def _append_box_prism(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    norms: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    fx: float,
    fy: float,
    half_len: float,
    half_wid: float,
    uv_scale: float = 3.0,
) -> None:
    """Appends a watertight 6-face oriented 3D rectangular prism (e.g. pier, post, bollard)."""
    if z1 <= z0 + 1e-4:
        return
    rx, ry = -fy, fx
    c00 = (cx - half_len * fx - half_wid * rx, cy - half_len * fy - half_wid * ry)
    c10 = (cx + half_len * fx - half_wid * rx, cy + half_len * fy - half_wid * ry)
    c11 = (cx + half_len * fx + half_wid * rx, cy + half_len * fy + half_wid * ry)
    c01 = (cx - half_len * fx + half_wid * rx, cy - half_len * fy + half_wid * ry)
    b0, b1, b2, b3 = (c00[0], c00[1], z0), (c10[0], c10[1], z0), (c11[0], c11[1], z0), (c01[0], c01[1], z0)
    t0, t1, t2, t3 = (c00[0], c00[1], z1), (c10[0], c10[1], z1), (c11[0], c11[1], z1), (c01[0], c01[1], z1)
    # 4 vertical sides + top cap
    _append_oriented_quad(verts, tris, norms, uvs, b0, b1, t1, t0, (-rx, -ry, 0.0), uv_scale)
    _append_oriented_quad(verts, tris, norms, uvs, b1, b2, t2, t1, (fx, fy, 0.0), uv_scale)
    _append_oriented_quad(verts, tris, norms, uvs, b2, b3, t3, t2, (rx, ry, 0.0), uv_scale)
    _append_oriented_quad(verts, tris, norms, uvs, b3, b0, t0, t3, (-fx, -fy, 0.0), uv_scale)
    _append_oriented_quad(verts, tris, norms, uvs, t0, t1, t2, t3, (0.0, 0.0, 1.0), uv_scale)


def _append_beam_segment(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    norms: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    nx: float,
    ny: float,
    half_w: float,
    half_h: float,
    uv_scale: float = 2.0,
) -> None:
    """Appends a 4-sided extruded horizontal/sloped beam from p0 to p1 with cross-section (2*half_w x 2*half_h)."""
    a_lo_l = (p0[0] - half_w * nx, p0[1] - half_w * ny, p0[2] - half_h)
    a_lo_r = (p0[0] + half_w * nx, p0[1] + half_w * ny, p0[2] - half_h)
    a_hi_r = (p0[0] + half_w * nx, p0[1] + half_w * ny, p0[2] + half_h)
    a_hi_l = (p0[0] - half_w * nx, p0[1] - half_w * ny, p0[2] + half_h)

    b_lo_l = (p1[0] - half_w * nx, p1[1] - half_w * ny, p1[2] - half_h)
    b_lo_r = (p1[0] + half_w * nx, p1[1] + half_w * ny, p1[2] - half_h)
    b_hi_r = (p1[0] + half_w * nx, p1[1] + half_w * ny, p1[2] + half_h)
    b_hi_l = (p1[0] - half_w * nx, p1[1] - half_w * ny, p1[2] + half_h)

    _append_oriented_quad(verts, tris, norms, uvs, a_hi_l, b_hi_l, b_hi_r, a_hi_r, (0.0, 0.0, 1.0), uv_scale)
    _append_oriented_quad(verts, tris, norms, uvs, a_lo_r, b_lo_r, b_lo_l, a_lo_l, (0.0, 0.0, -1.0), uv_scale)
    _append_oriented_quad(verts, tris, norms, uvs, a_lo_r, b_lo_r, b_hi_r, a_hi_r, (nx, ny, 0.0), uv_scale)
    _append_oriented_quad(verts, tris, norms, uvs, a_hi_l, b_hi_l, b_lo_l, a_lo_l, (-nx, -ny, 0.0), uv_scale)


def _emit_railing_run(
    rail_v: list[tuple[float, float, float]],
    rail_t: list[tuple[int, int, int]],
    rail_n: list[tuple[float, float, float]],
    rail_uv: list[tuple[float, float]],
    pts_3d: Sequence[tuple[float, float, float]],
    out_normals: Sequence[tuple[float, float]],
    railing_h: float = 1.12,
    plinth_h: float = 0.22,
    post_spacing: float = 2.2,
    emit_lower_rail: bool = True,
) -> None:
    """
    Emits a sleek European architectural steel guardrail/railing along `pts_3d`:
    - Vertical 7cm steel stanchion posts every `post_spacing` meters
    - Continuous wide top handrail at `z + railing_h`
    - Continuous mid rail at `z + 0.62 * railing_h`
    - Optional lower safety rail at `z + plinth_h + 0.18`
    """
    m = len(pts_3d)
    if m < 2:
        return

    # Cumulative arc length along the railing run
    cum = [0.0]
    for i in range(1, m):
        cum.append(cum[-1] + math.hypot(pts_3d[i][0] - pts_3d[i - 1][0], pts_3d[i][1] - pts_3d[i - 1][1]))
    total_len = cum[-1]
    if total_len < 0.6:
        return

    # 1. Continuous horizontal rails along segments
    rail_levels: list[tuple[float, float, float]] = [
        (railing_h, 0.045, 0.025),                # Top wide handrail (9cm x 5cm)
        (0.5 * (plinth_h + railing_h) + 0.06, 0.024, 0.020),  # Mid safety bar
    ]
    if emit_lower_rail:
        rail_levels.append((plinth_h + 0.16, 0.024, 0.020))   # Lower safety bar

    for i in range(m - 1):
        p0, p1 = pts_3d[i], pts_3d[i + 1]
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 0.05:
            continue
        nx = 0.5 * (out_normals[i][0] + out_normals[i + 1][0])
        ny = 0.5 * (out_normals[i][1] + out_normals[i + 1][1])
        nlen = math.hypot(nx, ny)
        if nlen < 1e-5:
            continue
        nx, ny = nx / nlen, ny / nlen
        for z_off, hw, hh in rail_levels:
            _append_beam_segment(
                rail_v, rail_t, rail_n, rail_uv,
                (p0[0], p0[1], p0[2] + z_off),
                (p1[0], p1[1], p1[2] + z_off),
                nx, ny, hw, hh, uv_scale=2.0,
            )

    # 2. Vertical stanchion posts sampled evenly along arc length
    n_posts = max(2, int(round(total_len / max(post_spacing, 1.0))) + 1)
    seg_idx = 0
    for k in range(n_posts):
        target_s = total_len * (k / (n_posts - 1))
        while seg_idx < m - 2 and cum[seg_idx + 1] < target_s:
            seg_idx += 1
        ds = max(cum[seg_idx + 1] - cum[seg_idx], 1e-6)
        t = max(0.0, min(1.0, (target_s - cum[seg_idx]) / ds))
        p0, p1 = pts_3d[seg_idx], pts_3d[seg_idx + 1]
        px = p0[0] + t * (p1[0] - p0[0])
        py = p0[1] + t * (p1[1] - p0[1])
        pz = p0[2] + t * (p1[2] - p0[2])
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        dlen = math.hypot(dx, dy)
        fx, fy = (dx / dlen, dy / dlen) if dlen > 1e-5 else (1.0, 0.0)
        # Slightly thicker end posts at k==0 and k==n_posts-1
        phw = 0.055 if (k == 0 or k == n_posts - 1) else 0.032
        _append_box_prism(
            rail_v, rail_t, rail_n, rail_uv,
            px, py, pz + max(0.0, plinth_h - 0.04), pz + railing_h + 0.01,
            fx, fy, phw, phw, uv_scale=1.5,
        )


# =============================================================================
# Bridge & Water Extraction (also exported for Vegetation Exclusion!)
# =============================================================================

def extract_bridge_exclusion_zones(
    osm_xml_or_path: str | Path,
    project_xy_fn: Callable[[float, float], tuple[float, float]],
) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    """
    Extracts `(bridge_polylines_2d, water_polygons_2d)` from OSM XML in CARLA 2D coordinates.
    Used both by `osm_bridges.py` and `osm_vegetation.py` to prevent trees/bushes from
    spawning on bridge decks or over water.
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

    bridge_lines: list[list[tuple[float, float]]] = []
    water_polys: list[list[tuple[float, float]]] = []

    for w in root.findall("way"):
        tags = {t.get("k", ""): t.get("v", "") for t in w.findall("tag")}
        nds = [nd.get("ref", "") for nd in w.findall("nd") if nd.get("ref", "") in nodes_xy]
        if len(nds) < 2:
            continue
        pts = [nodes_xy[r] for r in nds]

        br = tags.get("bridge", "").strip().lower()
        if br and br not in ("no", "false") and (tags.get("highway") or tags.get("railway")):
            bridge_lines.append(pts)

        nat = tags.get("natural", "").strip().lower()
        ww = tags.get("waterway", "").strip().lower()
        if (nat == "water" or ww == "riverbank") and len(pts) >= 4:
            poly = pts[:-1] if pts[0] == pts[-1] else pts
            if len(poly) >= 3:
                water_polys.append(poly)

    return bridge_lines, water_polys


def point_on_bridge_or_water(
    px: float,
    py: float,
    bridge_lines: Sequence[Sequence[tuple[float, float]]],
    water_polys: Sequence[Sequence[tuple[float, float]]],
    bridge_half_width_m: float = 13.5,
) -> bool:
    """Returns True if `(px, py)` lies on/within a bridge deck corridor or over a water polygon."""
    bw2 = bridge_half_width_m * bridge_half_width_m
    for line in bridge_lines:
        for i in range(len(line) - 1):
            x0, y0 = line[i]
            x1, y1 = line[i + 1]
            # Fast bbox reject
            if px < min(x0, x1) - bridge_half_width_m or px > max(x0, x1) + bridge_half_width_m:
                continue
            if py < min(y0, y1) - bridge_half_width_m or py > max(y0, y1) + bridge_half_width_m:
                continue
            dx, dy = x1 - x0, y1 - y0
            l2 = dx * dx + dy * dy
            if l2 < 1e-6:
                d2 = (px - x0) ** 2 + (py - y0) ** 2
            else:
                t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
                d2 = (px - (x0 + t * dx)) ** 2 + (py - (y0 + t * dy)) ** 2
            if d2 <= bw2:
                return True
    for poly in water_polys:
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        if min(xs) <= px <= max(xs) and min(ys) <= py <= max(ys):
            if _point_in_polygon_2d((px, py), poly):
                return True
    return False


# =============================================================================
# Main Generator: Road Bridges, Footbridges, Guardrails & River Quay Walls
# =============================================================================

def _outer_road_edges_at(
    wp_ref: Any,
    carla_map: Any,
) -> tuple[
    tuple[float, float, float],  # left_outer (x, y, z_top)
    tuple[float, float, float],  # right_outer (x, y, z_top)
    tuple[float, float],         # left_outward_normal (nx, ny)
    tuple[float, float],         # right_outward_normal (nx, ny)
    float,                       # z_road_surface
]:
    """
    Walks laterally across ALL lanes of `wp_ref`'s road at `s` (Driving, Biking, Shoulder,
    Sidewalk, Border) to find exact physical outer left and outer right deck edges.
    Left/right are relative to `wp_ref`'s driving yaw (`F = (cos, sin)`, `R = (-sin, cos)`, `L = (sin, -cos)`).
    """
    rid = int(wp_ref.road_id)
    rad = math.radians(wp_ref.transform.rotation.yaw)
    fx, fy = math.cos(rad), math.sin(rad)
    rx, ry = -fy, fx
    lx, ly = fy, -fx
    z_road = float(wp_ref.transform.location.z)

    # Collect ALL sibling lanes on both sides of the road centerline via exact XODR lane_id
    # (never rely on get_left_lane/get_right_lane across lane 0, because yaw flips 180 deg!)
    lanes: list[Any] = [wp_ref]
    seen = {int(wp_ref.lane_id)}
    s_val = float(wp_ref.s)
    for sign in (-1, 1):
        for step_id in range(1, 16):
            lid = sign * step_id
            if lid in seen:
                continue
            lw = carla_map.get_waypoint_xodr(rid, lid, s_val)
            if lw is None:
                # Some roads start at lane ±2 or skip a dead lane; stop after 2 consecutive misses
                if step_id > 2 and carla_map.get_waypoint_xodr(rid, sign * (step_id + 1), s_val) is None:
                    break
                continue
            seen.add(lid)
            if float(lw.lane_width) > 0.05:
                lanes.append(lw)

    # Project every lane's two edges onto lateral axis R = (rx, ry) from wp_ref
    ref_x = float(wp_ref.transform.location.x)
    ref_y = float(wp_ref.transform.location.y)
    min_r = 1e9
    max_r = -1e9
    left_is_sw = False
    right_is_sw = False
    for lw in lanes:
        ll = lw.transform.location
        lat_c = (float(ll.x) - ref_x) * rx + (float(ll.y) - ref_y) * ry
        hw = 0.5 * float(lw.lane_width)
        is_sw = str(lw.lane_type).split(".")[-1].lower() == "sidewalk"
        if lat_c - hw < min_r:
            min_r = lat_c - hw
            left_is_sw = is_sw
        if lat_c + hw > max_r:
            max_r = lat_c + hw
            right_is_sw = is_sw

    z_l = z_road + (0.155 if left_is_sw else 0.02)
    z_r = z_road + (0.155 if right_is_sw else 0.02)
    p_left = (ref_x + min_r * rx, ref_y + min_r * ry, z_l)
    p_right = (ref_x + max_r * rx, ref_y + max_r * ry, z_r)
    return p_left, p_right, (lx, ly), (rx, ry), z_road


def generate_bridges_and_quays_layers(
    osm_xml_or_path: str | Path,
    carla_map: Any,
    xodr_xml: str,
    project_xy_fn: Callable[[float, float], tuple[float, float]],
    elevation_model: Any = None,
    textures_dir: Path | None = None,
    config: BridgeQuayConfig | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Generates two architectural 3D layers:
      - `structure` (`OSM_Bridges_Structure`): granite/concrete bridge decks, fascia beams,
        river piers, abutments, arched pedestrian footbridges, and vertical river quay walls.
      - `railings` (`OSM_Bridges_Railings`): charcoal steel guardrails/parapets on road
        bridges, footbridges, and riverside quay embankments.
    """
    if config is None:
        config = BridgeQuayConfig()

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

    # 1. Parse OSM nodes, road bridges, footbridges, and water polygons
    nodes_xy: dict[str, tuple[float, float]] = {}
    for n in root.findall("node"):
        nid = n.get("id")
        lat_s, lon_s = n.get("lat"), n.get("lon")
        if nid and lat_s and lon_s:
            nodes_xy[nid] = project_xy_fn(float(lat_s), float(lon_s))

    road_bridge_segs: list[tuple[float, float, float, float, float, float, float, float]] = []
    foot_bridges: list[tuple[str, list[tuple[float, float]], float]] = []
    water_polys: list[list[tuple[float, float]]] = []
    water_bboxes: list[tuple[float, float, float, float]] = []

    for w in root.findall("way"):
        wid = w.get("id", "")
        tags = {t.get("k", ""): t.get("v", "") for t in w.findall("tag")}
        nds = [nd.get("ref", "") for nd in w.findall("nd") if nd.get("ref", "") in nodes_xy]
        if len(nds) < 2:
            continue
        pts = [nodes_xy[r] for r in nds]

        nat = tags.get("natural", "").strip().lower()
        ww = tags.get("waterway", "").strip().lower()
        if (nat == "water" or ww == "riverbank") and len(pts) >= 4:
            poly = pts[:-1] if pts[0] == pts[-1] else pts
            if len(poly) >= 3:
                # Ensure CCW orientation (positive signed area)
                area = sum(
                    poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
                    for i in range(len(poly))
                )
                if area < 0.0:
                    poly = list(reversed(poly))
                water_polys.append(poly)
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                water_bboxes.append((min(xs), min(ys), max(xs), max(ys)))

        br = tags.get("bridge", "").strip().lower()
        if br and br not in ("no", "false"):
            hw = tags.get("highway", "").strip().lower()
            if hw in ("footway", "pedestrian", "path", "cycleway", "steps"):
                try:
                    fw = float(tags.get("width", str(config.footbridge_width_m)))
                    fw = max(2.0, min(6.0, fw))
                except ValueError:
                    fw = config.footbridge_width_m
                foot_bridges.append((wid, pts, fw))
            elif hw:
                for i in range(len(pts) - 1):
                    x0, y0 = pts[i]
                    x1, y1 = pts[i + 1]
                    dx, dy = x1 - x0, y1 - y0
                    L = math.hypot(dx, dy)
                    if L > 0.2:
                        road_bridge_segs.append((x0, y0, x1, y1, dx, dy, L * L, math.atan2(dy, dx)))

    def _in_any_water(px: float, py: float, margin: float = 0.0) -> bool:
        for poly, (bx0, by0, bx1, by1) in zip(water_polys, water_bboxes):
            if bx0 - margin <= px <= bx1 + margin and by0 - margin <= py <= by1 + margin:
                if _point_in_polygon_2d((px, py), poly):
                    return True
        return False

    # Spatial grid for road bridge segments (25m cells)
    br_grid: dict[tuple[int, int], list[tuple[float, float, float, float, float, float, float, float]]] = defaultdict(list)
    for seg in road_bridge_segs:
        x0, y0, x1, y1 = seg[:4]
        for gx in range(int(math.floor((min(x0, x1) - 15.0) / 25.0)), int(math.floor((max(x0, x1) + 15.0) / 25.0)) + 1):
            for gy in range(int(math.floor((min(y0, y1) - 15.0) / 25.0)), int(math.floor((max(y0, y1) + 15.0) / 25.0)) + 1):
                br_grid[(gx, gy)].append(seg)

    def _near_osm_road_bridge(px: float, py: float, yaw_rad: float, max_dist: float = 12.5) -> bool:
        gx, gy = int(math.floor(px / 25.0)), int(math.floor(py / 25.0))
        for x0, y0, x1, y1, dx, dy, l2, sang in br_grid.get((gx, gy), ()):
            t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
            d = math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))
            if d <= max_dist:
                ad = abs(yaw_rad - sang) % math.pi
                ad = min(ad, math.pi - ad)
                if ad <= math.radians(38.0):
                    return True
        return False

    st_v: list[tuple[float, float, float]] = []
    st_t: list[tuple[int, int, int]] = []
    st_n: list[tuple[float, float, float]] = []
    st_uv: list[tuple[float, float]] = []

    rl_v: list[tuple[float, float, float]] = []
    rl_t: list[tuple[int, int, int]] = []
    rl_n: list[tuple[float, float, float]] = []
    rl_uv: list[tuple[float, float]] = []

    road_bridge_spans_count = 0
    piers_count = 0
    footbridges_count = 0
    quay_walls_len_m = 0.0
    emitted_road_bridges: list[tuple[list[tuple[float, float, float]], float]] = []

    # -------------------------------------------------------------------------
    # 2. Road Bridges: Structural Decks, Fascia Girders, Piers, Abutments & Guardrails
    # -------------------------------------------------------------------------
    if carla_map is not None and carla is not None and xodr_xml:
        xroot = ET.fromstring(xodr_xml)
        road_defs: list[tuple[int, float, int, bool]] = []
        for r in xroot.findall("road"):
            rid = int(r.get("id", "0"))
            L = float(r.get("length", "0.0"))
            is_junc = int(r.get("junction", "-1")) != -1
            if L < 2.0:
                continue
            ls = r.find("./lanes/laneSection[1]")
            if ls is None:
                continue
            drv_ids = [
                int(l.get("id", "0"))
                for l in ls.findall(".//lane")
                if l.get("type") == "driving" and l.get("id", "0").lstrip("-").isdigit()
            ]
            if not drv_ids:
                continue
            # Prefer innermost driving lane (-1 or +1) as stable reference anchor
            ref_lid = -1 if -1 in drv_ids else (1 if 1 in drv_ids else drv_ids[0])
            road_defs.append((rid, L, ref_lid, is_junc))

        # Helper to check if an outer edge is actually adjacent to a sibling parallel bridge deck
        # (so we never place a guardrail down the middle of a dual-carriageway bridge!)
        def _has_parallel_bridge_on_side(
            px: float,
            py: float,
            pz: float,
            out_nx: float,
            out_ny: float,
            fwd_x: float,
            fwd_y: float,
            self_rid: int,
        ) -> bool:
            probe_mask = (
                carla.LaneType.Driving
                | carla.LaneType.Biking
                | carla.LaneType.Sidewalk
                | carla.LaneType.Shoulder
                | carla.LaneType.Median
                | carla.LaneType.Border
            )
            for d_probe in (0.8, 1.8, 3.0, 4.5, 6.0, 7.5, 9.0):
                qx = px + d_probe * out_nx
                qy = py + d_probe * out_ny
                cand = carla_map.get_waypoint(
                    carla.Location(x=qx, y=qy, z=pz),
                    project_to_road=False,
                    lane_type=probe_mask,
                )
                if cand is None or int(cand.road_id) == self_rid:
                    continue
                if abs(float(cand.transform.location.z) - pz) > 1.2:
                    continue
                crad = math.radians(cand.transform.rotation.yaw)
                if abs(fwd_x * math.cos(crad) + fwd_y * math.sin(crad)) >= 0.65:
                    return True
            return False

        def _emit_road_bridge_span(
            rid: int,
            stations: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float], tuple[float, float], float, float, float, float]],
            is_junc: bool = False,
        ) -> None:
            nonlocal road_bridge_spans_count, piers_count
            if len(stations) < 2:
                return
            span_len = stations[-1][5] - stations[0][5]
            if span_len < 4.0:
                return
            # Require at least one station actually crossing water OR elevated >= 1.2m above ground
            over_water = any(
                _in_any_water(0.5 * (st[0][0] + st[1][0]), 0.5 * (st[0][1] + st[1][1]))
                or (st[4] - _ground_z(0.5 * (st[0][0] + st[1][0]), 0.5 * (st[0][1] + st[1][1]))) >= 1.2
                for st in stations
            )
            if not over_water:
                return

            road_bridge_spans_count += 1
            depth = config.deck_depth_m
            pw = config.parapet_plinth_w_m
            ph = config.parapet_plinth_h_m

            # Record road-bridge deck corridor (extended 3.2m past each end to cover any OpenDRIVE
            # road-to-junction seam sitting right on a canal/river bank!)
            rb_center: list[tuple[float, float, float]] = []
            rb_max_hw = 2.0
            for st in stations:
                pL_s, pR_s = st[0], st[1]
                cx_s = 0.5 * (pL_s[0] + pR_s[0])
                cy_s = 0.5 * (pL_s[1] + pR_s[1])
                rb_center.append((cx_s, cy_s, st[4]))
                rb_max_hw = max(rb_max_hw, 0.5 * math.hypot(pR_s[0] - pL_s[0], pR_s[1] - pL_s[1]))
            if len(rb_center) >= 2:
                # Extend both ends along bridge tangent
                dx0 = rb_center[1][0] - rb_center[0][0]
                dy0 = rb_center[1][1] - rb_center[0][1]
                l0 = math.hypot(dx0, dy0)
                if l0 > 1e-4:
                    rb_center.insert(0, (rb_center[0][0] - 3.2 * dx0 / l0, rb_center[0][1] - 3.2 * dy0 / l0, rb_center[0][2]))
                dx1 = rb_center[-1][0] - rb_center[-2][0]
                dy1 = rb_center[-1][1] - rb_center[-2][1]
                l1 = math.hypot(dx1, dy1)
                if l1 > 1e-4:
                    rb_center.append((rb_center[-1][0] + 3.2 * dx1 / l1, rb_center[-1][1] + 3.2 * dy1 / l1, rb_center[-1][2]))
                emitted_road_bridges.append((rb_center, rb_max_hw))

            left_rail_pts: list[tuple[float, float, float]] = []
            left_rail_norms: list[tuple[float, float]] = []
            right_rail_pts: list[tuple[float, float, float]] = []
            right_rail_norms: list[tuple[float, float]] = []

            def _flush_rail(pts_r: list[tuple[float, float, float]], nms_r: list[tuple[float, float]]) -> None:
                if len(pts_r) >= 2:
                    _emit_railing_run(
                        rl_v, rl_t, rl_n, rl_uv,
                        pts_r, nms_r,
                        railing_h=config.railing_height_m,
                        plinth_h=ph,
                        post_spacing=config.railing_post_spacing_m,
                        emit_lower_rail=True,
                    )
                pts_r.clear()
                nms_r.clear()

            # 1. Structural deck soffit + left/right stone fascia girders + granite parapet plinths
            for i in range(len(stations) - 1):
                pL0, pR0, nL0, nR0, zr0, s0, fx0, fy0 = stations[i]
                pL1, pR1, nL1, nR1, zr1, s1, fx1, fy1 = stations[i + 1]
                z_sof0 = zr0 - depth
                z_sof1 = zr1 - depth

                L_top0 = (pL0[0], pL0[1], pL0[2])
                L_top1 = (pL1[0], pL1[1], pL1[2])
                L_bot0 = (pL0[0], pL0[1], z_sof0)
                L_bot1 = (pL1[0], pL1[1], z_sof1)

                R_top0 = (pR0[0], pR0[1], pR0[2])
                R_top1 = (pR1[0], pR1[1], pR1[2])
                R_bot0 = (pR0[0], pR0[1], z_sof0)
                R_bot1 = (pR1[0], pR1[1], z_sof1)

                # Bottom soffit slab (facing downward -Z)
                _append_oriented_quad(st_v, st_t, st_n, st_uv, L_bot0, R_bot0, R_bot1, L_bot1, (0.0, 0.0, -1.0), uv_scale=4.0)
                # Left & Right structural fascia beams
                _append_oriented_quad(st_v, st_t, st_n, st_uv, L_bot0, L_bot1, L_top1, L_top0, (nL0[0], nL0[1], 0.0), uv_scale=3.0)
                _append_oriented_quad(st_v, st_t, st_n, st_uv, R_bot0, R_bot1, R_top1, R_top0, (nR0[0], nR0[1], 0.0), uv_scale=3.0)

                # End bulkheads at start/end of span — stop strictly beneath the driving-lane asphalt
                # (`zr - 0.04m`), NEVER at outer sidewalk-curb height (`pL[2]` / `pR[2]`), so zero
                # vertical stone walls protrude above the roadway across driving/bike lanes!
                if i == 0:
                    L_bh0 = (pL0[0], pL0[1], zr0 - 0.04)
                    R_bh0 = (pR0[0], pR0[1], zr0 - 0.04)
                    _append_oriented_quad(st_v, st_t, st_n, st_uv, L_bot0, R_bot0, R_bh0, L_bh0, (-fx0, -fy0, 0.0), uv_scale=3.0)
                if i == len(stations) - 2:
                    L_bh1 = (pL1[0], pL1[1], zr1 - 0.04)
                    R_bh1 = (pR1[0], pR1[1], zr1 - 0.04)
                    _append_oriented_quad(st_v, st_t, st_n, st_uv, R_bot1, L_bot1, L_bh1, R_bh1, (fx1, fy1, 0.0), uv_scale=3.0)

                # Check outer-edge status for granite parapet plinth + steel guardrail:
                # Only emit over actual water/drop (starting after any perpendicular riverside sidewalk
                # or junction approach) and never along an interior seam between parallel bridge decks!
                def _edge_needs_bridge_rail(
                    emx: float, emy: float, emz: float, enx: float, eny: float, efx: float, efy: float
                ) -> bool:
                    # Never emit curved bridge guardrails along interior junction connecting roads
                    # (which slice across intersection corners and sit inside junction sidewalks!)
                    if is_junc:
                        return False
                    if _has_parallel_bridge_on_side(emx, emy, emz, enx, eny, efx, efy, rid):
                        return False
                    over_drop_here = (
                        _in_any_water(emx, emy, margin=0.75)
                        or _in_any_water(emx + 1.2 * enx, emy + 1.2 * eny, margin=0.25)
                        or (emz - _ground_z(emx + 1.5 * enx, emy + 1.5 * eny)) > 0.75
                    )
                    if not over_drop_here:
                        return False
                    # Do not block a perpendicular riverside street's sidewalk/lane at grade
                    if carla_map is not None and carla is not None:
                        other_wp = carla_map.get_waypoint(
                            carla.Location(x=emx + 0.6 * enx, y=emy + 0.6 * eny, z=emz),
                            project_to_road=False,
                            lane_type=carla.LaneType.Driving | carla.LaneType.Sidewalk | carla.LaneType.Biking,
                        )
                        if other_wp is not None and int(other_wp.road_id) != rid:
                            if abs(float(other_wp.transform.location.z) - emz) < 0.8:
                                return False
                    return True

                mxL = 0.5 * (pL0[0] + pL1[0])
                myL = 0.5 * (pL0[1] + pL1[1])
                mzL = 0.5 * (zr0 + zr1)
                if _edge_needs_bridge_rail(mxL, myL, mzL, nL0[0], nL0[1], fx0, fy0):
                    # Granite parapet plinth sitting flush on outer edge (inward from outer fascia by pw)
                    cL0 = (pL0[0] - 0.5 * pw * nL0[0], pL0[1] - 0.5 * pw * nL0[1], pL0[2])
                    cL1 = (pL1[0] - 0.5 * pw * nL1[0], pL1[1] - 0.5 * pw * nL1[1], pL1[2])
                    _append_beam_segment(
                        st_v, st_t, st_n, st_uv,
                        (cL0[0], cL0[1], cL0[2] + 0.5 * ph),
                        (cL1[0], cL1[1], cL1[2] + 0.5 * ph),
                        nL0[0], nL0[1], 0.5 * pw, 0.5 * ph, uv_scale=2.5,
                    )
                    if not left_rail_pts:
                        left_rail_pts.append(cL0)
                        left_rail_norms.append(nL0)
                    left_rail_pts.append(cL1)
                    left_rail_norms.append(nL1)
                else:
                    _flush_rail(left_rail_pts, left_rail_norms)

                mxR = 0.5 * (pR0[0] + pR1[0])
                myR = 0.5 * (pR0[1] + pR1[1])
                mzR = 0.5 * (zr0 + zr1)
                if _edge_needs_bridge_rail(mxR, myR, mzR, nR0[0], nR0[1], fx0, fy0):
                    cR0 = (pR0[0] - 0.5 * pw * nR0[0], pR0[1] - 0.5 * pw * nR0[1], pR0[2])
                    cR1 = (pR1[0] - 0.5 * pw * nR1[0], pR1[1] - 0.5 * pw * nR1[1], pR1[2])
                    _append_beam_segment(
                        st_v, st_t, st_n, st_uv,
                        (cR0[0], cR0[1], cR0[2] + 0.5 * ph),
                        (cR1[0], cR1[1], cR1[2] + 0.5 * ph),
                        nR0[0], nR0[1], 0.5 * pw, 0.5 * ph, uv_scale=2.5,
                    )
                    if not right_rail_pts:
                        right_rail_pts.append(cR0)
                        right_rail_norms.append(nR0)
                    right_rail_pts.append(cR1)
                    right_rail_norms.append(nR1)
                else:
                    _flush_rail(right_rail_pts, right_rail_norms)

            _flush_rail(left_rail_pts, left_rail_norms)
            _flush_rail(right_rail_pts, right_rail_norms)

            # 2. River Piers & Bank Abutments extending from soffit down to riverbed
            def _emit_pier_at(st_idx: int, thick_m: float, is_abutment: bool = False) -> None:
                nonlocal piers_count
                pL, pR, _nL, _nR, zr, _s, fx, fy = stations[st_idx]
                z_sof = zr - depth
                cx = 0.5 * (pL[0] + pR[0])
                cy = 0.5 * (pL[1] + pR[1])
                w_deck = math.hypot(pR[0] - pL[0], pR[1] - pL[1])
                if w_deck < 1.5:
                    return
                pier_half_w = max(0.8, 0.5 * w_deck - (0.05 if is_abutment else 0.45))
                # Main granite pier shaft from riverbed up into soffit (+0.15m overlap)
                _append_box_prism(
                    st_v, st_t, st_n, st_uv,
                    cx, cy, riverbed_z, z_sof + 0.15,
                    fx, fy, 0.5 * thick_m, pier_half_w, uv_scale=3.0,
                )
                # Wider waterline stone cutwater plinth (gives classic European masonry bridge look!)
                if not is_abutment and z_sof > water_z + 1.0:
                    _append_box_prism(
                        st_v, st_t, st_n, st_uv,
                        cx, cy, riverbed_z, water_z + 0.65,
                        fx, fy, 0.5 * thick_m + 0.35, pier_half_w + 0.35, uv_scale=3.0,
                    )
                piers_count += 1

            # Bank abutments at start and end of span
            _emit_pier_at(0, thick_m=2.2, is_abutment=True)
            _emit_pier_at(len(stations) - 1, thick_m=2.2, is_abutment=True)

            # Intermediate river piers every ~pier_spacing_m when span > 26m
            if span_len >= 26.0:
                n_bays = max(2, int(round(span_len / config.pier_spacing_m)))
                for b in range(1, n_bays):
                    target_s = stations[0][5] + span_len * (b / n_bays)
                    best_i = min(range(1, len(stations) - 1), key=lambda k: abs(stations[k][5] - target_s))
                    pL, pR, _, _, zr, _, _, _ = stations[best_i]
                    mx, my = 0.5 * (pL[0] + pR[0]), 0.5 * (pL[1] + pR[1])
                    if _in_any_water(mx, my, margin=4.0) or (zr - _ground_z(mx, my)) >= 1.5:
                        _emit_pier_at(best_i, thick_m=config.pier_thickness_m, is_abutment=False)

        # Scan every OpenDRIVE road for bridge runs
        for rid, L, ref_lid, is_junc in road_defs:
            n_st = max(2, int(math.ceil(L / config.sample_step_m)))
            cur_run: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float], tuple[float, float], float, float, float, float]] = []
            for k in range(n_st + 1):
                s = min(max(L * (k / n_st), 0.05), max(0.05, L - 0.05))
                wp = carla_map.get_waypoint_xodr(rid, ref_lid, s)
                if wp is None:
                    if cur_run:
                        _emit_road_bridge_span(rid, cur_run, is_junc=is_junc)
                        cur_run = []
                    continue
                loc = wp.transform.location
                yaw_rad = math.radians(wp.transform.rotation.yaw)
                fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
                # Keep junction roads only when directly over water (avoid putting railings across normal intersections!)
                if is_junc:
                    on_br = _in_any_water(loc.x, loc.y) and (loc.z > water_z + 0.5)
                else:
                    on_br = (
                        (_in_any_water(loc.x, loc.y, margin=2.5) and loc.z > water_z + 0.5)
                        or _near_osm_road_bridge(loc.x, loc.y, yaw_rad, max_dist=12.5)
                    )
                if on_br:
                    pL, pR, nL, nR, zr = _outer_road_edges_at(wp, carla_map)
                    cur_run.append((pL, pR, nL, nR, zr, s, fx, fy))
                else:
                    if cur_run:
                        _emit_road_bridge_span(rid, cur_run, is_junc=is_junc)
                        cur_run = []
            if cur_run:
                _emit_road_bridge_span(rid, cur_run, is_junc=is_junc)

    # -------------------------------------------------------------------------
    # 3. Pedestrian / Cycle Footbridges (`highway=footway|pedestrian` + `bridge=yes`)
    # -------------------------------------------------------------------------
    emitted_footbridges: list[tuple[list[tuple[float, float, float]], float]] = []

    def _pt_to_polyline_dist_z(
        px: float,
        py: float,
        poly_3d: list[tuple[float, float, float]],
    ) -> tuple[float, float]:
        best_d2 = 1e18
        best_z = 0.0
        for ii in range(len(poly_3d) - 1):
            ax, ay, az = poly_3d[ii]
            bx, by, bz = poly_3d[ii + 1]
            abx, aby = bx - ax, by - ay
            ab2 = abx * abx + aby * aby
            t = 0.0 if ab2 < 1e-9 else max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / ab2))
            qx, qy = ax + t * abx, ay + t * aby
            d2 = (px - qx) * (px - qx) + (py - qy) * (py - qy)
            if d2 < best_d2:
                best_d2 = d2
                best_z = az + t * (bz - az)
        return math.sqrt(best_d2), best_z

    for wid, raw_pts, fw in foot_bridges:
        if len(raw_pts) < 2:
            continue
        cum = [0.0]
        for i in range(1, len(raw_pts)):
            cum.append(cum[-1] + math.hypot(raw_pts[i][0] - raw_pts[i - 1][0], raw_pts[i][1] - raw_pts[i - 1][1]))
        total_l = cum[-1]
        if total_l < 4.0:
            continue
        # Skip footbridges that are just sidewalk tags running directly on top of a road bridge
        mid_pt = raw_pts[len(raw_pts) // 2]
        if carla_map is not None and carla is not None:
            wp_chk = carla_map.get_waypoint(
                carla.Location(x=mid_pt[0], y=mid_pt[1], z=0.0),
                project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
            if wp_chk is not None and math.hypot(mid_pt[0] - wp_chk.transform.location.x, mid_pt[1] - wp_chk.transform.location.y) < 5.5:
                continue

        # Resample at ~1.0m for crisp bank-edge railing termination and clean trimming
        n_seg = max(6, int(math.ceil(total_l / 1.0)))
        fb_pts: list[tuple[float, float]] = []
        seg_i = 0
        for k in range(n_seg + 1):
            ts = total_l * (k / n_seg)
            while seg_i < len(raw_pts) - 2 and cum[seg_i + 1] < ts:
                seg_i += 1
            ds = max(cum[seg_i + 1] - cum[seg_i], 1e-6)
            t = max(0.0, min(1.0, (ts - cum[seg_i]) / ds))
            fb_pts.append((
                raw_pts[seg_i][0] + t * (raw_pts[seg_i + 1][0] - raw_pts[seg_i][0]),
                raw_pts[seg_i][1] + t * (raw_pts[seg_i + 1][1] - raw_pts[seg_i][1]),
            ))

        # Trim footbridge ends so landings NEVER intrude into a live driving/bike lane or overlap a sidewalk
        def _pt_on_driving_road(px: float, py: float, pad_m: float = 0.65) -> float | None:
            if carla_map is None or carla is None:
                return None
            loc = carla.Location(x=px, y=py, z=0.0)
            wp_exact = carla_map.get_waypoint(
                loc,
                project_to_road=False,
                lane_type=carla.LaneType.Driving | carla.LaneType.Biking | carla.LaneType.Shoulder,
            )
            if wp_exact is not None:
                return float(wp_exact.transform.location.z)
            wp_near = carla_map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
            if wp_near is not None:
                d_r = math.hypot(px - wp_near.transform.location.x, py - wp_near.transform.location.y)
                if d_r < (0.5 * float(wp_near.lane_width) + pad_m):
                    return float(wp_near.transform.location.z)
            return None

        def _pt_on_road_or_sidewalk(px: float, py: float) -> bool:
            if _pt_on_driving_road(px, py) is not None:
                return True
            if carla_map is not None and carla is not None:
                wp_sw = carla_map.get_waypoint(
                    carla.Location(x=px, y=py, z=0.0),
                    project_to_road=False,
                    lane_type=carla.LaneType.Sidewalk,
                )
                if wp_sw is not None:
                    return True
            return False

        while len(fb_pts) > 2 and _pt_on_road_or_sidewalk(fb_pts[0][0], fb_pts[0][1]):
            fb_pts.pop(0)
        while len(fb_pts) > 2 and _pt_on_road_or_sidewalk(fb_pts[-1][0], fb_pts[-1][1]):
            fb_pts.pop()
        if len(fb_pts) < 3:
            continue
        n_seg = len(fb_pts) - 1
        total_l = sum(
            math.hypot(fb_pts[i + 1][0] - fb_pts[i][0], fb_pts[i + 1][1] - fb_pts[i][1])
            for i in range(n_seg)
        )
        if total_l < 3.5:
            continue

        # Match footbridge landing heights cleanly to the bank/quay promenade level
        z_start = max(_ground_z(fb_pts[0][0], fb_pts[0][1]) + 0.08, water_z + 1.42)
        z_end = max(_ground_z(fb_pts[-1][0], fb_pts[-1][1]) + 0.08, water_z + 1.42)
        crosses_water = any(_in_any_water(p[0], p[1], margin=2.0) for p in fb_pts)
        # If any interior point crosses over a driving road, lift overpass arch for vehicle clearance
        overpass_road_zs = [
            rz for rz in (_pt_on_driving_road(p[0], p[1], pad_m=0.3) for p in fb_pts[1:-1])
            if rz is not None
        ]
        arch_h = config.footbridge_arch_m if crosses_water else 0.45
        if overpass_road_zs:
            req_z = max(overpass_road_zs) + 5.0
            mid_base = 0.5 * (z_start + z_end)
            arch_h = max(arch_h, req_z - mid_base)
        half_w = 0.5 * fw
        deck_t = 0.45

        fb_L: list[tuple[float, float, float]] = []
        fb_R: list[tuple[float, float, float]] = []
        fb_nL: list[tuple[float, float]] = []
        fb_nR: list[tuple[float, float]] = []
        fb_center_3d: list[tuple[float, float, float]] = []
        fb_needs_rail: list[bool] = []

        for k, (px, py) in enumerate(fb_pts):
            frac = k / n_seg
            z_k = (1.0 - frac) * z_start + frac * z_end + arch_h * (4.0 * frac * (1.0 - frac))
            p_prev = fb_pts[max(0, k - 1)]
            p_next = fb_pts[min(n_seg, k + 1)]
            dx, dy = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
            dlen = math.hypot(dx, dy)
            fx, fy = (dx / dlen, dy / dlen) if dlen > 1e-5 else (1.0, 0.0)
            rx, ry = -fy, fx
            lx, ly = fy, -fx
            fb_L.append((px + half_w * lx, py + half_w * ly, z_k))
            fb_R.append((px + half_w * rx, py + half_w * ry, z_k))
            fb_nL.append((lx, ly))
            fb_nR.append((rx, ry))
            fb_center_3d.append((px, py, z_k))
            # For water-crossing footbridges, start/stop guardrails strictly at the river quay edge
            # (+0.25m tie-in) so railings NEVER extend onto riverside promenades or sidewalks!
            if crosses_water:
                over_drop = _in_any_water(px, py, margin=0.25)
            else:
                over_drop = (z_k - _ground_z(px, py)) > 0.55
            fb_needs_rail.append(over_drop)

        emitted_footbridges.append((fb_center_3d, half_w))

        for k in range(n_seg):
            L0, L1 = fb_L[k], fb_L[k + 1]
            R0, R1 = fb_R[k], fb_R[k + 1]
            Lb0, Lb1 = (L0[0], L0[1], L0[2] - deck_t), (L1[0], L1[1], L1[2] - deck_t)
            Rb0, Rb1 = (R0[0], R0[1], R0[2] - deck_t), (R1[0], R1[1], R1[2] - deck_t)
            # Walkable top deck, underside soffit, left/right girders
            _append_oriented_quad(st_v, st_t, st_n, st_uv, L0, L1, R1, R0, (0.0, 0.0, 1.0), uv_scale=2.5)
            _append_oriented_quad(st_v, st_t, st_n, st_uv, Lb0, Rb0, Rb1, Lb1, (0.0, 0.0, -1.0), uv_scale=3.0)
            _append_oriented_quad(st_v, st_t, st_n, st_uv, Lb0, Lb1, L1, L0, (fb_nL[k][0], fb_nL[k][1], 0.0), uv_scale=2.5)
            _append_oriented_quad(st_v, st_t, st_n, st_uv, Rb0, Rb1, R1, R0, (fb_nR[k][0], fb_nR[k][1], 0.0), uv_scale=2.5)

        # Steel pedestrian railings along both sides (ONLY over water/elevated spans, stopping cleanly at quay edge!)
        for side_pts, side_norms in ((fb_L, fb_nL), (fb_R, fb_nR)):
            run_p: list[tuple[float, float, float]] = []
            run_n: list[tuple[float, float]] = []
            for k in range(n_seg + 1):
                if fb_needs_rail[k]:
                    run_p.append(side_pts[k])
                    run_n.append(side_norms[k])
                else:
                    if len(run_p) >= 2:
                        _emit_railing_run(rl_v, rl_t, rl_n, rl_uv, run_p, run_n, railing_h=1.08, plinth_h=0.05, post_spacing=2.0)
                    run_p.clear()
                    run_n.clear()
            if len(run_p) >= 2:
                _emit_railing_run(rl_v, rl_t, rl_n, rl_uv, run_p, run_n, railing_h=1.08, plinth_h=0.05, post_spacing=2.0)

        # Abutments & center pier if long (never place a pier inside a driving lane!)
        for k_p, thk in ((0, 1.4), (n_seg, 1.4)):
            mx = 0.5 * (fb_L[k_p][0] + fb_R[k_p][0])
            my = 0.5 * (fb_L[k_p][1] + fb_R[k_p][1])
            if _pt_on_driving_road(mx, my, pad_m=0.8) is not None:
                continue
            mz = fb_L[k_p][2] - deck_t
            fx, fy = -fb_nR[k_p][1], fb_nR[k_p][0]
            _append_box_prism(st_v, st_t, st_n, st_uv, mx, my, riverbed_z, mz + 0.1, fx, fy, 0.5 * thk, half_w * 0.9, uv_scale=3.0)
        if total_l >= 28.0:
            km = n_seg // 2
            mx = 0.5 * (fb_L[km][0] + fb_R[km][0])
            my = 0.5 * (fb_L[km][1] + fb_R[km][1])
            if _pt_on_driving_road(mx, my, pad_m=0.8) is None:
                mz = fb_L[km][2] - deck_t
                fx, fy = -fb_nR[km][1], fb_nR[km][0]
                _append_box_prism(st_v, st_t, st_n, st_uv, mx, my, riverbed_z, mz + 0.1, fx, fy, 0.6, half_w * 0.85, uv_scale=3.0)
        footbridges_count += 1

    # -------------------------------------------------------------------------
    # 4. River & Canal Quay Retaining Walls (`natural=water` perimeters)
    # -------------------------------------------------------------------------
    if has_elev and water_polys:
        cw = config.quay_coping_width_m
        ct = config.quay_coping_thick_m
        apron_w = config.quay_apron_width_m
        wall_bot_z = water_z - 1.6

        # Precompute bounding boxes of all footbridges & road bridges for fine quay resampling near crossings
        crossing_bboxes: list[tuple[float, float, float, float]] = []
        for fb_poly_3d, fb_hw in emitted_footbridges:
            xs_f = [p[0] for p in fb_poly_3d]
            ys_f = [p[1] for p in fb_poly_3d]
            pad_f = fb_hw + 14.0
            crossing_bboxes.append((min(xs_f) - pad_f, min(ys_f) - pad_f, max(xs_f) + pad_f, max(ys_f) + pad_f))
        for x0, y0, x1, y1, _dx, _dy, _l2, _ang in road_bridge_segs:
            crossing_bboxes.append((min(x0, x1) - 22.0, min(y0, y1) - 22.0, max(x0, x1) + 22.0, max(y0, y1) + 22.0))

        def _seg_near_crossing(p0: tuple[float, float], p1: tuple[float, float]) -> bool:
            sx0, sx1 = min(p0[0], p1[0]), max(p0[0], p1[0])
            sy0, sy1 = min(p0[1], p1[1]), max(p0[1], p1[1])
            for bx0, by0, bx1, by1 in crossing_bboxes:
                if sx1 >= bx0 and sx0 <= bx1 and sy1 >= by0 and sy0 <= by1:
                    return True
            return False

        def _hit_road_bridge_at(px: float, py: float, nx: float, ny: float) -> float | None:
            if not emitted_road_bridges:
                return None
            for rb_poly_3d, rb_hw in emitted_road_bridges:
                # Check quay edge & waterward side (covers bridge-to-junction bank seams without
                # ever falsely hitting parallel landward streets!)
                for pd in (0.0, 0.35, -0.5, -1.5):
                    dist, rz = _pt_to_polyline_dist_z(px + pd * nx, py + pd * ny, rb_poly_3d)
                    if dist <= rb_hw + 0.35:
                        return rz
            return None

        def _hit_footbridge_at(px: float, py: float, nx: float, ny: float) -> float | None:
            if not emitted_footbridges:
                return None
            for fb_poly_3d, fb_hw in emitted_footbridges:
                # Check quay edge and railing centerline (+0.25m landward) against footbridge width + post clearance
                for pd in (0.0, 0.25, -0.25):
                    dist, fz = _pt_to_polyline_dist_z(px + pd * nx, py + pd * ny, fb_poly_3d)
                    if dist <= fb_hw + 0.18:
                        return fz
            return None

        for poly in water_polys:
            m_p = len(poly)
            if m_p < 3:
                continue
            # Resample river edges at ~0.75m near any bridge/footbridge crossing (5.0m elsewhere)
            # so quay railings terminate crisply right at bridge openings!
            dense: list[tuple[float, float]] = []
            for i in range(m_p):
                p0 = poly[i]
                p1 = poly[(i + 1) % m_p]
                L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                if L < 0.3:
                    continue
                step_m = 0.75 if _seg_near_crossing(p0, p1) else 5.0
                n_s = max(1, int(math.ceil(L / step_m)))
                for k in range(n_s):
                    t = k / n_s
                    dense.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))

            n_d = len(dense)
            if n_d < 3:
                continue

            # Precompute landward outward unit normal & safe quay top height per vertex
            # (Remember poly is CCW, so outward/landward normal for edge (dx, dy) is (dy, -dx))
            v_norms: list[tuple[float, float]] = []
            v_ztop: list[float] = []
            v_has_road: list[bool] = []
            v_has_fb: list[bool] = []
            v_fb_z: list[float | None] = []
            for i in range(n_d):
                p_prev = dense[(i - 1) % n_d]
                p_curr = dense[i]
                p_next = dense[(i + 1) % n_d]
                d1x, d1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
                d2x, d2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
                l1 = math.hypot(d1x, d1y)
                l2 = math.hypot(d2x, d2y)
                n1 = (d1y / l1, -d1x / l1) if l1 > 1e-5 else (0.0, 0.0)
                n2 = (d2y / l2, -d2x / l2) if l2 > 1e-5 else (0.0, 0.0)
                nx, ny = n1[0] + n2[0], n1[1] + n2[1]
                nl = math.hypot(nx, ny)
                nx, ny = (nx / nl, ny / nl) if nl > 1e-5 else (n2 if l2 > 1e-5 else (1.0, 0.0))
                v_norms.append((nx, ny))

                # Sample real riverbank height 4m landward so quay wall aligns cleanly with bank
                z_bank = _ground_z(p_curr[0] + 4.0 * nx, p_curr[1] + 4.0 * ny)
                z_top = max(water_z + 1.35, min(water_z + 4.8, z_bank + 0.05))
                # Exact unprojected containment check: distinguish a bridge road actually crossing
                # OVER the quay edge (project_to_road=False) from a parallel riverside street running
                # along the bank! Parallel streets MUST keep their full stone quay wall + coping + apron!
                near_road = False
                if carla_map is not None and carla is not None:
                    q_road_mask = (
                        carla.LaneType.Driving
                        | carla.LaneType.Biking
                        | carla.LaneType.Shoulder
                        | carla.LaneType.Median
                        | carla.LaneType.Sidewalk
                    )
                    wp_hit = None
                    # Probe exact quay edge + strictly waterward (-0.5, -1.5, -3.0m over water)
                    # so crossing bridges (even across a 1-2m road/junction bank seam!) are always
                    # detected, while parallel landward riverside streets keep their full stone quay!
                    for probe_d in (0.0, 0.55, -0.5, -1.5, -3.0):
                        wp_c = carla_map.get_waypoint(
                            carla.Location(x=p_curr[0] + probe_d * nx, y=p_curr[1] + probe_d * ny, z=z_top),
                            project_to_road=False,
                            lane_type=q_road_mask,
                        )
                        if wp_c is not None:
                            # If probing waterward (> 0.6m into water), require road actually crosses
                            # at an angle or sits over water (never a parallel landward road!)
                            if probe_d < -0.6 and not _in_any_water(p_curr[0] + probe_d * nx, p_curr[1] + probe_d * ny):
                                continue
                            wp_hit = wp_c
                            break
                    if wp_hit is not None:
                        near_road = True
                        # Keep quay wall strictly beneath the crossing bridge soffit / road deck!
                        z_top = min(z_top, float(wp_hit.transform.location.z) - config.deck_depth_m - 0.05)

                rb_z = _hit_road_bridge_at(p_curr[0], p_curr[1], nx, ny)
                if rb_z is not None:
                    near_road = True
                    z_top = min(z_top, rb_z - config.deck_depth_m - 0.05)

                fb_z = _hit_footbridge_at(p_curr[0], p_curr[1], nx, ny)
                near_fb = fb_z is not None
                if fb_z is not None:
                    # Keep quay wall cleanly beneath footbridge deck without Z-fighting
                    z_top = min(z_top, fb_z - 0.08)

                v_ztop.append(z_top)
                v_has_road.append(near_road)
                v_has_fb.append(near_fb)
                v_fb_z.append(fb_z)

            # Emit quay wall quads + granite coping + landward embankment apron + riverside railing
            q_rail_pts: list[tuple[float, float, float]] = []
            q_rail_norms: list[tuple[float, float]] = []

            def _flush_q_rail() -> None:
                if len(q_rail_pts) >= 2:
                    _emit_railing_run(
                        rl_v, rl_t, rl_n, rl_uv,
                        q_rail_pts, q_rail_norms,
                        railing_h=1.02,
                        plinth_h=0.0,
                        post_spacing=config.quay_railing_spacing_m,
                        emit_lower_rail=False,
                    )
                q_rail_pts.clear()
                q_rail_norms.clear()

            for i in range(n_d):
                j = (i + 1) % n_d
                p0, p1 = dense[i], dense[j]
                seg_l = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                if seg_l < 0.2:
                    _flush_q_rail()
                    continue
                # Skip shared internal seams between adjacent OSM water polygons (water on BOTH sides!)
                mid_x, mid_y = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
                enx = (p1[1] - p0[1]) / seg_l
                eny = -(p1[0] - p0[0]) / seg_l
                if _in_any_water(mid_x + 2.5 * enx, mid_y + 2.5 * eny):
                    _flush_q_rail()
                    continue

                quay_walls_len_m += seg_l
                n0, n1 = v_norms[i], v_norms[j]
                zt0, zt1 = v_ztop[i], v_ztop[j]
                is_road_crossing = v_has_road[i] or v_has_road[j]
                is_fb_crossing = v_has_fb[i] or v_has_fb[j]

                # 1) Vertical water-facing dressed granite wall (facing inward = waterward = (-enx, -eny))
                w_b0 = (p0[0], p0[1], wall_bot_z)
                w_b1 = (p1[0], p1[1], wall_bot_z)
                w_t0 = (p0[0], p0[1], zt0)
                w_t1 = (p1[0], p1[1], zt1)
                _append_oriented_quad(st_v, st_t, st_n, st_uv, w_b0, w_b1, w_t1, w_t0, (-enx, -eny, 0.0), uv_scale=3.0)

                # 2) Overhanging granite coping stone (skip directly beneath crossing roads/bridges & footbridges!)
                if not is_road_crossing and not is_fb_crossing:
                    c_w0 = (p0[0] - 0.10 * n0[0], p0[1] - 0.10 * n0[1], zt0)
                    c_w1 = (p1[0] - 0.10 * n1[0], p1[1] - 0.10 * n1[1], zt1)
                    c_l0 = (p0[0] + cw * n0[0], p0[1] + cw * n0[1], zt0)
                    c_l1 = (p1[0] + cw * n1[0], p1[1] + cw * n1[1], zt1)
                    c_w0_hi = (c_w0[0], c_w0[1], zt0 + ct)
                    c_w1_hi = (c_w1[0], c_w1[1], zt1 + ct)
                    c_l0_hi = (c_l0[0], c_l0[1], zt0 + ct)
                    c_l1_hi = (c_l1[0], c_l1[1], zt1 + ct)
                    _append_oriented_quad(st_v, st_t, st_n, st_uv, c_w0, c_w1, c_w1_hi, c_w0_hi, (-enx, -eny, 0.0), uv_scale=2.0)
                    _append_oriented_quad(st_v, st_t, st_n, st_uv, c_w0_hi, c_w1_hi, c_l1_hi, c_l0_hi, (0.0, 0.0, 1.0), uv_scale=2.5)
                    _append_oriented_quad(st_v, st_t, st_n, st_uv, c_l0, c_l1, c_l1_hi, c_l0_hi, (enx, eny, 0.0), uv_scale=2.0)

                # 3) Landward stone embankment apron bridging smoothly to ground subbase (sealing the 2.5m river edge!)
                if not is_road_crossing:
                    a_in0 = (p0[0] + cw * n0[0], p0[1] + cw * n0[1], zt0)
                    a_in1 = (p1[0] + cw * n1[0], p1[1] + cw * n1[1], zt1)
                    ax0, ay0 = p0[0] + (cw + apron_w) * n0[0], p0[1] + (cw + apron_w) * n0[1]
                    ax1, ay1 = p1[0] + (cw + apron_w) * n1[0], p1[1] + (cw + apron_w) * n1[1]
                    az0 = min(zt0, _ground_z(ax0, ay0) - 0.06)
                    az1 = min(zt1, _ground_z(ax1, ay1) - 0.06)
                    # If apron outer edge reaches under a parallel riverside road/sidewalk, keep it cleanly below road surface!
                    if carla_map is not None and carla is not None:
                        for idx_a, (apx, apy) in enumerate(((ax0, ay0), (ax1, ay1))):
                            wp_ap = carla_map.get_waypoint(
                                carla.Location(x=apx, y=apy, z=az0 if idx_a == 0 else az1),
                                project_to_road=False,
                                lane_type=carla.LaneType.Any,
                            )
                            if wp_ap is not None:
                                z_cap = float(wp_ap.transform.location.z) - 0.10
                                if idx_a == 0:
                                    az0 = min(az0, z_cap)
                                else:
                                    az1 = min(az1, z_cap)
                    _append_oriented_quad(
                        st_v, st_t, st_n, st_uv,
                        a_in0, a_in1, (ax1, ay1, az1), (ax0, ay0, az0),
                        (0.0, 0.0, 1.0), uv_scale=3.0,
                    )

                    # Riverside safety railing along embankment coping (cut cleanly at BOTH road bridges & footbridges!)
                    if not is_fb_crossing and zt0 >= water_z + 1.3 and zt1 >= water_z + 1.3:
                        rp0 = (p0[0] + 0.25 * n0[0], p0[1] + 0.25 * n0[1], zt0 + ct)
                        rp1 = (p1[0] + 0.25 * n1[0], p1[1] + 0.25 * n1[1], zt1 + ct)
                        if not q_rail_pts:
                            q_rail_pts.append(rp0)
                            q_rail_norms.append((-n0[0], -n0[1]))
                        q_rail_pts.append(rp1)
                        q_rail_norms.append((-n1[0], -n1[1]))
                    else:
                        _flush_q_rail()
                else:
                    _flush_q_rail()
            _flush_q_rail()

    # -------------------------------------------------------------------------
    # 5. Package Layers & Material Parameters
    # -------------------------------------------------------------------------
    layers: dict[str, dict[str, Any]] = {}
    if st_v:
        granite_src = _find_granite_texture()
        mat_preset = "sidewalk_concrete"
        mat_params: dict[str, Any] | None = None
        if granite_src is not None and textures_dir is not None:
            textures_dir.mkdir(parents=True, exist_ok=True)
            dst_tex = textures_dir / "bridge_granite_masonry.png"
            shutil.copy2(granite_src, dst_tex)
            mat_preset = "custom_pbr"
            mat_params = {
                "albedo_texture_path": str(dst_tex.resolve()),
                "base_color": [255, 255, 255],
                "roughness": 0.85,
                "metallic": 0.03,
            }
        layers["structure"] = {
            "name": "OSM_Bridges_Structure",
            "mesh_file": "Meshes/osm_bridges_structure.cmesh",
            "vertices": st_v,
            "triangles": st_t,
            "normals": st_n,
            "uvs": st_uv,
            "material_preset": mat_preset,
            "semantic_label": "Bridge",
            "enable_collision": True,
        }
        if mat_params is not None:
            layers["structure"]["material_params"] = mat_params

    if rl_v:
        rail_mat_params: dict[str, Any] = {
            "base_color": [96, 100, 108],
            "roughness": 0.36,
            "metallic": 0.85,
        }
        here = Path(__file__).resolve().parent
        for steel_cand in (
            here / "assets" / "facades" / "rail_steel_metal.png",
            here.parent.parent / "Util" / "MapBuilder" / "assets" / "facades" / "rail_steel_metal.png",
        ):
            if steel_cand.exists() and textures_dir is not None:
                textures_dir.mkdir(parents=True, exist_ok=True)
                dst_s = textures_dir / "rail_steel_metal.png"
                shutil.copy2(steel_cand, dst_s)
                rail_mat_params["albedo_texture_path"] = str(dst_s.resolve())
                break
        layers["railings"] = {
            "name": "OSM_Bridges_Railings",
            "mesh_file": "Meshes/osm_bridges_railings.cmesh",
            "vertices": rl_v,
            "triangles": rl_t,
            "normals": rl_n,
            "uvs": rl_uv,
            "material_preset": "fence_metal",
            "material_params": rail_mat_params,
            "semantic_label": "GuardRail",
            "enable_collision": True,
        }

    layers["metrics"] = {
        "road_bridge_spans": road_bridge_spans_count,
        "piers_and_abutments": piers_count,
        "footbridges": footbridges_count,
        "quay_walls_length_m": round(quay_walls_len_m, 1),
        "structure_verts": len(st_v),
        "structure_tris": len(st_t),
        "railings_verts": len(rl_v),
        "railings_tris": len(rl_t),
    }
    return layers
