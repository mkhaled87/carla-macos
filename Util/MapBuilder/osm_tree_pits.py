#!/usr/bin/env python3
"""
Procedural Granite Sidewalk Tree Pits (Baumscheiben) & Short 3D Grass Engine.

Generates 100% procedural (zero native Unreal static-mesh dependencies) rectangular
grey cut-granite stone containers around street trees standing on paved sidewalks:
  1. OSM_Tree_Pits_Border : Road-aligned rectangular beveled granite stone frames
                            matching the sidewalk granite curbstone PBR texture
                            (`Textures/curb_granite.png` + normal map).
  2. OSM_Tree_Pits_Soil   : Slightly mounded organic dark loam + mossy clover soil
                            bed recessed inside each stone frame.
  3. OSM_Tree_Pits_Grass  : Procedural 3D short arched grass blade tufts (~6-13 cm)
                            growing naturally out of the soil bed around the trunk.

Design guarantees:
  - Strictly sidewalk/pavement trees only (trees inside OSM parks/grass/lawns are skipped).
  - Road-aligned orientation matching the nearest driving lane yaw.
  - Per-side dynamic clearance clamping so pits never clip into roadways, curbstones,
    cycleways, or adjacent building facades.
  - UE left-handed CW winding checked against every target normal (zero inverted faces).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageFilter

try:
    import carla
except ImportError:
    carla = None  # type: ignore[assignment]

try:
    from Util.MapBuilder.cmesh import write_cmesh_file
    from Util.MapBuilder.osm_curbs import (
        GRANITE_CURB_MATERIAL_PARAMS,
        generate_granite_curb_textures,
    )
    from Util.MapBuilder.osm_terrain import point_in_polygon_2d
except ImportError:
    from cmesh import write_cmesh_file  # type: ignore
    from osm_curbs import (  # type: ignore
        GRANITE_CURB_MATERIAL_PARAMS,
        generate_granite_curb_textures,
    )
    from osm_terrain import point_in_polygon_2d  # type: ignore


@dataclass
class TreePitConfig:
    enabled: bool = True
    half_length_m: float = 1.05        # 2.10 m total along curb (generous around mature oak root flares)
    half_width_m: float = 0.78         # 1.56 m total across sidewalk
    min_half_width_m: float = 0.34     # Clamped minimum per side on narrow sidewalks
    wall_thickness_m: float = 0.11     # 11 cm granite border stone width
    border_height_m: float = 0.11      # 11 cm raised granite frame above paving
    chamfer_m: float = 0.016           # 1.6 cm beveled outer top edge
    submerge_depth_m: float = 0.05     # 5 cm submerged skirt on sloped sidewalks
    soil_edge_height_m: float = 0.068  # Recessed soil rim height (+6.8 cm above paving)
    soil_center_height_m: float = 0.088  # Slight organic mound around trunk root flare
    grass_tufts_per_pit: int = 38      # Lush short grass coverage filling the granite container (compact vertex budget)
    grass_blades_per_tuft: int = 4     # Criss-crossed tapered blades per tuft
    grass_height_min_m: float = 0.075  # 7.5 cm minimum blade height
    grass_height_max_m: float = 0.155  # 15.5 cm maximum blade height
    trunk_clear_radius_m: float = 0.36 # Keep grass outside mature oak root flare
    road_clearance_m: float = 0.22     # Minimum clearance behind road/curb face
    building_clearance_m: float = 0.12 # Minimum clearance from building walls


# =============================================================================
# Procedural PBR Textures (Soil Bed + Short Grass Blades)
# =============================================================================

def generate_tree_pit_textures(textures_dir: Path | str) -> dict[str, dict[str, Any]]:
    """
    Generates all procedural PBR textures needed for granite tree pits into `textures_dir`:
      - curb_granite.png / curb_granite_normal.png (shared with sidewalk curbstones)
      - tree_pit_soil.png / tree_pit_soil_normal.png (dark loam + patchy moss/clover)
      - tree_pit_grass.png (vertical root-to-tip sunlit grass blade gradient)
    Returns material_params dictionaries with bundle-relative texture paths.
    """
    tdir = Path(textures_dir)
    tdir.mkdir(parents=True, exist_ok=True)

    # 1. Ensure shared cut-granite curbstone textures exist
    curb_alb = tdir / "curb_granite.png"
    curb_nrm = tdir / "curb_granite_normal.png"
    if not curb_alb.is_file() or not curb_nrm.is_file():
        generate_granite_curb_textures(curb_alb, curb_nrm)

    # 2. Dark organic soil + mossy short-grass underlayer (512x512 tileable)
    soil_alb = tdir / "tree_pit_soil.png"
    soil_nrm = tdir / "tree_pit_soil_normal.png"
    rng = np.random.default_rng(1337)
    W = H = 512

    def _tile_noise(sx: int, sy: int, amp: float) -> np.ndarray:
        g = rng.normal(0.0, amp, (sy, sx)).astype(np.float32)
        im = Image.fromarray(np.clip(g * 0.5 + 128.0, 0, 255).astype(np.uint8))
        im = im.resize((W, H), Image.Resampling.BICUBIC)
        return (np.asarray(im, dtype=np.float32) - 128.0) * 2.0

    # Rich dark humic soil base
    loam_n = _tile_noise(12, 12, 14.0) + _tile_noise(48, 48, 10.0) + rng.normal(0.0, 9.0, (H, W))
    sr = np.clip(64.0 + loam_n * 0.75, 22, 118)
    sg = np.clip(54.0 + loam_n * 0.68, 18, 105)
    sb = np.clip(40.0 + loam_n * 0.55, 14, 82)

    # Patchy short moss / turf cover blended across ~60% of the soil bed
    # Lush short urban grass/turf carpet blended across ~80% of the soil bed with dark loam showing through
    moss_mask = _tile_noise(10, 10, 0.50) + _tile_noise(32, 32, 0.28) + 0.58
    moss_w = np.clip(moss_mask, 0.0, 1.0)
    grass_var = _tile_noise(40, 40, 14.0) + rng.normal(0.0, 10.0, (H, W))
    gr = np.clip(62.0 + grass_var * 0.72, 28, 125)
    gg = np.clip(112.0 + grass_var * 0.95, 58, 178)
    gb = np.clip(42.0 + grass_var * 0.50, 18, 90)

    soil_r = np.clip(sr * (1.0 - moss_w) + gr * moss_w, 18, 165).astype(np.uint8)
    soil_g = np.clip(sg * (1.0 - moss_w) + gg * moss_w, 22, 195).astype(np.uint8)
    soil_b = np.clip(sb * (1.0 - moss_w) + gb * moss_w, 14, 120).astype(np.uint8)
    Image.fromarray(np.stack([soil_r, soil_g, soil_b], axis=-1)).save(soil_alb)

    # Soil clod normal map
    hf = np.clip(128.0 + loam_n * 1.4 + moss_w * 18.0, 0, 255).astype(np.uint8)
    hf_blur = np.asarray(Image.fromarray(hf).filter(ImageFilter.GaussianBlur(radius=0.9)), dtype=np.float32)
    gx = (np.roll(hf_blur, -1, axis=1) - np.roll(hf_blur, 1, axis=1)) * 0.85
    gy = (np.roll(hf_blur, -1, axis=0) - np.roll(hf_blur, 1, axis=0)) * 0.85
    gz = np.full_like(hf_blur, 22.0)
    nlen = np.sqrt(gx * gx + gy * gy + gz * gz)
    soil_norm = np.stack([
        (-gx / nlen * 0.5 + 0.5) * 255.0,
        (-gy / nlen * 0.5 + 0.5) * 255.0,
        (gz / nlen * 0.5 + 0.5) * 255.0,
    ], axis=-1).clip(0, 255).astype(np.uint8)
    Image.fromarray(soil_norm).save(soil_nrm)

    # 3. Natural grass blade vertical gradient texture (256x256: v=0 root -> v=1 tip)
    grass_alb = tdir / "tree_pit_grass.png"
    gw = gh = 256
    # In UE/PIL ImportFileAsTexture2D: UV v=0 maps to image top (row 0), v=1 maps to bottom (row H-1).
    # Our grass blades put v=0 at base and v=1 at tip, so row 0 = darker base, row H-1 = sunlit tip!
    t_tip = np.linspace(0.0, 1.0, gh, dtype=np.float32)[:, None]
    veins = rng.normal(0.0, 7.0, (1, gw)).astype(np.float32)
    veins = np.repeat(veins, gh, axis=0) + rng.normal(0.0, 4.5, (gh, gw)).astype(np.float32)

    br = np.clip(46.0 + 52.0 * t_tip + veins * 0.7, 25, 148).astype(np.uint8)
    bg = np.clip(88.0 + 78.0 * t_tip + veins * 0.95, 52, 202).astype(np.uint8)
    bb = np.clip(28.0 + 26.0 * t_tip + veins * 0.45, 14, 88).astype(np.uint8)
    Image.fromarray(np.stack([br, bg, bb], axis=-1)).save(grass_alb)

    return {
        "border": dict(GRANITE_CURB_MATERIAL_PARAMS),
        "soil": {
            "albedo_texture_path": "Textures/tree_pit_soil.png",
            "normal_texture_path": "Textures/tree_pit_soil_normal.png",
            "base_color": [215, 225, 205],
            "roughness": 0.94,
            "metallic": 0.0,
            "specular": 0.18,
        },
        "grass": {
            "albedo_texture_path": "Textures/tree_pit_grass.png",
            "base_color": [215, 235, 195],
            "roughness": 0.80,
            "metallic": 0.0,
            "specular": 0.25,
        },
    }


# =============================================================================
# Geometry Helpers (UE Left-Handed CW Winding)
# =============================================================================

def _append_oriented_quad(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    norms: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    q0: tuple[float, float, float],
    q1: tuple[float, float, float],
    q2: tuple[float, float, float],
    q3: tuple[float, float, float],
    norm: tuple[float, float, float],
    uv_list: Sequence[tuple[float, float]],
) -> None:
    b = len(verts)
    verts.extend([q0, q1, q2, q3])
    norms.extend([norm] * 4)
    uvs.extend(uv_list)
    e1x, e1y, e1z = q2[0] - q0[0], q2[1] - q0[1], q2[2] - q0[2]
    e2x, e2y, e2z = q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]
    fx = e1y * e2z - e1z * e2y
    fy = e1z * e2x - e1x * e2z
    fz = e1x * e2y - e1y * e2x
    if (fx * norm[0] + fy * norm[1] + fz * norm[2]) >= 0.0:
        tris.append((b, b + 1, b + 2))
        tris.append((b, b + 2, b + 3))
    else:
        tris.append((b, b + 2, b + 1))
        tris.append((b, b + 3, b + 2))


def _append_oriented_tri(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    norms: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    norm: tuple[float, float, float],
    uv_list: Sequence[tuple[float, float]],
) -> None:
    b = len(verts)
    verts.extend([p0, p1, p2])
    norms.extend([norm] * 3)
    uvs.extend(uv_list)
    e1x, e1y, e1z = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    e2x, e2y, e2z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    fx = e1y * e2z - e1z * e2y
    fy = e1z * e2x - e1x * e2z
    fz = e1x * e2y - e1y * e2x
    if (fx * norm[0] + fy * norm[1] + fz * norm[2]) >= 0.0:
        tris.append((b, b + 1, b + 2))
    else:
        tris.append((b, b + 2, b + 1))


def _append_double_sided_quad(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    norms: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    q0: tuple[float, float, float],
    q1: tuple[float, float, float],
    q2: tuple[float, float, float],
    q3: tuple[float, float, float],
    norm: tuple[float, float, float],
    uv_list: Sequence[tuple[float, float]],
) -> None:
    _append_oriented_quad(verts, tris, norms, uvs, q0, q1, q2, q3, norm, uv_list)
    neg_n = (-norm[0], -norm[1], -norm[2])
    _append_oriented_quad(verts, tris, norms, uvs, q0, q3, q2, q1, neg_n, [uv_list[0], uv_list[3], uv_list[2], uv_list[1]])


def _append_double_sided_tri(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    norms: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    norm: tuple[float, float, float],
    uv_list: Sequence[tuple[float, float]],
) -> None:
    _append_oriented_tri(verts, tris, norms, uvs, p0, p1, p2, norm, uv_list)
    neg_n = (-norm[0], -norm[1], -norm[2])
    _append_oriented_tri(verts, tris, norms, uvs, p0, p2, p1, neg_n, [uv_list[0], uv_list[2], uv_list[1]])


# =============================================================================
# Main Procedural Sidewalk Tree Pit Builder
# =============================================================================

def generate_sidewalk_tree_pits(
    tree_locations: Sequence[tuple[float, float, float]],
    carla_map: Any = None,
    grass_polygons: Sequence[Sequence[tuple[float, float]]] | None = None,
    building_polygons: Sequence[Sequence[tuple[float, float]]] | None = None,
    textures_dir: Path | str | None = None,
    output_dir: Path | str | None = None,
    config: TreePitConfig | None = None,
) -> dict[str, Any]:
    """
    Generates batched 3D granite tree-pit borders, recessed soil beds, and procedural
    short 3D grass blades around all sidewalk/paved street trees.

    Parameters
    ----------
    tree_locations : sequence of (x, y, z)
        Final post-filtered, elevation-snapped world coordinates of trees.
    carla_map : carla.Map | None
        Used to align each pit parallel to the nearest road and clamp away from curbs/lanes.
    grass_polygons : sequence of 2D polygons
        OSM park/grass/forest polygons; trees inside these are skipped (already on natural grass).
    building_polygons : sequence of 2D polygons
        Ground-level building footprints; pit widths clamp away from building walls.
    textures_dir : Path | str | None
        Directory where PBR textures are generated (typically `bundle_dir / "Textures"`).
    output_dir : Path | str | None
        Directory where `.cmesh` files are written (typically `bundle_dir / "Meshes"`).
    """
    cfg = config or TreePitConfig()
    if not cfg.enabled or not tree_locations:
        return {"layers": [], "metrics": {"pits_generated": 0}}

    mat_params = (
        generate_tree_pit_textures(textures_dir)
        if textures_dir is not None
        else {
            "border": dict(GRANITE_CURB_MATERIAL_PARAMS),
            "soil": {"albedo_texture_path": "Textures/tree_pit_soil.png", "roughness": 0.96, "metallic": 0.0},
            "grass": {"albedo_texture_path": "Textures/tree_pit_grass.png", "roughness": 0.84, "metallic": 0.0},
        }
    )

    # Spatial bbox pre-filter for building & grass polygons
    def _poly_bboxes(polys: Sequence[Sequence[tuple[float, float]]] | None):
        out = []
        if not polys:
            return out
        for poly in polys:
            if len(poly) < 3:
                continue
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            out.append((min(xs), max(xs), min(ys), max(ys), poly))
        return out

    grass_bbs = _poly_bboxes(grass_polygons)
    bldg_bbs = _poly_bboxes(building_polygons)

    def _in_any(px: float, py: float, bbs: list[Any], pad: float = 0.0) -> bool:
        for min_x, max_x, min_y, max_y, poly in bbs:
            if (min_x - pad) <= px <= (max_x + pad) and (min_y - pad) <= py <= (max_y + pad):
                if pad <= 0.0:
                    if point_in_polygon_2d((px, py), poly):
                        return True
                else:
                    if point_in_polygon_2d((px, py), poly):
                        return True
                    # Quick edge proximity check against building perimeter
                    n_p = len(poly)
                    p2 = pad * pad
                    for k in range(n_p):
                        ax, ay = poly[k]
                        bx, by = poly[(k + 1) % n_p]
                        dx, dy = bx - ax, by - ay
                        l2 = dx * dx + dy * dy
                        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2)) if l2 > 1e-9 else 0.0
                        if (px - (ax + t * dx)) ** 2 + (py - (ay + t * dy)) ** 2 <= p2:
                            return True
        return False

    roadway_mask = None
    if carla is not None:
        roadway_mask = (
            carla.LaneType.Driving
            | carla.LaneType.Biking
            | carla.LaneType.Shoulder
            | carla.LaneType.Parking
            | carla.LaneType.Restricted
            | carla.LaneType.Bidirectional
            | carla.LaneType.Stop
        )

    def _hits_roadway(px: float, py: float) -> bool:
        if carla_map is None or roadway_mask is None:
            return False
        if carla_map.get_waypoint(carla.Location(x=px, y=py, z=0.0), project_to_road=False, lane_type=roadway_mask) is not None:
            return True
        if cfg.road_clearance_m > 0.0:
            r = cfg.road_clearance_m
            for dx, dy in ((r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)):
                if carla_map.get_waypoint(
                    carla.Location(x=px + dx, y=py + dy, z=0.0),
                    project_to_road=False,
                    lane_type=roadway_mask,
                ) is not None:
                    return True
        return False

    border_verts: list[tuple[float, float, float]] = []
    border_tris: list[tuple[int, int, int]] = []
    border_norms: list[tuple[float, float, float]] = []
    border_uvs: list[tuple[float, float]] = []

    soil_verts: list[tuple[float, float, float]] = []
    soil_tris: list[tuple[int, int, int]] = []
    soil_norms: list[tuple[float, float, float]] = []
    soil_uvs: list[tuple[float, float]] = []

    grass_verts: list[tuple[float, float, float]] = []
    grass_tris: list[tuple[int, int, int]] = []
    grass_norms: list[tuple[float, float, float]] = []
    grass_uvs: list[tuple[float, float]] = []

    pits_generated = 0
    skipped_park = 0
    skipped_unpaved = 0
    skipped_narrow = 0

    for idx, (tx_c, ty_c, tz_c) in enumerate(tree_locations):
        # 1. Skip trees standing on natural park / lawn grass
        if grass_bbs and _in_any(tx_c, ty_c, grass_bbs, pad=0.0):
            skipped_park += 1
            continue

        # 2. Determine road-aligned frame & verify tree is on a paved sidewalk / apron
        ux, uy = 1.0, 0.0  # along road
        vx, vy = 0.0, 1.0  # across sidewalk
        if carla_map is not None:
            wp_sw = carla_map.get_waypoint(
                carla.Location(x=tx_c, y=ty_c, z=0.0),
                project_to_road=False,
                lane_type=carla.LaneType.Sidewalk,
            )
            wp_ref = wp_sw
            if wp_ref is None:
                wp_near = carla_map.get_waypoint(
                    carla.Location(x=tx_c, y=ty_c, z=0.0),
                    project_to_road=True,
                    lane_type=carla.LaneType.Sidewalk,
                )
                if wp_near is None:
                    wp_near = carla_map.get_waypoint(
                        carla.Location(x=tx_c, y=ty_c, z=0.0),
                        project_to_road=True,
                        lane_type=carla.LaneType.Driving,
                    )
                if wp_near is None:
                    skipped_unpaved += 1
                    continue
                d_near = math.hypot(tx_c - wp_near.transform.location.x, ty_c - wp_near.transform.location.y)
                # Sidewalk promenade aprons sit within ~7.5 m of the road/sidewalk edge
                if d_near > 7.5:
                    skipped_unpaved += 1
                    continue
                wp_ref = wp_near
                # Ensure pit sits flush on promenade apron deck even if tree snapped to road Z
                if wp_near.lane_type == carla.LaneType.Sidewalk:
                    sw_z = float(wp_near.transform.location.z) + 0.152
                    if abs(sw_z - tz_c) <= 0.25 and sw_z > tz_c:
                        tz_c = sw_z

            fwd = wp_ref.transform.get_forward_vector()
            flen = math.hypot(fwd.x, fwd.y)
            if flen > 1e-6:
                ux, uy = fwd.x / flen, fwd.y / flen
                vx, vy = -uy, ux

        # 3. Clamp half-extents per side so pit never intrudes into roadway/curb or building walls
        def _clamp_extent(dir_x: float, dir_y: float, nom: float, min_ext: float, ortho_x: float, ortho_y: float, ortho_span: float) -> float:
            best = 0.0
            for step in (1.0, 0.85, 0.72, 0.60):
                cand = nom * step
                if cand < min_ext:
                    continue
                ok = True
                for s_o in (-ortho_span * 0.75, 0.0, ortho_span * 0.75):
                    px = tx_c + cand * dir_x + s_o * ortho_x
                    py = ty_c + cand * dir_y + s_o * ortho_y
                    if _hits_roadway(px, py) or (bldg_bbs and _in_any(px, py, bldg_bbs, pad=cfg.building_clearance_m)):
                        ok = False
                        break
                if ok:
                    best = cand
                    break
            return best

        w_pos = _clamp_extent(vx, vy, cfg.half_width_m, cfg.min_half_width_m, ux, uy, cfg.half_length_m)
        w_neg = _clamp_extent(-vx, -vy, cfg.half_width_m, cfg.min_half_width_m, ux, uy, cfg.half_length_m)
        l_pos = _clamp_extent(ux, uy, cfg.half_length_m, 0.45, vx, vy, max(w_pos, w_neg))
        l_neg = _clamp_extent(-ux, -uy, cfg.half_length_m, 0.45, vx, vy, max(w_pos, w_neg))

        if (w_pos + w_neg) < 0.74 or (l_pos + l_neg) < 0.90:
            skipped_narrow += 1
            continue

        wt = cfg.wall_thickness_m
        ch = min(cfg.chamfer_m, wt * 0.30)
        z_bot = tz_c - cfg.submerge_depth_m
        z_top = tz_c + cfg.border_height_m
        z_ch = z_top - ch
        z_soil_e = tz_c + cfg.soil_edge_height_m
        z_soil_c = tz_c + cfg.soil_center_height_m

        def _pt(lu: float, lv: float, lz: float) -> tuple[float, float, float]:
            return (tx_c + lu * ux + lv * vx, ty_c + lu * uy + lv * vy, lz)

        # ---------------------------------------------------------------------
        # A. Granite Border Container (4 mitered stone sides, beveled outer rim)
        # ---------------------------------------------------------------------
        # Outer rectangle corners (CCW in local (u, v) frame)
        # 0: (-l_neg, -w_neg), 1: (+l_pos, -w_neg), 2: (+l_pos, +w_pos), 3: (-l_neg, +w_pos)
        o_uv = [(-l_neg, -w_neg), (l_pos, -w_neg), (l_pos, w_pos), (-l_neg, w_pos)]
        # Outer bevel top corners (inset by ch)
        oc_uv = [
            (-l_neg + ch, -w_neg + ch),
            (l_pos - ch, -w_neg + ch),
            (l_pos - ch, w_pos - ch),
            (-l_neg + ch, w_pos - ch),
        ]
        # Inner cavity corners (inset by wt)
        i_uv = [
            (-l_neg + wt, -w_neg + wt),
            (l_pos - wt, -w_neg + wt),
            (l_pos - wt, w_pos - wt),
            (-l_neg + wt, w_pos - wt),
        ]
        # Outward normals for the 4 sides:
        # side 0 (0->1, v=-w_neg): -v ; side 1 (1->2, u=+l_pos): +u
        # side 2 (2->3, v=+w_pos): +v ; side 3 (3->0, u=-l_neg): -u
        side_out_norms = [(-vx, -vy, 0.0), (ux, uy, 0.0), (vx, vy, 0.0), (-ux, -uy, 0.0)]

        u_acc = 0.0
        for s_i in range(4):
            s_n = (s_i + 1) % 4
            onx, ony, _ = side_out_norms[s_i]
            inx, iny = -onx, -ony
            seg_len = math.hypot(o_uv[s_n][0] - o_uv[s_i][0], o_uv[s_n][1] - o_uv[s_i][1])
            u0 = u_acc * 0.5
            u1 = (u_acc + seg_len) * 0.5
            u_acc += seg_len

            ob0 = _pt(o_uv[s_i][0], o_uv[s_i][1], z_bot)
            ob1 = _pt(o_uv[s_n][0], o_uv[s_n][1], z_bot)
            om0 = _pt(o_uv[s_i][0], o_uv[s_i][1], z_ch)
            om1 = _pt(o_uv[s_n][0], o_uv[s_n][1], z_ch)
            ot0 = _pt(oc_uv[s_i][0], oc_uv[s_i][1], z_top)
            ot1 = _pt(oc_uv[s_n][0], oc_uv[s_n][1], z_top)
            it0 = _pt(i_uv[s_i][0], i_uv[s_i][1], z_top)
            it1 = _pt(i_uv[s_n][0], i_uv[s_n][1], z_top)
            ib0 = _pt(i_uv[s_i][0], i_uv[s_i][1], z_soil_e - 0.015)
            ib1 = _pt(i_uv[s_n][0], i_uv[s_n][1], z_soil_e - 0.015)

            # 1. Outer vertical stone face
            _append_oriented_quad(
                border_verts, border_tris, border_norms, border_uvs,
                ob0, ob1, om1, om0,
                (onx, ony, 0.0),
                [(u0, 0.0), (u1, 0.0), (u1, 0.45), (u0, 0.45)],
            )
            # 2. Outer 45-degree chamfer bevel
            cham_n = (onx * 0.7071, ony * 0.7071, 0.7071)
            _append_oriented_quad(
                border_verts, border_tris, border_norms, border_uvs,
                om0, om1, ot1, ot0,
                cham_n,
                [(u0, 0.45), (u1, 0.45), (u1, 0.55), (u0, 0.55)],
            )
            # 3. Horizontal stone top face
            _append_oriented_quad(
                border_verts, border_tris, border_norms, border_uvs,
                ot0, ot1, it1, it0,
                (0.0, 0.0, 1.0),
                [(u0, 0.0), (u1, 0.0), (u1, 0.45), (u0, 0.45)],
            )
            # 4. Inner vertical lip dropping into soil bed
            _append_oriented_quad(
                border_verts, border_tris, border_norms, border_uvs,
                it0, it1, ib1, ib0,
                (inx, iny, 0.0),
                [(u0, 0.45), (u1, 0.45), (u1, 0.75), (u0, 0.75)],
            )

        # ---------------------------------------------------------------------
        # B. Recessed Organic Soil & Moss Bed (4-triangle gently mounded fan)
        # ---------------------------------------------------------------------
        # Slightly overlap under the granite inner lip (+0.01 m) so no gap ever shows
        si_uv = [
            (-l_neg + wt - 0.01, -w_neg + wt - 0.01),
            (l_pos - wt + 0.01, -w_neg + wt - 0.01),
            (l_pos - wt + 0.01, w_pos - wt + 0.01),
            (-l_neg + wt - 0.01, w_pos - wt + 0.01),
        ]
        cu = 0.5 * (l_pos - l_neg)
        cv = 0.5 * (w_pos - w_neg)
        soil_center = _pt(cu, cv, z_soil_c)
        soil_rim = [_pt(u_c, v_c, z_soil_e) for u_c, v_c in si_uv]
        s_span_u = max(0.2, (l_pos + l_neg) - 2.0 * wt)
        s_span_v = max(0.2, (w_pos + w_neg) - 2.0 * wt)

        def _soil_uv(lu: float, lv: float) -> tuple[float, float]:
            return ((lu + l_neg) / max(0.5, s_span_u), (lv + w_neg) / max(0.5, s_span_v))

        c_uv = _soil_uv(cu, cv)
        for s_i in range(4):
            s_n = (s_i + 1) % 4
            _append_oriented_tri(
                soil_verts, soil_tris, soil_norms, soil_uvs,
                soil_center, soil_rim[s_i], soil_rim[s_n],
                (0.0, 0.0, 1.0),
                [c_uv, _soil_uv(si_uv[s_i][0], si_uv[s_i][1]), _soil_uv(si_uv[s_n][0], si_uv[s_n][1])],
            )

        # ---------------------------------------------------------------------
        # C. Procedural 3D Short Grass Blades / Tufts (Zero Native Static Meshes)
        # ---------------------------------------------------------------------
        # Deterministic per-pit RNG so builds are 100% reproducible
        pit_rng = np.random.default_rng(100003 + idx * 7919)
        u_lo = -l_neg + wt + 0.06
        u_hi = l_pos - wt - 0.06
        v_lo = -w_neg + wt + 0.06
        v_hi = w_pos - wt - 0.06

        if u_hi > u_lo + 0.05 and v_hi > v_lo + 0.05:
            # Stratified jittered scatter around the tree trunk (adapt clear radius on narrow pits)
            n_tufts = cfg.grass_tufts_per_pit
            eff_clear_r = min(cfg.trunk_clear_radius_m, 0.42 * min(u_hi - u_lo, v_hi - v_lo))
            placed_tufts = 0
            attempts = 0
            while placed_tufts < n_tufts and attempts < n_tufts * 6:
                attempts += 1
                gu = float(pit_rng.uniform(u_lo, u_hi))
                gv = float(pit_rng.uniform(v_lo, v_hi))
                # Stay outside immediate tree trunk base
                dist_trunk = math.hypot(gu, gv)
                if dist_trunk < eff_clear_r:
                    continue
                placed_tufts += 1

                # Interpolate local soil mound height at (gu, gv)
                ru = abs(gu - cu) / max(0.1, 0.5 * s_span_u)
                rv = abs(gv - cv) / max(0.1, 0.5 * s_span_v)
                mound_f = max(0.0, 1.0 - max(ru, rv))
                gz_base = z_soil_e + (z_soil_c - z_soil_e) * mound_f - 0.004

                gx0, gy0, _ = _pt(gu, gv, gz_base)
                base_ang = float(pit_rng.uniform(0.0, 2.0 * math.pi))

                for b_i in range(cfg.grass_blades_per_tuft):
                    ang = base_ang + (2.0 * math.pi * b_i) / cfg.grass_blades_per_tuft + float(pit_rng.uniform(-0.35, 0.35))
                    ca, sa = math.cos(ang), math.sin(ang)
                    # Blade local tangent (width axis) and arch direction (outward lean)
                    bw = float(pit_rng.uniform(0.018, 0.028))  # half-width at base (~3.6-5.6 cm full)
                    bh = float(pit_rng.uniform(cfg.grass_height_min_m, cfg.grass_height_max_m))
                    lean = bh * float(pit_rng.uniform(0.35, 0.62))

                    # Width axis perpendicular to lean direction; lean tip gracefully outward
                    wx, wy = -sa, ca
                    p_bl = (gx0 - bw * wx, gy0 - bw * wy, gz_base)
                    p_br = (gx0 + bw * wx, gy0 + bw * wy, gz_base)
                    p_tip = (gx0 + lean * ca, gy0 + lean * sa, gz_base + bh)

                    # Soft upward-tilted normal for realistic sunlight scatter on grass (6 verts total per double-sided blade)
                    n_f = (ca * 0.45, sa * 0.45, 0.893)
                    n_b = (-ca * 0.45, -sa * 0.45, 0.893)
                    u_off = float(pit_rng.uniform(0.0, 0.6))
                    uv_bl = (u_off, 0.02)
                    uv_br = (u_off + 0.25, 0.02)
                    uv_tip = (u_off + 0.125, 0.98)
                    bf = len(grass_verts)
                    grass_verts.extend([p_bl, p_br, p_tip])
                    grass_norms.extend([n_f, n_f, n_f])
                    grass_uvs.extend([uv_bl, uv_br, uv_tip])
                    grass_tris.append((bf, bf + 1, bf + 2))
                    bb = len(grass_verts)
                    grass_verts.extend([p_bl, p_br, p_tip])
                    grass_norms.extend([n_b, n_b, n_b])
                    grass_uvs.extend([uv_bl, uv_br, uv_tip])
                    grass_tris.append((bb, bb + 2, bb + 1))

        pits_generated += 1

    layers_out: list[dict[str, Any]] = []
    if output_dir is not None and pits_generated > 0:
        mdir = Path(output_dir)
        mdir.mkdir(parents=True, exist_ok=True)

        if border_verts:
            p_b = mdir / "osm_tree_pits_border.cmesh"
            write_cmesh_file(p_b, border_verts, border_tris, border_norms, border_uvs)
            layers_out.append({
                "name": "OSM_Tree_Pits_Border",
                "mesh_file": "Meshes/osm_tree_pits_border.cmesh",
                "semantic_label": "Sidewalks",
                "material_preset": "custom_pbr",
                "material_params": mat_params["border"],
                "enable_collision": True,
            })

        if soil_verts:
            p_s = mdir / "osm_tree_pits_soil.cmesh"
            write_cmesh_file(p_s, soil_verts, soil_tris, soil_norms, soil_uvs)
            layers_out.append({
                "name": "OSM_Tree_Pits_Soil",
                "mesh_file": "Meshes/osm_tree_pits_soil.cmesh",
                "semantic_label": "Terrain",
                "material_preset": "custom_pbr",
                "material_params": mat_params["soil"],
                "enable_collision": True,
            })

        if grass_verts:
            p_g = mdir / "osm_tree_pits_grass.cmesh"
            write_cmesh_file(p_g, grass_verts, grass_tris, grass_norms, grass_uvs)
            layers_out.append({
                "name": "OSM_Tree_Pits_Grass",
                "mesh_file": "Meshes/osm_tree_pits_grass.cmesh",
                "semantic_label": "Vegetation",
                "material_preset": "custom_pbr",
                "material_params": mat_params["grass"],
                "enable_collision": False,
            })

    return {
        "layers": layers_out,
        "border": {"vertices": border_verts, "triangles": border_tris, "normals": border_norms, "uvs": border_uvs},
        "soil": {"vertices": soil_verts, "triangles": soil_tris, "normals": soil_norms, "uvs": soil_uvs},
        "grass": {"vertices": grass_verts, "triangles": grass_tris, "normals": grass_norms, "uvs": grass_uvs},
        "metrics": {
            "pits_generated": pits_generated,
            "skipped_park": skipped_park,
            "skipped_unpaved": skipped_unpaved,
            "skipped_narrow": skipped_narrow,
            "border_vertices": len(border_verts),
            "soil_vertices": len(soil_verts),
            "grass_vertices": len(grass_verts),
        },
    }
