#!/usr/bin/env python3
"""
Global Dead-End Road-to-Sidewalk Paved Aprons, Transverse Granite Curbs & European Bollards.

Detects interior dead-end OpenDRIVE road terminations that face a perpendicular or
oblique cross-street sidewalk across an unpaved gap (e.g. bollard-closed access
streets / Sackgassen such as Berlin's Unterwasserstraße meeting Schleusenbrücke) and
generates 100% procedural, editor-free 3D geometry:

  1. OSM_DeadEnd_Aprons        : Raised sidewalk-level (`+0.148 m`) paved stone pedestrian
                                 apron (`MI_sidewalk_01`) spanning the full dead-end road
                                 width (including flanking sidewalks) seamlessly to the
                                 opposing cross-street sidewalk, clipped cleanly against
                                 buildings, waterbodies, and opposing driving roadways.
  2. OSM_DeadEnd_Curbs         : Chamfered cut-granite transverse curbstone (`+0.155 m`,
                                 matching `OSM_Sidewalk_Curbs`) capping the dead-end
                                 asphalt carriageway edge between the flanking side curbs.
  3. OSM_DeadEnd_Bollards_Body : Procedural European cast-iron / anthracite-steel urban
                                 bollards (stepped base flange, 12-sided cylindrical shaft,
                                 neck collar, domed cap) with full physical collision.
  4. OSM_DeadEnd_Bollards_Band : High-contrast German/European retroreflective white-and-red
                                 upper safety collar around each bollard shaft.

Design guarantees:
  - Strictly excludes map-boundary truncations and collinear road continuations (crossing
    angle >= 35 deg required, and opposing lane must be a non-junction Sidewalk rather than
    head-on Driving asphalt).
  - Strictly clips aprons against building footprints, waterbodies, and opposing roadways.
  - Every bollard is grounded on the apron deck (with submerged foundation foot) and spaced
    at authentic pedestrian-passable / vehicle-blocking pitch (~1.35 m).
  - UE left-handed CW triangle winding verified analytically against every target normal.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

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
class DeadEndBollardsConfig:
    enabled: bool = True
    pave_apron: bool = True
    place_curb: bool = True
    place_bollards: bool = True
    min_gap_m: float = 0.75              # Minimum open gap to cross-street sidewalk
    max_gap_m: float = 14.0              # Maximum dead-end-to-sidewalk bridging distance
    min_cross_angle_deg: float = 35.0    # Reject collinear road continuations (< 35 deg)
    min_driving_width_m: float = 2.2     # Minimum dead-end driving carriageway width
    deck_elevation_m: float = 0.148      # Flush between OSM_Sidewalk_Aprons (0.144) & ODR sidewalk (0.1524)
    skirt_depth_m: float = 0.20          # Downward perimeter skirt into ground/asphalt
    tuck_under_sidewalk_m: float = 0.30  # Overlap underneath adjacent/opposing sidewalks -> zero cracks
    curb_elevation_m: float = 0.155      # Matches OSM_Sidewalk_Curbs top (+15.5 cm)
    curb_width_m: float = 0.18           # 18 cm transverse granite curb depth
    curb_chamfer_m: float = 0.025        # 2.5 cm beveled front lip facing road asphalt
    curb_submerge_m: float = 0.08        # Submerged curb foundation below road asphalt
    bollard_setback_m: float = 0.55      # Setback behind transverse curbstone onto paved apron
    bollard_edge_margin_m: float = 0.45  # Margin inside left/right carriageway curb edges
    bollard_spacing_m: float = 1.40      # Target center-to-center pitch (~1.25 m clear opening: cyclists pass, cars blocked)
    bollard_height_m: float = 0.90       # Visible height above paved apron deck
    bollard_radius_m: float = 0.068      # 13.6 cm steel shaft diameter
    bollard_segments: int = 12           # Smooth low-poly circular cross-section
    bollard_submerge_m: float = 0.06     # Foot embedded below apron deck
    building_clearance_m: float = 0.08   # Keep apron & bollards clear of building facades
    water_clearance_m: float = 0.50      # Keep apron & bollards clear of canals/rivers
    road_clearance_m: float = 0.20       # Stop apron cleanly before opposing driving lanes
    ray_lateral_step_m: float = 0.25     # Lateral sampling resolution across dead-end mouth
    ray_forward_step_m: float = 0.15     # Forward marching step across gap
    uv_scale_m: float = 2.5              # Matches OSM_Sidewalk_Aprons MI_sidewalk_01 UV scale
    apron_material_preset: str = "/Game/Carla/Static/GenericMaterials/Sidewalk/MI_sidewalk_01.MI_sidewalk_01"


@dataclass
class DeadEndGapSite:
    road_id: int
    road_name: str
    end_name: str                        # "start" or "end"
    target_road_id: int
    cross_angle_deg: float
    center_xy: tuple[float, float]
    base_z: float
    out_dir: tuple[float, float]         # Unit vector pointing off the dead-end road
    right_dir: tuple[float, float]       # Unit vector pointing right of out_dir (UE LHS)
    u_drv_min: float                     # Leftmost edge of driving+biking+shoulder carriageway
    u_drv_max: float                     # Rightmost edge of driving+biking+shoulder carriageway
    u_full_min: float                    # Leftmost outer edge including flanking sidewalk
    u_full_max: float                    # Rightmost outer edge including flanking sidewalk
    median_gap_m: float                  # Median forward distance to opposing sidewalk
    apron_ring_xy: list[tuple[float, float]]
    bollard_positions: list[tuple[float, float, float]]


# =============================================================================
# Procedural PBR Textures (Anthracite Steel + Reflective Safety Collar)
# =============================================================================

def generate_bollard_textures(textures_dir: Path | str) -> dict[str, dict[str, Any]]:
    """
    Generates procedural PBR textures for European urban bollards into `textures_dir`:
      - curb_granite.png / curb_granite_normal.png (shared with sidewalk curbstones)
      - bollard_steel.png (anthracite powder-coated cast iron with subtle micro-grain)
      - bollard_reflective.png (crisp German/European white-red-white reflective safety band)
    """
    tdir = Path(textures_dir)
    tdir.mkdir(parents=True, exist_ok=True)

    # 1. Ensure shared granite curb textures exist
    curb_alb = tdir / "curb_granite.png"
    curb_nrm = tdir / "curb_granite_normal.png"
    if not curb_alb.is_file() or not curb_nrm.is_file():
        generate_granite_curb_textures(curb_alb, curb_nrm)

    # 2. Anthracite powder-coated steel / cast-iron texture (256x256)
    steel_path = tdir / "bollard_steel.png"
    rng = np.random.default_rng(4242)
    S = 256
    grain = rng.normal(0.0, 4.5, (S, S)).astype(np.float32)
    # Slight vertical weathering gradient (subtle dust near base v=0, clean dark charcoal near top v=1)
    v_grad = np.linspace(14.0, -4.0, S, dtype=np.float32)[:, None]
    r = np.clip(54.0 + grain + v_grad * 0.85, 28, 96)
    g = np.clip(58.0 + grain + v_grad * 0.85, 30, 100)
    b = np.clip(64.0 + grain + v_grad * 0.75, 34, 108)
    steel_rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    Image.fromarray(steel_rgb, mode="RGB").save(steel_path)

    # 3. Retroreflective safety band (256x256): crisp white center with thin crimson-red top/bottom borders
    band_path = tdir / "bollard_reflective.png"
    band = np.zeros((S, S, 3), dtype=np.uint8)
    # Subtle micro-prismatic retroreflector shimmer
    prism = rng.normal(0.0, 3.0, (S, S)).astype(np.float32)
    # Rows 0..54 and 202..255: vivid signal red (RAL 3020); middle rows: bright retroreflective white
    red_r = np.clip(212.0 + prism, 185, 238).astype(np.uint8)
    red_g = np.clip(32.0 + prism * 0.4, 18, 52).astype(np.uint8)
    red_b = np.clip(34.0 + prism * 0.4, 18, 54).astype(np.uint8)
    wht_v = np.clip(244.0 + prism, 225, 255).astype(np.uint8)

    band[:, :, 0] = wht_v
    band[:, :, 1] = wht_v
    band[:, :, 2] = np.clip(240.0 + prism, 220, 255).astype(np.uint8)
    # Classic German municipal white-red-white stripe (central crimson band flanked by bright white bands)
    band[78:178, :, 0] = red_r[78:178, :]
    band[78:178, :, 1] = red_g[78:178, :]
    band[78:178, :, 2] = red_b[78:178, :]
    Image.fromarray(band, mode="RGB").save(band_path)

    return {
        "curb": dict(GRANITE_CURB_MATERIAL_PARAMS),
        "body": {
            "albedo_texture_path": "Textures/bollard_steel.png",
            "base_color": [210, 214, 220],
            "roughness": 0.45,
            "metallic": 0.60,
            "specular": 0.55,
        },
        "band": {
            "albedo_texture_path": "Textures/bollard_reflective.png",
            "base_color": [248, 248, 248],
            "roughness": 0.25,
            "metallic": 0.05,
            "specular": 0.70,
        },
    }


# =============================================================================
# Geometry & Winding Helpers (UE Left-Handed CW Guaranteed)
# =============================================================================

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


def _point_to_segment_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _prepare_poly_bboxes(
    polys: Sequence[Sequence[tuple[float, float]]] | None,
) -> list[tuple[float, float, float, float, list[tuple[float, float]]]]:
    out: list[tuple[float, float, float, float, list[tuple[float, float]]]] = []
    if not polys:
        return out
    for poly in polys:
        if len(poly) < 3:
            continue
        pts = [(float(p[0]), float(p[1])) for p in poly]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        out.append((min(xs), min(ys), max(xs), max(ys), pts))
    return out


def _point_near_polys(
    x: float,
    y: float,
    indexed_polys: Sequence[tuple[float, float, float, float, list[tuple[float, float]]]],
    clearance_m: float,
) -> bool:
    for minx, miny, maxx, maxy, pts in indexed_polys:
        if x < minx - clearance_m or x > maxx + clearance_m or y < miny - clearance_m or y > maxy + clearance_m:
            continue
        if point_in_polygon_2d((x, y), pts):
            return True
        if clearance_m > 0.0:
            n = len(pts)
            for i in range(n):
                p0 = pts[i]
                p1 = pts[(i + 1) % n]
                if _point_to_segment_dist(x, y, p0[0], p0[1], p1[0], p1[1]) < clearance_m:
                    return True
    return False


def _add_frustum_ring(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    norms: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    cx: float,
    cy: float,
    z0: float,
    r0: float,
    z1: float,
    r1: float,
    v0: float,
    v1: float,
    segments: int,
) -> None:
    """Appends one smooth cylindrical/tapered ring centered at (cx, cy) with outward UE CW winding."""
    dz = z1 - z0
    dr = r0 - r1
    nl = math.hypot(dz, dr)
    nz_c = dr / nl if nl > 1e-9 else 0.0
    nr_c = dz / nl if nl > 1e-9 else 1.0
    for i in range(segments):
        a0 = (2.0 * math.pi * i) / segments
        a1 = (2.0 * math.pi * (i + 1)) / segments
        ca0, sa0 = math.cos(a0), math.sin(a0)
        ca1, sa1 = math.cos(a1), math.sin(a1)
        am = 0.5 * (a0 + a1)
        nx, ny, nz = math.cos(am) * nr_c, math.sin(am) * nr_c, nz_c
        p0 = (cx + r0 * ca0, cy + r0 * sa0, z0)
        p1 = (cx + r0 * ca1, cy + r0 * sa1, z0)
        p2 = (cx + r1 * ca1, cy + r1 * sa1, z1)
        p3 = (cx + r1 * ca0, cy + r1 * sa0, z1)
        u0 = i / segments
        u1 = (i + 1) / segments
        _append_oriented_quad(
            verts, tris, norms, uvs,
            p0, p1, p2, p3,
            (nx, ny, nz),
            [(u0, v0), (u1, v0), (u1, v1), (u0, v1)],
        )


def _emit_european_bollard(
    body_verts: list[tuple[float, float, float]],
    body_tris: list[tuple[int, int, int]],
    body_norms: list[tuple[float, float, float]],
    body_uvs: list[tuple[float, float]],
    band_verts: list[tuple[float, float, float]],
    band_tris: list[tuple[int, int, int]],
    band_norms: list[tuple[float, float, float]],
    band_uvs: list[tuple[float, float]],
    cx: float,
    cy: float,
    z_deck: float,
    cfg: DeadEndBollardsConfig,
) -> None:
    """
    Emits one realistic European anthracite-steel urban bollard standing on `z_deck`:
      - Submerged foundation foot (`-submerge .. 0`)
      - Stepped cast-iron base flange collar (`0 .. 0.055 m`)
      - Cylindrical main steel shaft (`0.055 .. H - 0.065 m`)
      - Proud retroreflective white-red-white safety band (`0.72*H .. 0.86*H`)
      - Chamfered shoulder & domed steel cap (`H - 0.065 .. H`)
    """
    seg = max(8, int(cfg.bollard_segments))
    r = cfg.bollard_radius_m
    h = cfg.bollard_height_m
    sub = cfg.bollard_submerge_m

    # Body profile stations: (z_rel, radius, v_uv)
    z_flange_top = 0.040
    z_collar_top = 0.065
    z_neck_bot = max(z_collar_top + 0.05, h - 0.070)
    z_dome_mid = h - 0.028
    z_top = h

    stations = [
        (-sub,         r * 1.28, 0.00),
        (z_flange_top, r * 1.28, 0.08),
        (z_collar_top, r * 1.00, 0.14),
        (z_neck_bot,   r * 1.00, 0.86),
        (z_dome_mid,   r * 0.78, 0.94),
        (z_top,        r * 0.34, 0.99),
    ]
    for idx in range(len(stations) - 1):
        za, ra, va = stations[idx]
        zb, rb, vb = stations[idx + 1]
        _add_frustum_ring(
            body_verts, body_tris, body_norms, body_uvs,
            cx, cy, z_deck + za, ra, z_deck + zb, rb, va, vb, seg,
        )

    # Top dome cap fan
    z_cap = z_deck + z_top
    r_cap = r * 0.34
    apex = (cx, cy, z_cap + 0.012)
    for i in range(seg):
        a0 = (2.0 * math.pi * i) / seg
        a1 = (2.0 * math.pi * (i + 1)) / seg
        p0 = (cx + r_cap * math.cos(a0), cy + r_cap * math.sin(a0), z_cap)
        p1 = (cx + r_cap * math.cos(a1), cy + r_cap * math.sin(a1), z_cap)
        _append_oriented_tri(
            body_verts, body_tris, body_norms, body_uvs,
            p0, p1, apex,
            (0.0, 0.0, 1.0),
            [(0.5, 0.99), (0.5, 0.99), (0.5, 1.0)],
        )

    # Upper retroreflective safety sleeve (+2.5 mm proud of shaft -> zero Z-fighting)
    z_b0 = z_deck + h * 0.70
    z_b1 = z_deck + h * 0.85
    r_band = r + 0.0025
    _add_frustum_ring(
        band_verts, band_tris, band_norms, band_uvs,
        cx, cy, z_b0, r_band, z_b1, r_band, 0.0, 1.0, seg,
    )


def _emit_transverse_granite_curb(
    curb_verts: list[tuple[float, float, float]],
    curb_tris: list[tuple[int, int, int]],
    curb_norms: list[tuple[float, float, float]],
    curb_uvs: list[tuple[float, float]],
    p_left: tuple[float, float],
    p_right: tuple[float, float],
    out_dir: tuple[float, float],
    base_z: float,
    cfg: DeadEndBollardsConfig,
) -> None:
    """
    Emits a crisp beveled cut-granite curbstone spanning across the dead-end road asphalt
    mouth from `p_left` to `p_right`. Front face faces `-out_dir` (toward road asphalt);
    back edge meets the raised paved apron along `+out_dir`.
    """
    lx, ly = p_left
    rx, ry = p_right
    span = math.hypot(rx - lx, ry - ly)
    if span < 0.30:
        return

    fx, fy = out_dir  # Into the paved apron (away from asphalt)
    ux, uy = (rx - lx) / span, (ry - ly) / span

    w = cfg.curb_width_m
    ch = min(cfg.curb_chamfer_m, w * 0.35, cfg.curb_elevation_m * 0.35)
    z_bot = base_z - cfg.curb_submerge_m
    z_ch = base_z + cfg.curb_elevation_m - ch
    z_top = base_z + cfg.curb_elevation_m

    # Cross-section profile points in (forward_offset_d, z) starting from front-bottom over top to back-bottom
    # Place front face slightly behind d=0 (-0.02 m) so it overlaps asphalt seamlessly without leaving a crack
    d0 = -0.02
    profile = [
        (d0,      z_bot),   # 0: front submerged bottom
        (d0,      z_ch),    # 1: front chamfer start
        (d0 + ch, z_top),   # 2: front top beveled lip
        (d0 + w,  z_top),   # 3: back top edge (meets paved apron)
        (d0 + w,  z_bot),   # 4: back submerged bottom
    ]
    # Segment outward normals in (d, z) plane:
    seg_normals_dz = [
        (-1.0, 0.0),                       # front vertical face (-out_dir)
        (-0.70710678, 0.70710678),         # 45 deg chamfer bevel
        (0.0, 1.0),                        # top horizontal granite face
        (1.0, 0.0),                        # back vertical face (+out_dir)
    ]

    # Subdivide into ~0.9 m granite stone blocks for clean UV mapping
    n_seg = max(1, int(math.ceil(span / 0.90)))
    for si in range(n_seg):
        t0 = si / n_seg
        t1 = (si + 1) / n_seg
        x0, y0 = lx + ux * (t0 * span), ly + uy * (t0 * span)
        x1, y1 = lx + ux * (t1 * span), ly + uy * (t1 * span)
        u0_uv = (t0 * span) / 0.90
        u1_uv = (t1 * span) / 0.90

        for pi in range(len(seg_normals_dz)):
            da, za = profile[pi]
            db, zb = profile[pi + 1]
            nd, nz = seg_normals_dz[pi]
            nx, ny = fx * nd, fy * nd
            q0 = (x0 + fx * da, y0 + fy * da, za)
            q1 = (x1 + fx * da, y1 + fy * da, za)
            q2 = (x1 + fx * db, y1 + fy * db, zb)
            q3 = (x0 + fx * db, y0 + fy * db, zb)
            v_span = math.hypot(db - da, zb - za) / 0.32
            _append_oriented_quad(
                curb_verts, curb_tris, curb_norms, curb_uvs,
                q0, q1, q2, q3,
                (nx, ny, nz),
                [(u0_uv, 0.0), (u1_uv, 0.0), (u1_uv, v_span), (u0_uv, v_span)],
            )

    # End caps (left facing -u, right facing +u) so stone block is watertight
    for end_pt, cap_n in (((lx, ly), (-ux, -uy, 0.0)), ((rx, ry), (ux, uy, 0.0))):
        ex, ey = end_pt
        p_bot_f = (ex + fx * d0, ey + fy * d0, z_bot)
        p_top_f = (ex + fx * (d0 + ch), ey + fy * (d0 + ch), z_top)
        p_top_b = (ex + fx * (d0 + w), ey + fy * (d0 + w), z_top)
        p_bot_b = (ex + fx * (d0 + w), ey + fy * (d0 + w), z_bot)
        _append_oriented_quad(
            curb_verts, curb_tris, curb_norms, curb_uvs,
            p_bot_f, p_top_f, p_top_b, p_bot_b,
            cap_n,
            [(0.0, 0.0), (0.0, 0.5), (0.5, 0.5), (0.5, 0.0)],
        )


def _emit_apron_strip_mesh(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    norms: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    ray_strips: list[tuple[float, float, float]],  # (u, d_start, d_end)
    center_xy: tuple[float, float],
    out_dir: tuple[float, float],
    right_dir: tuple[float, float],
    z_deck: float,
    cfg: DeadEndBollardsConfig,
) -> list[tuple[float, float]]:
    """
    Emits a clean, distortion-free quad-strip top deck + downward perimeter skirt
    from consecutive lateral rays `(u_i, d_start_i, d_end_i)`.
    Returns the 2D outer polygon ring in world XY.
    """
    if len(ray_strips) < 2:
        return []

    cx, cy = center_xy
    fx, fy = out_dir
    rx, ry = right_dir
    uv_s = max(0.5, cfg.uv_scale_m)
    z_bot = z_deck - cfg.skirt_depth_m

    def _to_xy(u: float, d: float) -> tuple[float, float]:
        return (cx + rx * u + fx * d, cy + ry * u + fy * d)

    # Emit top deck quad strip between consecutive valid rays
    for i in range(len(ray_strips) - 1):
        u0, ds0, de0 = ray_strips[i]
        u1, ds1, de1 = ray_strips[i + 1]
        if (de0 - ds0) < 0.15 or (de1 - ds1) < 0.15:
            continue
        # Only connect contiguous rays (no jump across a clipped obstacle hole)
        if (u1 - u0) > cfg.ray_lateral_step_m * 1.75:
            continue

        a0 = _to_xy(u0, ds0)
        a1 = _to_xy(u1, ds1)
        b1 = _to_xy(u1, de1)
        b0 = _to_xy(u0, de0)

        # Subdivide longitudinally if long so lighting/elevation stays clean
        max_len = max(de0 - ds0, de1 - ds1)
        n_sub = max(1, int(math.ceil(max_len / 2.5)))
        for k in range(n_sub):
            tk0 = k / n_sub
            tk1 = (k + 1) / n_sub
            p00 = (a0[0] + (b0[0] - a0[0]) * tk0, a0[1] + (b0[1] - a0[1]) * tk0)
            p10 = (a1[0] + (b1[0] - a1[0]) * tk0, a1[1] + (b1[1] - a1[1]) * tk0)
            p11 = (a1[0] + (b1[0] - a1[0]) * tk1, a1[1] + (b1[1] - a1[1]) * tk1)
            p01 = (a0[0] + (b0[0] - a0[0]) * tk1, a0[1] + (b0[1] - a0[1]) * tk1)
            _append_oriented_quad(
                verts, tris, norms, uvs,
                (p00[0], p00[1], z_deck),
                (p10[0], p10[1], z_deck),
                (p11[0], p11[1], z_deck),
                (p01[0], p01[1], z_deck),
                (0.0, 0.0, 1.0),
                [
                    (p00[0] / uv_s, p00[1] / uv_s),
                    (p10[0] / uv_s, p10[1] / uv_s),
                    (p11[0] / uv_s, p11[1] / uv_s),
                    (p01[0] / uv_s, p01[1] / uv_s),
                ],
            )

    # Build closed outer perimeter ring (near edge left->right, then far edge right->left)
    valid_rays = [r for r in ray_strips if (r[2] - r[1]) >= 0.15]
    if len(valid_rays) < 2:
        return []

    near_pts = [_to_xy(u, ds) for u, ds, _ in valid_rays]
    far_pts = [_to_xy(u, de) for u, _, de in reversed(valid_rays)]
    ring_xy = near_pts + far_pts

    # Compute signed area to orient outward skirt normals reliably
    area2 = 0.0
    n_r = len(ring_xy)
    for i in range(n_r):
        p0 = ring_xy[i]
        p1 = ring_xy[(i + 1) % n_r]
        area2 += p0[0] * p1[1] - p1[0] * p0[1]
    # If area2 > 0 (CCW in standard XY), outward normal to edge (dx, dy) is (dy, -dx)
    # If area2 < 0 (CW in standard XY), outward normal to edge (dx, dy) is (-dy, dx)
    n_sign = 1.0 if area2 >= 0.0 else -1.0

    for i in range(n_r):
        p0 = ring_xy[i]
        p1 = ring_xy[(i + 1) % n_r]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        seg_l = math.hypot(dx, dy)
        if seg_l < 1e-4:
            continue
        onx = (dy / seg_l) * n_sign
        ony = (-dx / seg_l) * n_sign
        _append_oriented_quad(
            verts, tris, norms, uvs,
            (p0[0], p0[1], z_deck),
            (p1[0], p1[1], z_deck),
            (p1[0], p1[1], z_bot),
            (p0[0], p0[1], z_bot),
            (onx, ony, 0.0),
            [
                (0.0, 0.0),
                (seg_l / uv_s, 0.0),
                (seg_l / uv_s, cfg.skirt_depth_m / uv_s),
                (0.0, cfg.skirt_depth_m / uv_s),
            ],
        )

    return ring_xy


# =============================================================================
# Dead-End Road-to-Sidewalk Detection & Batched Generation
# =============================================================================

def detect_dead_end_road_to_sidewalk_gaps(
    carla_map: Any,
    xodr_xml_content: str,
    building_polygons: Sequence[Sequence[tuple[float, float]]] | None = None,
    water_polygons: Sequence[Sequence[tuple[float, float]]] | None = None,
    config: DeadEndBollardsConfig | None = None,
) -> list[DeadEndGapSite]:
    """
    Scans all non-junction OpenDRIVE roads in `xodr_xml_content` for dead-end ends
    (missing `<predecessor>` or `<successor>`) that terminate facing a perpendicular
    or oblique cross-street sidewalk across an unpaved gap.
    """
    cfg = config or DeadEndBollardsConfig()
    if not cfg.enabled or carla_map is None or not xodr_xml_content:
        return []

    try:
        root = ET.fromstring(xodr_xml_content)
    except ET.ParseError:
        return []

    bldg_idx = _prepare_poly_bboxes(building_polygons)
    water_idx = _prepare_poly_bboxes(water_polygons)

    def _query_wp(x: float, y: float, z: float = 0.0) -> Any:
        if carla is not None:
            loc = carla.Location(x=float(x), y=float(y), z=float(z))
            return carla_map.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Any)
        # Mock/unit-test map fallback supporting simple (x, y, z) objects or dicts
        return carla_map.get_waypoint((float(x), float(y), float(z)), project_to_road=False)

    def _lane_type_name(wp: Any) -> str:
        lt = getattr(wp, "lane_type", "")
        return str(lt).split(".")[-1]

    sites: list[DeadEndGapSite] = []

    for road in root.findall("road"):
        if road.attrib.get("junction", "-1") != "-1":
            continue
        try:
            rid = int(road.attrib["id"])
            rlen = float(road.attrib.get("length", "0"))
        except (KeyError, ValueError):
            continue
        if rlen < 1.0:
            continue
        rname = road.attrib.get("name", "")
        link = road.find("link")
        has_pred = link is not None and link.find("predecessor") is not None
        has_succ = link is not None and link.find("successor") is not None
        ls_list = road.findall("lanes/laneSection")
        if not ls_list:
            continue

        def _extract_lanes(ls_elem: ET.Element) -> list[tuple[int, str]]:
            lanes_out: list[tuple[int, str]] = []
            for side in ("left", "right"):
                se = ls_elem.find(side)
                if se is not None:
                    for ln in se.findall("lane"):
                        try:
                            lid = int(ln.attrib["id"])
                        except (KeyError, ValueError):
                            continue
                        ltype = str(ln.attrib.get("type", "")).lower()
                        lanes_out.append((lid, ltype))
            return lanes_out

        end_specs = [
            ("start", not has_pred, min(0.05, rlen * 0.1), ls_list[0]),
            ("end",   not has_succ, max(0.05, rlen - 0.05), ls_list[-1]),
        ]

        for end_name, is_dead, s_val, ls_elem in end_specs:
            if not is_dead:
                continue
            lanes = _extract_lanes(ls_elem)
            drv_ids = [lid for lid, lt in lanes if lt == "driving"]
            if not drv_ids:
                continue

            # Resolve exact pose and lateral extents of all lanes at this dead-end
            drv_wps: list[tuple[int, Any]] = []
            all_wps: list[tuple[int, str, Any]] = []
            fwd_vec: tuple[float, float] | None = None
            for lid, ltype in lanes:
                wp = carla_map.get_waypoint_xodr(rid, lid, s_val)
                if wp is None:
                    continue
                all_wps.append((lid, ltype, wp))
                if ltype == "driving":
                    drv_wps.append((lid, wp))
                    if fwd_vec is None:
                        fv = wp.transform.get_forward_vector()
                        # In CARLA OpenDRIVE: right lanes (lid < 0) face +s; left lanes (lid > 0) face -s.
                        sgn = 1.0 if lid < 0 else -1.0
                        out_sgn = sgn if end_name == "end" else -sgn
                        fwd_vec = (float(fv.x) * out_sgn, float(fv.y) * out_sgn)

            if not drv_wps or fwd_vec is None:
                continue
            fn = math.hypot(fwd_vec[0], fwd_vec[1])
            if fn < 1e-6:
                continue
            fx, fy = fwd_vec[0] / fn, fwd_vec[1] / fn
            # Right vector in UE LHS (+X East, +Y South): right of (fx, fy) is (-fy, fx)
            rx, ry = -fy, fx

            total_drv_w = sum(float(w.lane_width) for _, w in drv_wps)
            if total_drv_w < cfg.min_driving_width_m:
                continue

            cx = sum(float(w.transform.location.x) for _, w in drv_wps) / len(drv_wps)
            cy = sum(float(w.transform.location.y) for _, w in drv_wps) / len(drv_wps)
            base_z = sum(float(w.transform.location.z) for _, w in drv_wps) / len(drv_wps)
            # Shift from sample station s_val to the exact road termination line (s=0 or s=rlen)
            end_shift = s_val if end_name == "start" else max(0.0, rlen - s_val)
            cx += fx * end_shift
            cy += fy * end_shift

            # Compute exact transverse span u along right_dir for carriageway vs full cross-section
            u_drv_min = 1e9
            u_drv_max = -1e9
            u_full_min = 1e9
            u_full_max = -1e9
            for _, ltype, wp in all_wps:
                wx = float(wp.transform.location.x)
                wy = float(wp.transform.location.y)
                hw = 0.5 * float(wp.lane_width)
                u_c = (wx - cx) * rx + (wy - cy) * ry
                if ltype in ("driving", "biking", "shoulder", "parking", "bidirectional"):
                    u_drv_min = min(u_drv_min, u_c - hw)
                    u_drv_max = max(u_drv_max, u_c + hw)
                    u_full_min = min(u_full_min, u_c - hw)
                    u_full_max = max(u_full_max, u_c + hw)
                elif ltype == "sidewalk":
                    u_full_min = min(u_full_min, u_c - hw)
                    u_full_max = max(u_full_max, u_c + hw)

            if u_drv_min >= u_drv_max:
                continue

            # Phase 1: Validate that the dead-end carriageway faces an oblique/perpendicular
            # non-junction Sidewalk (and does NOT continue head-on into Driving asphalt!).
            n_probe = 5
            probe_us = [
                u_drv_min + 0.35 + (u_drv_max - u_drv_min - 0.70) * (k / max(1, n_probe - 1))
                for k in range(n_probe)
            ] if (u_drv_max - u_drv_min) > 1.0 else [0.5 * (u_drv_min + u_drv_max)]

            sw_hits: list[tuple[float, int, float]] = []  # (dist, target_rid, cross_ang_deg)
            blocked_by_road_or_collinear = False
            blocked_by_env = 0
            max_steps = int(math.ceil(cfg.max_gap_m / 0.25))

            for u_p in probe_us:
                sx = cx + rx * u_p
                sy = cy + ry * u_p
                hit_this = False
                for step in range(1, max_steps + 1):
                    dist = step * 0.25
                    px = sx + fx * dist
                    py = sy + fy * dist
                    if water_idx and _point_near_polys(px, py, water_idx, cfg.water_clearance_m):
                        blocked_by_env += 1
                        break
                    if bldg_idx and _point_near_polys(px, py, bldg_idx, cfg.building_clearance_m):
                        blocked_by_env += 1
                        break
                    w = _query_wp(px, py, base_z)
                    if w is not None and int(w.road_id) != rid:
                        lt_name = _lane_type_name(w)
                        wfv = w.transform.get_forward_vector()
                        cos_ang = abs(fx * float(wfv.x) + fy * float(wfv.y))
                        cross_ang = math.degrees(math.acos(min(1.0, cos_ang)))

                        # Collinear road continuation or direct driving-lane overlap -> NOT a sidewalk gap!
                        if cross_ang < cfg.min_cross_angle_deg:
                            blocked_by_road_or_collinear = True
                            break
                        if lt_name in ("Driving", "Biking", "Shoulder") or bool(getattr(w, "is_junction", False)):
                            blocked_by_road_or_collinear = True
                            break
                        if lt_name == "Sidewalk":
                            sw_hits.append((dist, int(w.road_id), cross_ang))
                            hit_this = True
                        break
                if blocked_by_road_or_collinear:
                    break

            if blocked_by_road_or_collinear:
                continue
            if len(sw_hits) < max(2, int(math.ceil(len(probe_us) * 0.60))):
                continue
            if blocked_by_env > len(probe_us) // 2:
                continue

            dists = sorted(h[0] for h in sw_hits)
            med_gap = dists[len(dists) // 2]
            if med_gap < cfg.min_gap_m or med_gap > cfg.max_gap_m:
                continue

            # Dominant target road & crossing angle
            target_counts: dict[int, int] = {}
            for _, trid, _ in sw_hits:
                target_counts[trid] = target_counts.get(trid, 0) + 1
            best_target_rid = max(target_counts, key=lambda k: target_counts[k])
            mean_ang = sum(h[2] for h in sw_hits) / len(sw_hits)

            sites.append(
                DeadEndGapSite(
                    road_id=rid,
                    road_name=rname,
                    end_name=end_name,
                    target_road_id=best_target_rid,
                    cross_angle_deg=mean_ang,
                    center_xy=(cx, cy),
                    base_z=base_z,
                    out_dir=(fx, fy),
                    right_dir=(rx, ry),
                    u_drv_min=u_drv_min,
                    u_drv_max=u_drv_max,
                    u_full_min=u_full_min,
                    u_full_max=u_full_max,
                    median_gap_m=med_gap,
                    apron_ring_xy=[],
                    bollard_positions=[],
                )
            )

    return sites


def generate_dead_end_aprons_and_bollards(
    carla_map: Any,
    xodr_xml_content: str,
    building_polygons: Sequence[Sequence[tuple[float, float]]] | None = None,
    water_polygons: Sequence[Sequence[tuple[float, float]]] | None = None,
    elevation_model: Any | None = None,
    textures_dir: Path | str | None = None,
    output_dir: Path | str | None = None,
    placements_dir: Path | str | None = None,
    config: DeadEndBollardsConfig | None = None,
) -> dict[str, Any]:
    """
    Detects all dead-end road-to-sidewalk gaps and emits batched procedural `.cmesh`
    layers for paved stone aprons, transverse cut-granite curbs, and European bollards.

    Returns a dictionary containing:
      - `layers`: list of `carla-map.json` mesh layer dicts ready to append.
      - `walkable_surfaces`: list of `(verts, tris, "sidewalk")` for Recast NavMesh.
      - `apron_polygons`: list of 2D apron polygon rings (useful to exclude from setback grass).
      - `bollard_positions`: list of `(x, y, z)` bollard centers (useful for prop clearance).
      - `sites`: list of `DeadEndGapSite` metadata objects.
      - `metrics`: summary statistics dictionary.
    """
    cfg = config or DeadEndBollardsConfig()
    empty_res: dict[str, Any] = {
        "layers": [],
        "walkable_surfaces": [],
        "apron_polygons": [],
        "bollard_positions": [],
        "sites": [],
        "metrics": {
            "enabled": bool(cfg.enabled),
            "sites_detected": 0,
            "aprons_generated": 0,
            "curbs_generated": 0,
            "bollards_placed": 0,
        },
    }
    if not cfg.enabled or carla_map is None or not xodr_xml_content:
        return empty_res

    sites = detect_dead_end_road_to_sidewalk_gaps(
        carla_map=carla_map,
        xodr_xml_content=xodr_xml_content,
        building_polygons=building_polygons,
        water_polygons=water_polygons,
        config=cfg,
    )
    if not sites:
        return empty_res

    bldg_idx = _prepare_poly_bboxes(building_polygons)
    water_idx = _prepare_poly_bboxes(water_polygons)

    def _query_wp(x: float, y: float, z: float = 0.0) -> Any:
        if carla is not None:
            loc = carla.Location(x=float(x), y=float(y), z=float(z))
            return carla_map.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Any)
        return carla_map.get_waypoint((float(x), float(y), float(z)), project_to_road=False)

    def _lane_type_name(wp: Any) -> str:
        lt = getattr(wp, "lane_type", "")
        return str(lt).split(".")[-1]

    mat_params = generate_bollard_textures(textures_dir) if textures_dir is not None else {
        "curb": dict(GRANITE_CURB_MATERIAL_PARAMS),
        "body": {
            "albedo_texture_path": "Textures/bollard_steel.png",
            "base_color": [210, 214, 220],
            "roughness": 0.45,
            "metallic": 0.60,
            "specular": 0.55,
        },
        "band": {
            "albedo_texture_path": "Textures/bollard_reflective.png",
            "base_color": [248, 248, 248],
            "roughness": 0.25,
            "metallic": 0.05,
            "specular": 0.70,
        },
    }

    apron_verts: list[tuple[float, float, float]] = []
    apron_tris: list[tuple[int, int, int]] = []
    apron_norms: list[tuple[float, float, float]] = []
    apron_uvs: list[tuple[float, float]] = []

    curb_verts: list[tuple[float, float, float]] = []
    curb_tris: list[tuple[int, int, int]] = []
    curb_norms: list[tuple[float, float, float]] = []
    curb_uvs: list[tuple[float, float]] = []

    body_verts: list[tuple[float, float, float]] = []
    body_tris: list[tuple[int, int, int]] = []
    body_norms: list[tuple[float, float, float]] = []
    body_uvs: list[tuple[float, float]] = []

    band_verts: list[tuple[float, float, float]] = []
    band_tris: list[tuple[int, int, int]] = []
    band_norms: list[tuple[float, float, float]] = []
    band_uvs: list[tuple[float, float]] = []

    apron_polygons: list[list[tuple[float, float]]] = []
    all_bollard_positions: list[tuple[float, float, float]] = []
    aprons_generated = 0
    curbs_generated = 0

    for site_idx, site in enumerate(sites):
        cx, cy = site.center_xy
        fx, fy = site.out_dir
        rx, ry = site.right_dir
        base_z = site.base_z
        if elevation_model is not None and hasattr(elevation_model, "get_elevation"):
            try:
                ez = elevation_model.get_elevation(cx, cy)
                if ez is not None and math.isfinite(float(ez)):
                    base_z = float(ez)
            except Exception:
                pass

        # Tiny deterministic stagger (0..1.6 mm) prevents Z-fighting if two parallel
        # dead-end streets share an adjoining sidewalk strip (always < 0.150 m < ODR 0.1524 m).
        z_deck = base_z + cfg.deck_elevation_m + (site_idx % 3) * 0.0008

        # 1. March dense lateral rays across full width [u_full_min .. u_full_max]
        u_lo = site.u_full_min - 0.10
        u_hi = site.u_full_max + 0.10
        n_rays = max(4, int(math.ceil((u_hi - u_lo) / cfg.ray_lateral_step_m)) + 1)
        ray_strips: list[tuple[float, float, float]] = []
        max_march = min(cfg.max_gap_m + 2.0, site.median_gap_m + 6.0)
        n_fwd = int(math.ceil(max_march / cfg.ray_forward_step_m))

        for ri in range(n_rays):
            u = u_lo + (u_hi - u_lo) * (ri / (n_rays - 1))
            in_carriageway = (site.u_drv_min <= u <= site.u_drv_max)
            # Tuck flanking sidewalk extensions 30 cm under the dead-end's existing sidewalks;
            # start carriageway section cleanly behind the transverse curbstone.
            d_start = 0.02 if in_carriageway else -cfg.tuck_under_sidewalk_m

            sx0 = cx + rx * u + fx * max(0.0, d_start)
            sy0 = cy + ry * u + fy * max(0.0, d_start)
            # Skip rays whose origin itself is inside water or a building
            if water_idx and _point_near_polys(sx0, sy0, water_idx, cfg.water_clearance_m):
                continue
            if bldg_idx and _point_near_polys(sx0, sy0, bldg_idx, cfg.building_clearance_m):
                continue

            d_end = 0.0
            hit_sw_dist: float | None = None
            for step in range(1, n_fwd + 1):
                d = step * cfg.ray_forward_step_m
                px = cx + rx * u + fx * d
                py = cy + ry * u + fy * d
                if water_idx and _point_near_polys(px, py, water_idx, cfg.water_clearance_m):
                    break
                if bldg_idx and _point_near_polys(px, py, bldg_idx, cfg.building_clearance_m):
                    break
                w = _query_wp(px, py, base_z)
                if w is not None and int(w.road_id) != site.road_id:
                    lt_name = _lane_type_name(w)
                    if lt_name in ("Driving", "Biking", "Shoulder"):
                        d_end = max(d_end, d - cfg.road_clearance_m)
                        break
                    if lt_name == "Sidewalk":
                        if hit_sw_dist is None:
                            hit_sw_dist = d
                        d_end = d
                        # Tuck neatly underneath the opposing sidewalk by tuck_under_sidewalk_m
                        if (d - hit_sw_dist) >= cfg.tuck_under_sidewalk_m:
                            break
                        continue
                d_end = d
                # Don't run wildly past the median gap if this outer flanking ray misses the cross-street
                if hit_sw_dist is None and d >= site.median_gap_m + 1.5:
                    break

            if hit_sw_dist is None and not in_carriageway:
                # For outer sidewalk flanks that didn't directly strike the sidewalk, clamp cleanly
                d_end = min(d_end, site.median_gap_m + cfg.tuck_under_sidewalk_m)
            if d_end > d_start + 0.20:
                ray_strips.append((u, d_start, d_end))

        # Emit paved apron mesh
        if cfg.pave_apron and len(ray_strips) >= 2:
            ring_xy = _emit_apron_strip_mesh(
                apron_verts, apron_tris, apron_norms, apron_uvs,
                ray_strips, site.center_xy, site.out_dir, site.right_dir, z_deck, cfg,
            )
            if ring_xy:
                site.apron_ring_xy = ring_xy
                apron_polygons.append(ring_xy)
                aprons_generated += 1

        # 2. Emit transverse cut-granite curbstone across the dead-end driving carriageway mouth
        if cfg.place_curb:
            # Clamp curb endpoints cleanly away from water/buildings
            u_c_lo = site.u_drv_min - 0.04
            u_c_hi = site.u_drv_max + 0.04
            p_left = (cx + rx * u_c_lo, cy + ry * u_c_lo)
            p_right = (cx + rx * u_c_hi, cy + ry * u_c_hi)
            _emit_transverse_granite_curb(
                curb_verts, curb_tris, curb_norms, curb_uvs,
                p_left, p_right, site.out_dir, base_z, cfg,
            )
            curbs_generated += 1

        # 3. Emit neat row of European bollards set back on the paved apron
        if cfg.place_bollards:
            d_bollard = min(cfg.bollard_setback_m, max(0.32, site.median_gap_m * 0.45))
            u_b_lo = site.u_drv_min + cfg.bollard_edge_margin_m
            u_b_hi = site.u_drv_max - cfg.bollard_edge_margin_m
            if u_b_hi < u_b_lo:
                bollard_us = [0.5 * (site.u_drv_min + site.u_drv_max)]
            else:
                span_b = u_b_hi - u_b_lo
                # Ensure center-to-center spacing stays <= 1.55 m (clear gap <= ~1.41 m, blocking cars)
                n_bol = max(2, int(math.ceil(span_b / max(0.8, min(cfg.bollard_spacing_m, 1.55)))) + 1)
                bollard_us = [u_b_lo + span_b * (k / (n_bol - 1)) for k in range(n_bol)]

            for ub in bollard_us:
                bx = cx + rx * ub + fx * d_bollard
                by = cy + ry * ub + fy * d_bollard
                # Safety checks: never place a bollard inside water, buildings, or another road's driving/biking lane
                if water_idx and _point_near_polys(bx, by, water_idx, cfg.water_clearance_m):
                    continue
                if bldg_idx and _point_near_polys(bx, by, bldg_idx, cfg.building_clearance_m + 0.15):
                    continue
                wb = _query_wp(bx, by, base_z)
                if wb is not None and int(wb.road_id) != site.road_id and _lane_type_name(wb) in ("Driving", "Biking"):
                    continue

                _emit_european_bollard(
                    body_verts, body_tris, body_norms, body_uvs,
                    band_verts, band_tris, band_norms, band_uvs,
                    bx, by, z_deck, cfg,
                )
                pos = (bx, by, z_deck)
                site.bollard_positions.append(pos)
                all_bollard_positions.append(pos)

    # Write batched .cmesh files and assemble carla-map.json layer entries
    layers_out: list[dict[str, Any]] = []
    walkable_out: list[tuple[list[tuple[float, float, float]], list[tuple[int, int, int]], str]] = []
    out_dir = Path(output_dir) if output_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    if apron_verts and apron_tris:
        if out_dir is not None and write_cmesh_file is not None:
            write_cmesh_file(
                out_dir / "osm_dead_end_aprons.cmesh",
                apron_verts, apron_tris, apron_norms, apron_uvs,
            )
        layers_out.append({
            "name": "OSM_DeadEnd_Aprons",
            "mesh_file": "Meshes/osm_dead_end_aprons.cmesh",
            "semantic_label": "Sidewalks",
            "material_preset": cfg.apron_material_preset,
            "enable_collision": True,
        })
        walkable_out.append((apron_verts, apron_tris, "sidewalk"))

    if curb_verts and curb_tris:
        if out_dir is not None and write_cmesh_file is not None:
            write_cmesh_file(
                out_dir / "osm_dead_end_curbs.cmesh",
                curb_verts, curb_tris, curb_norms, curb_uvs,
            )
        layers_out.append({
            "name": "OSM_DeadEnd_Curbs",
            "mesh_file": "Meshes/osm_dead_end_curbs.cmesh",
            "semantic_label": "Sidewalks",
            "material_preset": "custom_pbr",
            "material_params": mat_params["curb"],
            "enable_collision": True,
        })

    if body_verts and body_tris:
        if out_dir is not None and write_cmesh_file is not None:
            write_cmesh_file(
                out_dir / "osm_dead_end_bollards_body.cmesh",
                body_verts, body_tris, body_norms, body_uvs,
            )
        layers_out.append({
            "name": "OSM_DeadEnd_Bollards_Body",
            "mesh_file": "Meshes/osm_dead_end_bollards_body.cmesh",
            "semantic_label": "Poles",
            "material_preset": "custom_pbr",
            "material_params": mat_params["body"],
            "enable_collision": True,
        })

    if band_verts and band_tris:
        if out_dir is not None and write_cmesh_file is not None:
            write_cmesh_file(
                out_dir / "osm_dead_end_bollards_band.cmesh",
                band_verts, band_tris, band_norms, band_uvs,
            )
        layers_out.append({
            "name": "OSM_DeadEnd_Bollards_Band",
            "mesh_file": "Meshes/osm_dead_end_bollards_band.cmesh",
            "semantic_label": "Poles",
            "material_preset": "custom_pbr",
            "material_params": mat_params["band"],
            "enable_collision": False,
        })

    # Optional Placements manifest for inspect / downstream tooling
    if placements_dir is not None:
        pdir = Path(placements_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "enabled": True,
            "sites_count": len(sites),
            "bollards_count": len(all_bollard_positions),
            "sites": [
                {
                    "road_id": s.road_id,
                    "road_name": s.road_name,
                    "end": s.end_name,
                    "target_road_id": s.target_road_id,
                    "cross_angle_deg": round(s.cross_angle_deg, 1),
                    "median_gap_m": round(s.median_gap_m, 2),
                    "center_xy": [round(s.center_xy[0], 2), round(s.center_xy[1], 2)],
                    "bollards": [[round(p[0], 2), round(p[1], 2), round(p[2], 3)] for p in s.bollard_positions],
                }
                for s in sites
            ],
        }
        (pdir / "dead_end_bollards.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "layers": layers_out,
        "walkable_surfaces": walkable_out,
        "apron_polygons": apron_polygons,
        "bollard_positions": all_bollard_positions,
        "sites": sites,
        "mesh_data": {
            "apron": {"verts": apron_verts, "tris": apron_tris, "norms": apron_norms},
            "curb": {"verts": curb_verts, "tris": curb_tris, "norms": curb_norms},
            "bollard_body": {"verts": body_verts, "tris": body_tris, "norms": body_norms},
            "bollard_band": {"verts": band_verts, "tris": band_tris, "norms": band_norms},
        },
        "metrics": {
            "enabled": True,
            "sites_detected": len(sites),
            "aprons_generated": aprons_generated,
            "curbs_generated": curbs_generated,
            "bollards_placed": len(all_bollard_positions),
            "apron_vertices": len(apron_verts),
            "apron_triangles": len(apron_tris),
            "curb_vertices": len(curb_verts),
            "curb_triangles": len(curb_tris),
            "bollard_vertices": len(body_verts) + len(band_verts),
            "bollard_triangles": len(body_tris) + len(band_tris),
        },
    }
