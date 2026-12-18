#!/usr/bin/env python3
"""
Procedural 3D Sidewalk Curbs Engine for CARLA Map Maker.

Generates photorealistic, watertight 3D concrete/stone curbs along all elevated
sidewalk edges from OpenDRIVE and OpenStreetMap road networks:
  - Inner Curb (Roadway / Cycleway facing):
      * 16cm top stone surface (DIN 483 / European curb stone standard)
      * 3cm 45-degree beveled chamfer
      * Vertical curb face dropping from sidewalk height (+15.24cm) to gutter level
      * 25-32cm gutter channel sealing the road/cycleway asphalt seam
      * Submerged foundation drop anchoring 8cm below ground to prevent any see-through gaps
  - Outer Curb (Terrain / Lawn / Plaza facing):
      * 12cm horizontal stone border
      * Vertical foundation skirt dropping 8cm into ground
  - Transverse End Caps:
      * Watertight closing caps at sidewalk run endpoints and pedestrian junctions
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence
import xml.etree.ElementTree as ET

try:
    import carla
except ImportError:
    carla = None

try:
    from Util.MapBuilder.cmesh import write_cmesh_file, read_cmesh_file
except ImportError:
    try:
        from cmesh import write_cmesh_file, read_cmesh_file
    except ImportError:
        write_cmesh_file = None  # type: ignore[assignment]
        read_cmesh_file = None   # type: ignore[assignment]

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
class CurbRunPoint:
    s: float
    x: float
    y: float
    z: float
    lane_width: float
    inner_ux: float
    inner_uy: float


@dataclass
class CurbConfig:
    enabled: bool = True
    inner_curbs: bool = True
    outer_curbs: bool = True
    curb_top_width: float = 0.16       # 16cm top stone width
    outer_border_width: float = 0.12   # 12cm outer rim width
    gutter_width: float = 0.32         # 32cm gutter channel towards roadway
    chamfer_size: float = 0.03         # 3cm 45 deg chamfer bevel
    curb_elevation: float = 0.155      # Sidewalk top offset (+15.5cm)
    gutter_elevation: float = 0.012    # Gutter channel offset (+1.2cm above road)
    submerge_depth: float = 0.08       # Foundation drop depth (-8cm below road)
    step: float = 0.5                  # Longitudinal sampling interval (meters)
    material_preset: str = "custom_pbr"


GRANITE_CURB_MATERIAL_PARAMS: dict[str, Any] = {
    "albedo_texture_path": "Textures/curb_granite.png",
    "normal_texture_path": "Textures/curb_granite_normal.png",
    "base_color": [210, 208, 204],
    "roughness": 0.90,
    "metallic": 0.0,
    "specular": 0.35,
}


def generate_granite_curb_textures(
    albedo_path: Path | str,
    normal_path: Path | str,
    size: int = 512,
) -> tuple[Path, Path]:
    """
    Generates seamless 512x512 cut-granite curbstone PBR textures (albedo + normal):
      - U axis runs along the curb length (0..1 = 2.0 m -> two 1.0 m granite blocks
        separated by recessed dark mortar joints).
      - V axis runs across the curb profile faces.
      - Multi-octave mineral grain, weathering mottling, and subtle normal relief.
    """
    import numpy as np
    from PIL import Image, ImageFilter

    albedo_out = Path(albedo_path)
    normal_out = Path(normal_path)
    albedo_out.parent.mkdir(parents=True, exist_ok=True)
    normal_out.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    W = H = int(size)

    def _tile_noise(scale_x: int, scale_y: int, amp: float) -> np.ndarray:
        g = rng.normal(0.0, amp, (scale_y, scale_x)).astype(np.float32)
        img = Image.fromarray(np.clip(g * 0.5 + 128.0, 0, 255).astype(np.uint8))
        img = img.resize((W, H), Image.Resampling.BICUBIC)
        return (np.asarray(img, dtype=np.float32) - 128.0) * 2.0

    base = np.full((H, W), 148.0, dtype=np.float32)
    base += _tile_noise(8, 8, 12.0)       # broad weathering mottling
    base += _tile_noise(32, 32, 9.0)      # medium concrete/granite variation
    base += _tile_noise(128, 128, 7.5)    # coarse granite grain
    base += rng.normal(0.0, 11.0, (H, W)).astype(np.float32)  # quartz/biotite flecks

    # Two 1.0 m cut-granite blocks per U=1.0 tile -> mortar seams at x=0 and x=W//2
    joint_scale = max(1, W // 512)
    for jx in (0, W // 2):
        for dx in range(-4 * joint_scale, 5 * joint_scale):
            col = (jx + dx) % W
            adx = abs(dx) / float(joint_scale)
            if adx <= 1.2:
                base[:, col] -= 52.0
            elif adx <= 2.2:
                base[:, col] -= 22.0
            elif adx <= 3.2:
                base[:, col] += 6.0

    r = np.clip(base * 1.01 + rng.normal(0.0, 2.5, (H, W)), 45, 225)
    g = np.clip(base * 1.00 + rng.normal(0.0, 2.5, (H, W)), 45, 225)
    b = np.clip(base * 0.97 + rng.normal(0.0, 2.5, (H, W)), 45, 225)
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    Image.fromarray(rgb).save(albedo_out)

    h_img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(radius=0.8)
    )
    hf = np.asarray(h_img, dtype=np.float32)
    gx = (np.roll(hf, -1, axis=1) - np.roll(hf, 1, axis=1)) * 0.65
    gy = (np.roll(hf, -1, axis=0) - np.roll(hf, 1, axis=0)) * 0.65
    gz = np.full_like(hf, 28.0)
    nlen = np.sqrt(gx * gx + gy * gy + gz * gz)
    nx = (-gx / nlen * 0.5 + 0.5) * 255.0
    ny = (-gy / nlen * 0.5 + 0.5) * 255.0
    nz = (gz / nlen * 0.5 + 0.5) * 255.0
    norm_rgb = np.stack([nx, ny, nz], axis=-1).clip(0, 255).astype(np.uint8)
    Image.fromarray(norm_rgb).save(normal_out)

    return albedo_out, normal_out


def _dist_pt_seg(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _dist_pt_polyline(px: float, py: float, poly: Sequence[tuple[float, float]]) -> float:
    d_min = 1e9
    for i in range(len(poly) - 1):
        d = _dist_pt_seg(px, py, poly[i][0], poly[i][1], poly[i + 1][0], poly[i + 1][1])
        if d < d_min:
            d_min = d
    return d_min


def simplify_curb_run(
    run: Sequence[CurbRunPoint],
    tol_xy: float = 0.02,
    tol_z: float = 0.01,
    max_angle_deg: float = 2.0,
) -> list[CurbRunPoint]:
    """
    Adaptive Douglas-Peucker simplification for a continuous sidewalk curb run.

    Collapses redundant collinear samples on straight sidewalk sections while
    preserving curved corners, lane-width tapers, and grade changes within
    tight geometric tolerances (`tol_xy` for both inner and outer sidewalk
    edges, `tol_z` for elevation, and `max_angle_deg` for curb normal rotation).
    """
    n = len(run)
    if n <= 2:
        return list(run)

    # Precompute inner/outer 2D edge coordinates for fast deviation checks
    in_xy = [(p.x + 0.5 * p.lane_width * p.inner_ux, p.y + 0.5 * p.lane_width * p.inner_uy) for p in run]
    out_xy = [(p.x - 0.5 * p.lane_width * p.inner_ux, p.y - 0.5 * p.lane_width * p.inner_uy) for p in run]
    cos_tol = math.cos(math.radians(max_angle_deg))
    tol_xy2 = tol_xy * tol_xy

    keep = [False] * n
    keep[0] = True
    keep[n - 1] = True

    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a <= 1:
            continue
        pa, pb = run[a], run[b]
        ds = pb.s - pa.s
        inv_ds = (1.0 / ds) if ds > 1e-6 else 0.0

        iax, iay = in_xy[a]
        ibx, iby = in_xy[b]
        oax, oay = out_xy[a]
        obx, oby = out_xy[b]

        max_err = -1.0
        split_idx = -1

        for k in range(a + 1, b):
            pk = run[k]
            t = (pk.s - pa.s) * inv_ds if inv_ds > 0.0 else (k - a) / (b - a)

            # Inner curb edge deviation from linear interpolation
            ex_in = in_xy[k][0] - (iax + t * (ibx - iax))
            ey_in = in_xy[k][1] - (iay + t * (iby - iay))
            d2_in = ex_in * ex_in + ey_in * ey_in

            # Outer curb edge deviation (automatically catches width tapers)
            ex_out = out_xy[k][0] - (oax + t * (obx - oax))
            ey_out = out_xy[k][1] - (oay + t * (oby - oay))
            d2_out = ex_out * ex_out + ey_out * ey_out

            # Elevation deviation
            dz = abs(pk.z - (pa.z + t * (pb.z - pa.z)))

            # Normal rotation deviation
            nx = pa.inner_ux + t * (pb.inner_ux - pa.inner_ux)
            ny = pa.inner_uy + t * (pb.inner_uy - pa.inner_uy)
            nlen = math.hypot(nx, ny)
            ndot = ((pk.inner_ux * nx + pk.inner_uy * ny) / nlen) if nlen > 1e-6 else 1.0

            exceeds = (d2_in > tol_xy2) or (d2_out > tol_xy2) or (dz > tol_z) or (ndot < cos_tol)
            if exceeds:
                # Normalized error metric for choosing the worst split vertex
                err = max(
                    math.sqrt(max(d2_in, d2_out)) / max(tol_xy, 1e-6),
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

    return [run[i] for i in range(n) if keep[i]]


def extract_sidewalk_curb_runs(
    carla_map: Any,
    xodr_xml_content: str,
    step: float = 0.5,
    cycleways: list[Any] | None = None,
) -> list[list[CurbRunPoint]]:
    """
    Extracts continuous runs of sidewalk edge sample points from OpenDRIVE,
    ensuring that no curb or gutter encroaches on active cycleway corridors.
    """
    if carla_map is None:
        return []

    cyc_corridors: list[tuple[list[tuple[float, float]], float]] = []
    if cycleways:
        for c in cycleways:
            nodes = (
                c.nodes_carla
                if hasattr(c, "nodes_carla")
                else (c.get("nodes_carla", []) if isinstance(c, dict) else [])
            )
            w = (
                c.width_m
                if hasattr(c, "width_m")
                else (c.get("width_m", 2.0) if isinstance(c, dict) else 2.0)
            )
            if len(nodes) >= 2:
                cyc_corridors.append(([(float(n[0]), float(n[1])) for n in nodes], float(w) * 0.5))

    root = ET.fromstring(xodr_xml_content)
    runs: list[list[CurbRunPoint]] = []

    for road in root.findall("road"):
        rid = int(road.get("id", "0"))
        length = float(road.get("length", "0.0"))
        if length < 2.0:
            continue

        lanes_elem = road.find("lanes")
        if lanes_elem is None:
            continue

        for side in ("left", "right"):
            side_elem = lanes_elem.find(f"laneSection/{side}")
            if side_elem is None:
                continue

            for lane in side_elem.findall("lane"):
                if lane.get("type") != "sidewalk":
                    continue
                lid = int(lane.get("id", "0"))

                num_steps = int(math.ceil(length / step))
                pts: list[CurbRunPoint] = []
                for i in range(num_steps + 1):
                    s = min(float(i * step), length)
                    wp = carla_map.get_waypoint_xodr(rid, lid, s)
                    if not wp or wp.lane_width < 0.1:
                        continue

                    loc = wp.transform.location
                    w = wp.lane_width

                    # Calculate unit vector towards inner adjacent lane (roadway center)
                    inner_lid = lid + 1 if lid < 0 else lid - 1
                    if inner_lid == 0:
                        # Sidewalk borders the OpenDRIVE center line (e.g. one-way road with
                        # left sidewalk at id=+1 and driving lanes at id=-1,-2,...):
                        # look across lane 0 to the opposing lane id.
                        inner_lid = -1 if lid > 0 else 1
                    wp_in = carla_map.get_waypoint_xodr(rid, inner_lid, s)

                    if wp_in:
                        vx = wp_in.transform.location.x - loc.x
                        vy = wp_in.transform.location.y - loc.y
                        vlen = math.hypot(vx, vy)
                        ux, uy = (vx / vlen, vy / vlen) if vlen > 0.0 else (0.0, 0.0)
                    else:
                        # In CARLA RHT, wp.transform.rotation.yaw is already reversed 180 deg
                        # for left lanes (lid > 0), so the roadway interior is always to the
                        # left of wp's forward vector: (+sin(yaw), -cos(yaw)).
                        yaw = math.radians(wp.transform.rotation.yaw)
                        ux = math.sin(yaw)
                        uy = -math.cos(yaw)

                    # Check if sidewalk inner edge or gutter encroaches on any cycleway corridor
                    if cyc_corridors:
                        in_x = loc.x + 0.5 * w * ux
                        in_y = loc.y + 0.5 * w * uy
                        gut_x = in_x + 0.32 * ux
                        gut_y = in_y + 0.32 * uy
                        encroaching = False
                        for poly, r_cyc in cyc_corridors:
                            if _dist_pt_polyline(in_x, in_y, poly) < (r_cyc - 0.05) or \
                               _dist_pt_polyline(gut_x, gut_y, poly) < (r_cyc - 0.05):
                                encroaching = True
                                break
                        if encroaching:
                            continue

                    pts.append(
                        CurbRunPoint(
                            s=s,
                            x=loc.x,
                            y=loc.y,
                            z=loc.z,
                            lane_width=w,
                            inner_ux=ux,
                            inner_uy=uy,
                        )
                    )

                if len(pts) < 2:
                    continue

                # Partition into continuous runs
                curr_run = [pts[0]]
                for k in range(1, len(pts)):
                    if pts[k].s - pts[k - 1].s <= (step * 2.5):
                        curr_run.append(pts[k])
                    else:
                        if len(curr_run) >= 2:
                            runs.append(curr_run)
                        curr_run = [pts[k]]
                if len(curr_run) >= 2:
                    runs.append(curr_run)

    return runs


def build_sidewalk_curbs_geometry(
    runs: list[list[CurbRunPoint]],
    config: CurbConfig | None = None,
) -> dict[str, Any]:
    """
    Builds 3D mesh geometry for inner curbs, outer curbs, and end caps.
    Returns vertices, triangles, normals, uvs, and audit metrics.
    """
    if config is None:
        config = CurbConfig()

    all_verts: list[tuple[float, float, float]] = []
    all_tris: list[tuple[int, int, int]] = []
    all_norms: list[tuple[float, float, float]] = []
    all_uvs: list[tuple[float, float]] = []

    W_curb_top = config.curb_top_width
    W_gutter = config.gutter_width
    B = config.chamfer_size
    z_top_off = config.curb_elevation
    z_gut_off = config.gutter_elevation
    z_bot_off = -config.submerge_depth
    W_outer = config.outer_border_width

    total_curb_length = 0.0
    inner_curbs_count = 0
    outer_curbs_count = 0

    def _append_oriented_quad(
        q0: tuple[float, float, float],
        q1: tuple[float, float, float],
        q2: tuple[float, float, float],
        q3: tuple[float, float, float],
        norm: tuple[float, float, float],
        uv_list: list[tuple[float, float]],
    ) -> None:
        """Appends a quad with UE left-handed CW winding matching `norm` (never back-face culled)."""
        b_idx = len(all_verts)
        all_verts.extend([q0, q1, q2, q3])
        all_norms.extend([norm] * 4)
        all_uvs.extend(uv_list)
        # UE front-face normal for (q0, q1, q2) is Cross(q2 - q0, q1 - q0)
        e1x, e1y, e1z = q2[0] - q0[0], q2[1] - q0[1], q2[2] - q0[2]
        e2x, e2y, e2z = q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]
        fx = e1y * e2z - e1z * e2y
        fy = e1z * e2x - e1x * e2z
        fz = e1x * e2y - e1y * e2x
        dot = fx * norm[0] + fy * norm[1] + fz * norm[2]
        if dot >= 0.0:
            all_tris.append((b_idx, b_idx + 1, b_idx + 2))
            all_tris.append((b_idx, b_idx + 2, b_idx + 3))
        else:
            all_tris.append((b_idx, b_idx + 2, b_idx + 1))
            all_tris.append((b_idx, b_idx + 3, b_idx + 2))

    def _append_oriented_strip(
        edge_a: list[tuple[float, float, float]],
        edge_b: list[tuple[float, float, float]],
        norms: list[tuple[float, float, float]],
        uv_a: list[tuple[float, float]],
        uv_b: list[tuple[float, float]],
    ) -> None:
        """Appends a shared-vertex quad strip with per-quad UE CW winding matching `norms`."""
        m = len(edge_a)
        if m < 2:
            return
        base_idx = len(all_verts)
        for i in range(m):
            all_verts.append(edge_a[i])
            all_verts.append(edge_b[i])
            all_norms.append(norms[i])
            all_norms.append(norms[i])
            all_uvs.append(uv_a[i])
            all_uvs.append(uv_b[i])

        for i in range(m - 1):
            i0 = base_idx + 2 * i      # a0
            i1 = base_idx + 2 * i + 1  # b0
            i2 = base_idx + 2 * i + 3  # b1
            i3 = base_idx + 2 * i + 2  # a1
            q0, q1, q2 = edge_a[i], edge_b[i], edge_b[i + 1]
            # Midpoint normal of this quad
            nx = norms[i][0] + norms[i + 1][0]
            ny = norms[i][1] + norms[i + 1][1]
            nz = norms[i][2] + norms[i + 1][2]
            e1x, e1y, e1z = q2[0] - q0[0], q2[1] - q0[1], q2[2] - q0[2]
            e2x, e2y, e2z = q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]
            fx = e1y * e2z - e1z * e2y
            fy = e1z * e2x - e1x * e2z
            fz = e1x * e2y - e1y * e2x
            if (fx * nx + fy * ny + fz * nz) >= 0.0:
                all_tris.append((i0, i1, i2))
                all_tris.append((i0, i2, i3))
            else:
                all_tris.append((i0, i2, i1))
                all_tris.append((i0, i3, i2))

    for raw_run in runs:
        if len(raw_run) < 2:
            continue
        run = simplify_curb_run(raw_run)
        N = len(run)
        if N < 2:
            continue

        run_len = run[-1].s - run[0].s
        total_curb_length += run_len

        up_norms = [(0.0, 0.0, 1.0)] * N

        # ---------------------------------------------------------------------
        # 1. Inner Curb (Roadway / Cycleway facing) — 5 shared-vertex strips
        # ---------------------------------------------------------------------
        if config.inner_curbs:
            inner_curbs_count += 1
            p_gut_out: list[tuple[float, float, float]] = []
            p_gut_drop: list[tuple[float, float, float]] = []
            p_gut_in: list[tuple[float, float, float]] = []
            p_cham_bot: list[tuple[float, float, float]] = []
            p_cham_top: list[tuple[float, float, float]] = []
            p_back_top: list[tuple[float, float, float]] = []
            in_norms: list[tuple[float, float, float]] = []
            cham_norms: list[tuple[float, float, float]] = []
            u_vals: list[float] = []

            curb_overhang = 0.015  # 1.5cm outward overhang wraps OpenDRIVE sidewalk edge cleanly
            back_in = max(0.02, W_curb_top - curb_overhang)
            face_out = curb_overhang + B  # 4.5cm outward vertical face below 45-deg chamfer

            for p in run:
                in_x = p.x + 0.5 * p.lane_width * p.inner_ux
                in_y = p.y + 0.5 * p.lane_width * p.inner_uy
                zt = p.z + z_top_off
                zg = p.z + z_gut_off
                zb = p.z + z_bot_off

                p_gut_out.append((in_x + W_gutter * p.inner_ux, in_y + W_gutter * p.inner_uy, zg))
                p_gut_drop.append((in_x + W_gutter * p.inner_ux, in_y + W_gutter * p.inner_uy, zb))
                p_gut_in.append((in_x + face_out * p.inner_ux, in_y + face_out * p.inner_uy, zg))
                p_cham_bot.append((in_x + face_out * p.inner_ux, in_y + face_out * p.inner_uy, zt - B))
                p_cham_top.append((in_x + curb_overhang * p.inner_ux, in_y + curb_overhang * p.inner_uy, zt))
                p_back_top.append((in_x - back_in * p.inner_ux, in_y - back_in * p.inner_uy, zt))
                in_norms.append((p.inner_ux, p.inner_uy, 0.0))
                cham_norms.append((p.inner_ux * 0.7071, p.inner_uy * 0.7071, 0.7071))
                u_vals.append(p.s * 0.5)

            uv0 = [(u, 0.0) for u in u_vals]
            # Face 1: Gutter Channel
            _append_oriented_strip(p_gut_out, p_gut_in, up_norms, uv0, [(u, 0.5) for u in u_vals])
            # Gutter Outer Submerged Drop
            _append_oriented_strip(p_gut_drop, p_gut_out, in_norms, uv0, [(u, 0.2) for u in u_vals])
            # Face 2: Vertical Curb Face
            _append_oriented_strip(p_gut_in, p_cham_bot, in_norms, uv0, [(u, 0.8) for u in u_vals])
            # Face 3: Beveled Chamfer (45 deg)
            _append_oriented_strip(p_cham_bot, p_cham_top, cham_norms, uv0, [(u, 0.2) for u in u_vals])
            # Face 4: Horizontal Top Stone Surface
            _append_oriented_strip(p_cham_top, p_back_top, up_norms, uv0, [(u, 0.5) for u in u_vals])

        # ---------------------------------------------------------------------
        # 2. Outer Sidewalk Foundation Skirt (building/apron side — NO top curb strip)
        # ---------------------------------------------------------------------
        if config.outer_curbs:
            outer_curbs_count += 1
            p_out_bot: list[tuple[float, float, float]] = []
            p_out_top: list[tuple[float, float, float]] = []
            out_norms: list[tuple[float, float, float]] = []
            u_vals_o: list[float] = []

            for p in run:
                vx, vy = -p.inner_ux, -p.inner_uy
                out_x = p.x + 0.5 * p.lane_width * vx
                out_y = p.y + 0.5 * p.lane_width * vy
                # Tuck top of vertical skirt 4mm below sidewalk/apron top so no dark line shows on pavement
                zt_skirt = p.z + z_top_off - 0.004
                zb = p.z + z_bot_off

                p_out_bot.append((out_x, out_y, zb))
                p_out_top.append((out_x, out_y, zt_skirt))
                out_norms.append((vx, vy, 0.0))
                u_vals_o.append(p.s * 0.5)

            uv0_o = [(u, 0.0) for u in u_vals_o]
            # Vertical Foundation Skirt Dropping into Ground (prevents floating outer edges without apron)
            _append_oriented_strip(p_out_bot, p_out_top, out_norms, uv0_o, [(u, 1.0) for u in u_vals_o])

        # ---------------------------------------------------------------------
        # 3. Transverse End Caps (Watertight run ends — vertical, flush with curb face)
        # ---------------------------------------------------------------------
        curb_overhang_cap = 0.015
        for endpoint, neighbor, is_start in [(run[0], run[1], True), (run[-1], run[-2], False)]:
            xe, ye, ze, we = endpoint.x, endpoint.y, endpoint.z, endpoint.lane_width
            uxe, uye = endpoint.inner_ux, endpoint.inner_uy
            vxe, vye = -uxe, -uye
            in_x, in_y = xe + 0.5 * we * uxe, ye + 0.5 * we * uye
            out_x, out_y = xe + 0.5 * we * vxe, ye + 0.5 * we * vye
            z_te = ze + z_top_off
            z_ge = ze + z_gut_off
            z_be = ze + z_bot_off

            # Main vertical sidewalk/curb end-cap flush with curb top overhang (no diagonal fin over gutter!)
            p_in_bot = (in_x + curb_overhang_cap * uxe, in_y + curb_overhang_cap * uye, z_be)
            p_in_top = (in_x + curb_overhang_cap * uxe, in_y + curb_overhang_cap * uye, z_te)
            p_out_top = (out_x, out_y, z_te - 0.004)
            p_out_bot = (out_x, out_y, z_be)

            # Outward longitudinal normal points away from neighbor
            tx = xe - neighbor.x
            ty = ye - neighbor.y
            tlen = math.hypot(tx, ty)
            norm_cap = (tx / tlen, ty / tlen, 0.0) if tlen > 1e-6 else ((-uye, uxe, 0.0) if is_start else (uye, -uxe, 0.0))
            _append_oriented_quad(
                p_in_bot, p_in_top, p_out_top, p_out_bot,
                norm_cap,
                [(0.0, 0.0), (0.0, 0.5), (we * 0.5, 0.5), (we * 0.5, 0.0)],
            )
            # Low-profile vertical gutter end-cap (flush at gutter height z_ge, never protrudes above road)
            if config.inner_curbs:
                p_gut_out_bot = (in_x + W_gutter * uxe, in_y + W_gutter * uye, z_be)
                p_gut_out_top = (in_x + W_gutter * uxe, in_y + W_gutter * uye, z_ge)
                p_gut_in_top = (in_x + curb_overhang_cap * uxe, in_y + curb_overhang_cap * uye, z_ge)
                _append_oriented_quad(
                    p_gut_out_bot, p_gut_out_top, p_gut_in_top, p_in_bot,
                    norm_cap,
                    [(0.0, 0.0), (0.0, 0.2), (W_gutter * 0.5, 0.2), (W_gutter * 0.5, 0.0)],
                )

    metrics = {
        "sidewalk_runs": len(runs),
        "total_curb_length_m": round(total_curb_length, 2),
        "inner_curbs_count": inner_curbs_count,
        "outer_curbs_count": outer_curbs_count,
        "vertices_count": len(all_verts),
        "triangles_count": len(all_tris),
    }

    return {
        "vertices": all_verts,
        "triangles": all_tris,
        "normals": all_norms,
        "uvs": all_uvs,
        "metrics": metrics,
    }


def generate_sidewalk_curbs_mesh(
    carla_map: Any,
    xodr_xml_content: str,
    output_cmesh_path: Path | str | None = None,
    config: CurbConfig | None = None,
    cycleways: list[Any] | None = None,
) -> dict[str, Any]:
    """
    High-level generator: extracts sidewalk runs, generates 3D geometry,
    and optionally writes out a .cmesh file.
    """
    runs = extract_sidewalk_curb_runs(
        carla_map,
        xodr_xml_content,
        step=config.step if config else 0.5,
        cycleways=cycleways,
    )

    geom = build_sidewalk_curbs_geometry(runs, config=config)

    if output_cmesh_path is not None and geom["vertices"] and write_cmesh_file is not None:
        p = Path(output_cmesh_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_cmesh_file(
            p,
            vertices=geom["vertices"],
            triangles=geom["triangles"],
            normals=geom["normals"],
            uvs=geom["uvs"],
        )

    return geom


def audit_curb_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Formats and structures curb metrics for serialization into Placements/curbs.json."""
    return {
        "version": "1.0",
        "feature": "osm_curbs",
        "counts": {
            "sidewalk_runs": metrics.get("sidewalk_runs", 0),
            "total_length_m": metrics.get("total_curb_length_m", 0.0),
            "inner_curbs": metrics.get("inner_curbs_count", 0),
            "outer_curbs": metrics.get("outer_curbs_count", 0),
        },
        "mesh": {
            "vertices": metrics.get("vertices_count", 0),
            "triangles": metrics.get("triangles_count", 0),
        },
    }
