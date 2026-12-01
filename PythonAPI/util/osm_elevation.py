#!/usr/bin/env python3
"""
Global 3D Elevation & Digital Elevation Model (DEM) Engine for CARLA Map Maker.

Extracts real elevation (`ele`) tags from OpenStreetMap (OSM) nodes and buildings,
computes a centered map datum `z_ref`, constructs a smooth bridge-excluding 2D ground
DEM surface (with recessed river channels and horizontal water levels), and fits
C1-smooth, overshoot-free cubic Hermite `<elevationProfile>` curves for OpenDRIVE.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Sequence
import xml.etree.ElementTree as ET

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None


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


def _simplify_sz_polyline(
    s_vals: Sequence[float],
    z_vals: Sequence[float],
    tol_z: float = 0.02,
) -> tuple[list[float], list[float]]:
    """Douglas-Peucker simplification in (s, z) space keeping exact start and end points."""
    n = len(s_vals)
    if n <= 2:
        return list(s_vals), list(z_vals)

    keep = [False] * n
    keep[0] = True
    keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 <= i0 + 1:
            continue
        s0, z0 = s_vals[i0], z_vals[i0]
        s1, z1 = s_vals[i1], z_vals[i1]
        ds = s1 - s0
        max_err = -1.0
        max_idx = -1
        for k in range(i0 + 1, i1):
            t = (s_vals[k] - s0) / ds if ds > 1e-6 else 0.0
            z_lin = z0 + t * (z1 - z0)
            err = abs(z_vals[k] - z_lin)
            if err > max_err:
                max_err = err
                max_idx = k
        if max_err > tol_z and max_idx > i0:
            keep[max_idx] = True
            stack.append((i0, max_idx))
            stack.append((max_idx, i1))

    out_s = [s_vals[i] for i in range(n) if keep[i]]
    out_z = [z_vals[i] for i in range(n) if keep[i]]
    return out_s, out_z


def fit_elevation_profile_xml(
    s_vals: Sequence[float],
    z_vals: Sequence[float],
    total_len: float,
    tol_z: float = 0.02,
    max_grade: float = 0.12,
    start_slope: float | None = None,
    end_slope: float | None = None,
) -> list[str]:
    """
    Fits a C1-smooth, monotone (overshoot-free) Fritsch-Carlson cubic Hermite OpenDRIVE
    `<elevationProfile>` from arc-length samples `(s_vals, z_vals)` over `[0, total_len]`.

    Endpoints `z_vals[0]` and `z_vals[-1]` are preserved exactly for seamless C0 road joins.
    Returns a list of `<elevation s="..." a="..." b="..." c="..." d="..." />` XML strings.
    """
    if not s_vals or not z_vals or len(s_vals) != len(z_vals) or total_len <= 1e-4:
        return ['<elevation s="0.000000" a="0.000000" b="0.000000" c="0.000000" d="0.000000" />']

    # Normalize & deduplicate s in [0, total_len]
    clean_s: list[float] = [0.0]
    clean_z: list[float] = [float(z_vals[0])]
    for s_raw, z_raw in zip(s_vals[1:], z_vals[1:]):
        s_cl = max(0.0, min(total_len, float(s_raw)))
        if s_cl - clean_s[-1] < 0.05:
            continue
        clean_s.append(s_cl)
        clean_z.append(float(z_raw))
    if total_len - clean_s[-1] < 0.05 and len(clean_s) >= 2:
        clean_s[-1] = total_len
        clean_z[-1] = float(z_vals[-1])
    elif clean_s[-1] < total_len:
        clean_s.append(total_len)
        clean_z.append(float(z_vals[-1]))

    # Gentle 3-point distance-weighted smoothing of interior samples (endpoints locked exact)
    if len(clean_z) >= 3:
        smoothed = list(clean_z)
        for i in range(1, len(clean_z) - 1):
            d_l = max(0.2, clean_s[i] - clean_s[i - 1])
            d_r = max(0.2, clean_s[i + 1] - clean_s[i])
            z_interp = clean_z[i - 1] + (clean_z[i + 1] - clean_z[i - 1]) * (d_l / (d_l + d_r))
            smoothed[i] = 0.65 * clean_z[i] + 0.35 * z_interp
        clean_z = smoothed

    # Simplify nearly-collinear points
    ks, kz = _simplify_sz_polyline(clean_s, clean_z, tol_z=tol_z)

    # Constant flat road shortcut
    z_span = max(kz) - min(kz)
    if z_span < 1e-4 and start_slope is None and end_slope is None:
        return [f'<elevation s="0.000000" a="{kz[0]:.6f}" b="0.000000" c="0.000000" d="0.000000" />']

    m = len(ks)
    if m < 2:
        return [f'<elevation s="0.000000" a="{kz[0]:.6f}" b="0.000000" c="0.000000" d="0.000000" />']

    # Compute secant slopes delta_i
    h = [max(1e-4, ks[i + 1] - ks[i]) for i in range(m - 1)]
    delta = [max(-max_grade, min(max_grade, (kz[i + 1] - kz[i]) / h[i])) for i in range(m - 1)]

    # Fritsch-Carlson monotone cubic Hermite tangents (zero overshoot!)
    tangents = [0.0] * m
    tangents[0] = delta[0] if start_slope is None else max(-max_grade, min(max_grade, float(start_slope)))
    tangents[-1] = delta[-1] if end_slope is None else max(-max_grade, min(max_grade, float(end_slope)))
    for i in range(1, m - 1):
        if delta[i - 1] * delta[i] <= 0.0:
            tangents[i] = 0.0
        else:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            tangents[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])

    # Fritsch-Carlson overshoot radius clamp
    for i in range(m - 1):
        di = delta[i]
        if abs(di) < 1e-7:
            tangents[i] = 0.0
            tangents[i + 1] = 0.0
        else:
            alpha = tangents[i] / di
            beta = tangents[i + 1] / di
            r2 = alpha * alpha + beta * beta
            if r2 > 9.0:
                tau = 3.0 / math.sqrt(r2)
                tangents[i] = tau * alpha * di
                tangents[i + 1] = tau * beta * di

    xml_lines: list[str] = []
    for i in range(m - 1):
        L = h[i]
        z0 = kz[i]
        z1 = kz[i + 1]
        m0 = tangents[i]
        m1 = tangents[i + 1]
        dz_over_L = (z1 - z0) / L
        a = z0
        b = m0
        c = (3.0 * dz_over_L - 2.0 * m0 - m1) / L
        d = (m0 + m1 - 2.0 * dz_over_L) / (L * L)
        # Ensure multi-segment profiles on straight roads trigger LibCarla MeshFactory subdivision
        if m > 2 and abs(c) < 1e-8 and abs(d) < 1e-8:
            c = 1e-7
        xml_lines.append(
            f'<elevation s="{ks[i]:.6f}" a="{a:.6f}" b="{b:.6f}" c="{c:.8f}" d="{d:.10f}" />'
        )
    return xml_lines


def read_xodr_elevation_datum(xodr_xml: str) -> float | None:
    """Reads the saved `<carlaElevationDatum zRef="..." />` from OpenDRIVE XML, if present."""
    if not xodr_xml:
        return None
    try:
        root = ET.fromstring(xodr_xml)
        elem = root.find(".//carlaElevationDatum")
        if elem is not None and elem.get("zRef") is not None:
            return float(elem.get("zRef", "0.0"))
    except Exception:
        pass
    return None


class ElevationModel:
    """
    Continuous 2D ground DEM + water elevation surface built from OSM `ele` tags.

    - Automatically computes a map-centered vertical datum `z_ref` (or uses an explicit one
      matched to the OpenDRIVE `<carlaElevationDatum>`).
    - Excludes elevated `bridge=yes` / `layer>=1` spans from ground DEM interpolation so
      ground terrain smoothly passes *underneath* bridges over rivers/valleys.
    - Computes physically level water elevation `water_z` below surrounding riverbanks.
    """

    def __init__(
        self,
        has_elevation: bool = False,
        z_ref: float = 0.0,
        min_z: float = 0.0,
        max_z: float = 0.0,
        water_z: float = -0.15,
        grid: np.ndarray | None = None,
        water_mask: np.ndarray | None = None,
        bridge_mask: np.ndarray | None = None,
        origin_xy: tuple[float, float] = (0.0, 0.0),
        cell_size: float = 8.0,
        building_z_by_osm_id: dict[str, float] | None = None,
        water_polys_2d: list[list[tuple[float, float]]] | None = None,
    ) -> None:
        self.has_elevation = has_elevation
        self.z_ref = float(z_ref)
        self.min_z = float(min_z)
        self.max_z = float(max_z)
        self.water_z = float(water_z)
        self._grid = grid
        self._water_mask = water_mask
        self._bridge_mask = bridge_mask
        self._ox, self._oy = float(origin_xy[0]), float(origin_xy[1])
        self._cell = float(cell_size)
        self.building_z_by_osm_id: dict[str, float] = building_z_by_osm_id or {}
        self.water_polys_2d: list[list[tuple[float, float]]] = water_polys_2d or []

    @classmethod
    def from_osm(
        cls,
        osm_xml_or_path: str | Path,
        project_xy_fn: Callable[[float, float], tuple[float, float]],
        z_ref_override: float | None = None,
        cell_size: float = 8.0,
        pad_m: float = 200.0,
    ) -> "ElevationModel":
        """Builds an `ElevationModel` from an OSM file/string and 2D `(lat, lon) -> (x, y)` projector."""
        if isinstance(osm_xml_or_path, Path) or (
            isinstance(osm_xml_or_path, str) and not osm_xml_or_path.strip().startswith("<")
        ):
            root = ET.parse(str(osm_xml_or_path)).getroot()
        else:
            root = ET.fromstring(osm_xml_or_path)

        # 1. Parse all nodes (lat, lon, optional ele)
        nodes_xy: dict[str, tuple[float, float]] = {}
        nodes_ele: dict[str, float] = {}
        for n in root.findall("node"):
            nid = n.get("id")
            lat_s, lon_s = n.get("lat"), n.get("lon")
            if not (nid and lat_s and lon_s):
                continue
            x, y = project_xy_fn(float(lat_s), float(lon_s))
            nodes_xy[nid] = (float(x), float(y))
            for t in n.findall("tag"):
                if t.get("k") == "ele":
                    try:
                        nodes_ele[nid] = float(t.get("v", ""))
                    except ValueError:
                        pass
                    break

        # 2. Parse ways: water polygons, bridge polylines, building ele tags
        water_polys: list[list[tuple[float, float]]] = []
        bridge_lines: list[list[tuple[float, float]]] = []
        bldg_raw_ele: dict[str, tuple[float, float, float]] = {}  # way/rel_id -> (cx, cy, abs_ele)
        way_pts_by_id: dict[str, list[tuple[float, float]]] = {}

        for w in root.findall("way"):
            wid = w.get("id", "")
            tags = {t.get("k", ""): t.get("v", "") for t in w.findall("tag")}
            nds = [nd.get("ref", "") for nd in w.findall("nd") if nd.get("ref", "") in nodes_xy]
            if len(nds) < 2:
                continue
            pts = [nodes_xy[r] for r in nds]
            if wid:
                way_pts_by_id[wid] = pts

            nat = tags.get("natural", "").strip().lower()
            ww = tags.get("waterway", "").strip().lower()
            if (nat == "water" or ww == "riverbank") and len(pts) >= 4:
                poly = pts[:-1] if pts[0] == pts[-1] else pts
                if len(poly) >= 3:
                    water_polys.append(poly)

            br = tags.get("bridge", "").strip().lower()
            layer_str = tags.get("layer", "0").strip()
            try:
                layer_val = int(float(layer_str))
            except ValueError:
                layer_val = 0
            if (br and br not in ("no", "false")) or layer_val >= 1:
                if tags.get("highway") or tags.get("railway"):
                    bridge_lines.append(pts)

            if (tags.get("building") or tags.get("building:part")) and "ele" in tags:
                try:
                    b_ele = float(tags["ele"])
                    cx = sum(p[0] for p in pts) / len(pts)
                    cy = sum(p[1] for p in pts) / len(pts)
                    bldg_raw_ele[wid] = (cx, cy, b_ele)
                except ValueError:
                    pass

        for rel in root.findall("relation"):
            rid = rel.get("id", "")
            tags = {t.get("k", ""): t.get("v", "") for t in rel.findall("tag")}
            if (tags.get("building") or tags.get("building:part")) and "ele" in tags:
                outer_pts: list[tuple[float, float]] = []
                for m in rel.findall("member"):
                    if m.get("type") == "way" and m.get("role", "outer") in ("outer", ""):
                        mref = m.get("ref", "")
                        if mref in way_pts_by_id:
                            outer_pts.extend(way_pts_by_id[mref])
                if outer_pts:
                    try:
                        b_ele = float(tags["ele"])
                        cx = sum(p[0] for p in outer_pts) / len(outer_pts)
                        cy = sum(p[1] for p in outer_pts) / len(outer_pts)
                        bldg_raw_ele[rid] = (cx, cy, b_ele)
                        bldg_raw_ele[f"rel:{rid}"] = (cx, cy, b_ele)
                    except ValueError:
                        pass

        all_ele_vals = list(nodes_ele.values())
        if len(all_ele_vals) < 10:
            all_ele_vals.extend(v[2] for v in bldg_raw_ele.values())
        if len(all_ele_vals) < 10:
            return cls(has_elevation=False)

        all_ele_vals.sort()
        span = all_ele_vals[-1] - all_ele_vals[0]
        if span < 0.15:
            return cls(has_elevation=False)

        z_ref = (
            float(z_ref_override)
            if z_ref_override is not None
            else float(all_ele_vals[len(all_ele_vals) // 2])
        )

        # 3. Compute grid bounds covering all projected nodes + padding
        xs_all = [p[0] for p in nodes_xy.values()]
        ys_all = [p[1] for p in nodes_xy.values()]
        min_x = min(xs_all) - pad_m
        max_x = max(xs_all) + pad_m
        min_y = min(ys_all) - pad_m
        max_y = max(ys_all) + pad_m

        nx = max(4, int(math.ceil((max_x - min_x) / cell_size)) + 1)
        ny = max(4, int(math.ceil((max_y - min_y) / cell_size)) + 1)
        # Keep grid size bounded on very large regions
        if nx * ny > 1_200_000:
            scale = math.sqrt((nx * ny) / 900_000.0)
            cell_size = cell_size * scale
            nx = max(4, int(math.ceil((max_x - min_x) / cell_size)) + 1)
            ny = max(4, int(math.ceil((max_y - min_y) / cell_size)) + 1)

        # 4. Rasterize water & bridge exclusion masks
        water_mask = np.zeros((ny, nx), dtype=np.uint8)
        bridge_mask = np.zeros((ny, nx), dtype=np.uint8)

        if cv2 is not None:
            for poly in water_polys:
                arr = np.array(
                    [[int(round((p[0] - min_x) / cell_size)), int(round((p[1] - min_y) / cell_size))] for p in poly],
                    dtype=np.int32,
                )
                cv2.fillPoly(water_mask, [arr], 1)
            # Dilate bridge polylines by ~14 m so bridge-deck road ele samples are excluded from ground DEM
            br_thick = max(2, int(round(28.0 / cell_size)))
            for line in bridge_lines:
                arr = np.array(
                    [[int(round((p[0] - min_x) / cell_size)), int(round((p[1] - min_y) / cell_size))] for p in line],
                    dtype=np.int32,
                )
                cv2.polylines(bridge_mask, [arr], False, 1, thickness=br_thick)
        else:
            # Pure-NumPy fallback for water mask
            for poly in water_polys:
                pxs = [p[0] for p in poly]
                pys = [p[1] for p in poly]
                ix0 = max(0, int(math.floor((min(pxs) - min_x) / cell_size)))
                ix1 = min(nx - 1, int(math.ceil((max(pxs) - min_x) / cell_size)))
                iy0 = max(0, int(math.floor((min(pys) - min_y) / cell_size)))
                iy1 = min(ny - 1, int(math.ceil((max(pys) - min_y) / cell_size)))
                for iy in range(iy0, iy1 + 1):
                    wy = min_y + iy * cell_size
                    for ix in range(ix0, ix1 + 1):
                        wx = min_x + ix * cell_size
                        if _point_in_polygon_2d((wx, wy), poly):
                            water_mask[iy, ix] = 1

        # 5. Rasterize ground elevation samples (excluding bridge decks and points inside water)
        sum_grid = np.zeros((ny, nx), dtype=np.float64)
        cnt_grid = np.zeros((ny, nx), dtype=np.int32)
        valid_rel_zs: list[float] = []

        for nid, abs_e in nodes_ele.items():
            x, y = nodes_xy[nid]
            ix = int(round((x - min_x) / cell_size))
            iy = int(round((y - min_y) / cell_size))
            if not (0 <= ix < nx and 0 <= iy < ny):
                continue
            z_rel = abs_e - z_ref
            valid_rel_zs.append(z_rel)
            if water_mask[iy, ix] or bridge_mask[iy, ix]:
                continue
            sum_grid[iy, ix] += z_rel
            cnt_grid[iy, ix] += 1

        # Include building base elevations (great coverage away from roads!)
        for wid, (cx, cy, abs_e) in bldg_raw_ele.items():
            ix = int(round((cx - min_x) / cell_size))
            iy = int(round((cy - min_y) / cell_size))
            if not (0 <= ix < nx and 0 <= iy < ny):
                continue
            if water_mask[iy, ix]:
                continue
            z_rel = abs_e - z_ref
            # Guard extreme outlier building tags (> 12 m from road median)
            if abs(z_rel) <= 12.0:
                sum_grid[iy, ix] += z_rel
                cnt_grid[iy, ix] += 1

        known = cnt_grid > 0
        known_vals = np.zeros((ny, nx), dtype=np.float64)
        known_vals[known] = sum_grid[known] / cnt_grid[known]

        # 6. Multi-scale Gaussian initialization + harmonic Laplace diffusion for C-inf smooth DEM
        grid = np.zeros((ny, nx), dtype=np.float64)
        if np.any(known):
            # Initial smooth fill via separable multi-scale normalized convolution (fast!)
            if cv2 is not None:
                val_f = np.where(known, known_vals, 0.0).astype(np.float32)
                w_f = known.astype(np.float32)
                filled = np.zeros_like(val_f)
                # Coarse-to-fine Gaussian blend gives instant smooth initialization across large gaps
                acc_v = np.zeros_like(val_f)
                acc_w = np.zeros_like(val_f)
                for sigma, weight in ((24.0, 0.05), (10.0, 0.25), (3.5, 1.0)):
                    k = int(sigma * 4) | 1
                    bv = cv2.GaussianBlur(val_f, (k, k), sigma, borderType=cv2.BORDER_REPLICATE)
                    bw = cv2.GaussianBlur(w_f, (k, k), sigma, borderType=cv2.BORDER_REPLICATE)
                    good = bw > 1e-5
                    est = np.where(good, bv / np.maximum(bw, 1e-5), 0.0)
                    acc_v += np.where(good, est * weight, 0.0)
                    acc_w += np.where(good, weight, 0.0)
                filled = np.where(acc_w > 1e-6, acc_v / np.maximum(acc_w, 1e-6), 0.0)
                grid = filled.astype(np.float64)
            else:
                grid[:, :] = float(np.median(known_vals[known]))

            grid[known] = known_vals[known]
            # 60 iterations of Jacobi Laplace smoothing keeping known cells locked
            for _ in range(60):
                nbr = 0.25 * (
                    np.pad(grid[:-1, :], ((1, 0), (0, 0)), mode="edge")
                    + np.pad(grid[1:, :], ((0, 1), (0, 0)), mode="edge")
                    + np.pad(grid[:, :-1], ((0, 0), (1, 0)), mode="edge")
                    + np.pad(grid[:, 1:], ((0, 0), (0, 1)), mode="edge")
                )
                grid = np.where(known, known_vals, nbr)
            # Final 1-cell gentle smooth (sigma=0.8) to remove cell quantization stair-steps
            if cv2 is not None:
                grid = cv2.GaussianBlur(grid.astype(np.float32), (5, 5), 0.9, borderType=cv2.BORDER_REPLICATE).astype(np.float64)

        # 7. Compute realistic horizontal water elevation below surrounding riverbanks
        min_road_z = min(valid_rel_zs) if valid_rel_zs else 0.0
        max_road_z = max(valid_rel_zs) if valid_rel_zs else 0.0
        water_z = min_road_z - 1.2
        if np.any(water_mask) and cv2 is not None:
            # Sample ring 1..5 cells outside water (excluding bridges)
            k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            ring = (cv2.dilate(water_mask, k_out) > 0) & (cv2.dilate(water_mask, k_in) == 0) & (bridge_mask == 0)
            bank_samples = grid[ring & known]
            if bank_samples.size >= 5:
                p10_bank = float(np.percentile(bank_samples, 10))
                water_z = min(p10_bank - 1.6, min_road_z - 0.6)
            else:
                water_z = min_road_z - 1.2
        # Keep water reasonably bounded (e.g. 1.5 - 3.5 m below bank / min road)
        water_z = max(min_road_z - 3.0, min(water_z, min_road_z - 0.5))

        # 8. Build clamped building base Z dictionary
        bldg_z_map: dict[str, float] = {}
        for wid, (cx, cy, abs_e) in bldg_raw_ele.items():
            z_tag = abs_e - z_ref
            # Bilinear lookup in grid
            fx = (cx - min_x) / cell_size
            fy = (cy - min_y) / cell_size
            ix = max(0, min(nx - 2, int(math.floor(fx))))
            iy = max(0, min(ny - 2, int(math.floor(fy))))
            tx = max(0.0, min(1.0, fx - ix))
            ty = max(0.0, min(1.0, fy - iy))
            g_z = (
                (1 - tx) * (1 - ty) * grid[iy, ix]
                + tx * (1 - ty) * grid[iy, ix + 1]
                + (1 - tx) * ty * grid[iy + 1, ix]
                + tx * ty * grid[iy + 1, ix + 1]
            )
            # Keep building base close to real ground DEM (clamp extreme noisy tags > 2.2 m away)
            bldg_z_map[wid] = max(g_z - 2.2, min(g_z + 2.2, z_tag))

        return cls(
            has_elevation=True,
            z_ref=z_ref,
            min_z=min_road_z,
            max_z=max_road_z,
            water_z=water_z,
            grid=grid,
            water_mask=water_mask,
            bridge_mask=bridge_mask,
            origin_xy=(min_x, min_y),
            cell_size=cell_size,
            building_z_by_osm_id=bldg_z_map,
            water_polys_2d=water_polys,
        )

    def sample_ground_z(self, x: float, y: float) -> float:
        """Bilinearly samples the smooth 2D ground DEM at world `(x, y)` (meters)."""
        if not self.has_elevation or self._grid is None:
            return 0.0
        ny, nx = self._grid.shape
        fx = (x - self._ox) / self._cell
        fy = (y - self._oy) / self._cell
        ix = max(0, min(nx - 2, int(math.floor(fx))))
        iy = max(0, min(ny - 2, int(math.floor(fy))))
        tx = max(0.0, min(1.0, fx - ix))
        ty = max(0.0, min(1.0, fy - iy))
        return float(
            (1.0 - tx) * (1.0 - ty) * self._grid[iy, ix]
            + tx * (1.0 - ty) * self._grid[iy, ix + 1]
            + (1.0 - tx) * ty * self._grid[iy + 1, ix]
            + tx * ty * self._grid[iy + 1, ix + 1]
        )

    def is_in_water(self, x: float, y: float) -> bool:
        """Returns True if `(x, y)` lies strictly inside an OSM water polygon."""
        if self.water_polys_2d:
            for poly in self.water_polys_2d:
                xs = [p[0] for p in poly]
                if x < min(xs) or x > max(xs):
                    continue
                ys = [p[1] for p in poly]
                if y < min(ys) or y > max(ys):
                    continue
                if _point_in_polygon_2d((x, y), poly):
                    return True
            return False
        if self._water_mask is None:
            return False
        ny, nx = self._water_mask.shape
        ix = int(round((x - self._ox) / self._cell))
        iy = int(round((y - self._oy) / self._cell))
        if 0 <= ix < nx and 0 <= iy < ny:
            return bool(self._water_mask[iy, ix])
        return False

    def is_in_bridge(self, x: float, y: float) -> bool:
        """Returns True if `(x, y)` lies inside a bridge exclusion zone."""
        if self._bridge_mask is None:
            return False
        ny, nx = self._bridge_mask.shape
        ix = int(round((x - self._ox) / self._cell))
        iy = int(round((y - self._oy) / self._cell))
        if 0 <= ix < nx and 0 <= iy < ny:
            return bool(self._bridge_mask[iy, ix])
        return False

    def sample_building_z(self, osm_id: str, cx: float, cy: float) -> float:
        """Returns real ground base Z for a building footprint."""
        if not self.has_elevation:
            return 0.0
        if osm_id in self.building_z_by_osm_id:
            return self.building_z_by_osm_id[osm_id]
        return self.sample_ground_z(cx, cy)

    def build_road_clearance_grid(
        self,
        carla_map: Any,
        cell_size: float = 15.0,
    ) -> dict[tuple[int, int], list[tuple[float, float, float, float]]]:
        """
        Builds a fast 2D spatial hash of non-water OpenDRIVE road/sidewalk samples
        `(x, y, z_cap, half_w)` where `z_cap = wp.z - 0.14` (keeping ground subbase strictly
        below every driving lane, bike lane, shoulder, median, and sidewalk).
        """
        from collections import defaultdict
        grid: dict[tuple[int, int], list[tuple[float, float, float, float]]] = defaultdict(list)
        if carla_map is None:
            return grid
        try:
            import carla as _carla  # type: ignore
        except ImportError:
            _carla = None

        try:
            wps = carla_map.generate_waypoints(2.0)
            seen_lanes: set[tuple[int, int]] = set()
            all_samples: list[Any] = []
            for wp in wps:
                all_samples.append(wp)
                # Walk adjacent non-driving lanes (biking, shoulder, parking, sidewalk, median)
                for step_fn in ("get_left_lane", "get_right_lane"):
                    cur = wp
                    for _ in range(6):
                        nxt = getattr(cur, step_fn)()
                        if nxt is None or int(nxt.road_id) != int(wp.road_id) or int(nxt.lane_id) == int(cur.lane_id):
                            break
                        if int(nxt.lane_id) * int(cur.lane_id) <= 0:
                            break
                        if _carla is not None and nxt.lane_type in (
                            _carla.LaneType.Biking,
                            _carla.LaneType.Shoulder,
                            _carla.LaneType.Parking,
                            _carla.LaneType.Sidewalk,
                            _carla.LaneType.Median,
                            _carla.LaneType.Border,
                            _carla.LaneType.Bidirectional,
                        ):
                            all_samples.append(nxt)
                        cur = nxt
                # Also sample exact road tails (generate_waypoints stops up to 1.99m short of road end)
                key = (int(wp.road_id), int(wp.lane_id))
                if key not in seen_lanes:
                    seen_lanes.add(key)

            # Group by (road_id, lane_id) to capture exact road end points
            by_lane: dict[tuple[int, int], list[Any]] = defaultdict(list)
            for wp in wps:
                by_lane[(int(wp.road_id), int(wp.lane_id))].append(wp)
            for (rid, lid), lwps in by_lane.items():
                lwps.sort(key=lambda w: float(w.s))
                tail = lwps[-1]
                for _ in range(4):
                    nxt_list = tail.next(0.5) if lid < 0 else tail.previous(0.5)
                    same = [nw for nw in nxt_list if int(nw.road_id) == rid and int(nw.lane_id) == lid and float(nw.s) > float(tail.s) + 0.05]
                    if not same:
                        break
                    tail = same[0]
                    all_samples.append(tail)

            for wp in all_samples:
                loc = wp.transform.location
                # Skip elevated bridge spans over water so riverbed depression stays undisturbed
                if self.is_in_water(float(loc.x), float(loc.y)):
                    continue
                x, y, z = float(loc.x), float(loc.y), float(loc.z)
                hw = 0.5 * float(wp.lane_width)
                # Sidewalk visual top sits +14cm above wp.z, driving sits at wp.z; cap at wp.z - 0.14
                z_cap = z - 0.14
                gx = int(math.floor(x / cell_size))
                gy = int(math.floor(y / cell_size))
                grid[(gx, gy)].append((x, y, z_cap, hw))
        except Exception:
            pass
        return grid

    @staticmethod
    def clamp_z_to_roads(
        x: float,
        y: float,
        z: float,
        road_grid: dict[tuple[int, int], list[tuple[float, float, float, float]]],
        radius_pad: float,
        cell_size: float = 15.0,
    ) -> float:
        """Clamps `z` strictly below any road/sidewalk sample within `radius_pad + half_w`."""
        if not road_grid:
            return z
        search_r = radius_pad + 4.5
        gx0 = int(math.floor((x - search_r) / cell_size))
        gx1 = int(math.floor((x + search_r) / cell_size))
        gy0 = int(math.floor((y - search_r) / cell_size))
        gy1 = int(math.floor((y + search_r) / cell_size))
        z_out = z
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for rx, ry, z_cap, hw in road_grid.get((gx, gy), ()):
                    if z_cap >= z_out:
                        continue
                    r_lim = radius_pad + hw
                    dx = x - rx
                    dy = y - ry
                    if dx * dx + dy * dy <= r_lim * r_lim:
                        z_out = z_cap
        return z_out

    def sample_subbase_z_grid(
        self,
        xs: Sequence[float],
        ys: Sequence[float],
        base_offset: float = -0.12,
        carla_map: Any = None,
        road_grid: dict[tuple[int, int], list[tuple[float, float, float, float]]] | None = None,
    ) -> np.ndarray:
        """
        Evaluates a 2D terrain subbase elevation array `(len(ys), len(xs))`:
        - Follows the smooth ground DEM minus `base_offset`.
        - Depresses cleanly to `water_z - 1.6 m` inside water polygons (forming a real riverbed).
        - Clamps downward beneath nearby OpenDRIVE roads (`min(z_sub, wp.z - 0.14)`) so terrain
          NEVER pokes through sloped roads or underpasses, while never lifting up into bridges.
        """
        ny, nx = len(ys), len(xs)
        Z = np.full((ny, nx), base_offset, dtype=np.float64)
        if not self.has_elevation:
            return Z

        # 1. Sample smooth DEM (keep riverbank land vertices at full bank height;
        # triangles inside water are omitted in generate_subbase_grid so zero dirt ramps poke through quay walls!)
        for iy, yv in enumerate(ys):
            for ix, xv in enumerate(xs):
                if self.is_in_water(float(xv), float(yv)):
                    Z[iy, ix] = self.water_z - 1.6
                else:
                    Z[iy, ix] = self.sample_ground_z(float(xv), float(yv)) + base_offset

        # 2. Road clearance guard: clamp every grid vertex within cell influence of any road/sidewalk
        if road_grid is None and carla_map is not None:
            road_grid = self.build_road_clearance_grid(carla_map)
        if road_grid:
            dx = float(xs[1] - xs[0]) if nx > 1 else 10.0
            dy = float(ys[1] - ys[0]) if ny > 1 else 10.0
            r_pad = max(dx, dy) * 0.85
            for iy, yv in enumerate(ys):
                y_f = float(yv)
                for ix, xv in enumerate(xs):
                    if Z[iy, ix] <= self.water_z - 0.8:
                        continue
                    Z[iy, ix] = self.clamp_z_to_roads(float(xv), y_f, float(Z[iy, ix]), road_grid, radius_pad=r_pad)

        return Z
