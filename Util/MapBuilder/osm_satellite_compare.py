#!/usr/bin/env python3
"""
Satellite & Aerial Orthophoto Comparison Engine for CARLA Map Maker.

Provides five independently opt-in (default-OFF) satellite-comparison refinements
that cross-reference OpenStreetMap / OpenDRIVE geometry against real aerial
orthophotos (either a local georeferenced image via `--satellite-image` or
on-demand cached ESRI World Imagery tiles):

  1. `--satellite-islands`:
     Distinguishes physical raised curbed traffic islands (stone or planted)
     from flat painted diagonal-hatched gore areas (StVO Zeichen 298) using a
     shadow-invariant 2D diagonal structure tensor + high-pass periodicity
     detector at ~0.18 m/px (zoom 19). Also detects planted vs. stone divided
     central medians.
  2. `--satellite-roofs`:
     Samples interior pixels of each building footprint to classify authentic
     roof materials (`roofs_terracotta`, `roofs_pitched` dark slate,
     `roofs_flat` light gravel/concrete, `roofs_green` living sedum roofs).
  3. `--satellite-setbacks`:
     Verifies each width-gated sidewalk-to-building setback zone to keep green
     lawns in `OSM_Setback_Grass` while reclassifying bright paved stone plazas
     and forecourts into `OSM_Setback_Paved`.
  4. `--satellite-road-surface`:
     Samples bike-lane corridors to distinguish authentic red-tinted, green-tinted,
     and plain asphalt cycle lanes, and audits driving roads for cobblestone vs.
     asphalt surfacing.
  5. `--satellite-markings`:
     Samples candidate crosswalks at zoom 19 along the transverse crossing axis
     to separate genuine painted zebra crossings from unmarked/signalized
     asphalt crossings (rendered with European parallel dashed pedestrian guide
     lines instead of false zebra stripes).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import io
import json
import math
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Callable, Sequence
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

try:
    import carla
except ImportError:
    carla = None

try:
    from Util.MapBuilder.cmesh import write_cmesh_file
    from Util.MapBuilder.osm_satellite import SatelliteMetadata, SatelliteProjector, deg2num, num2deg
except ImportError:
    try:
        from cmesh import write_cmesh_file  # type: ignore
        from osm_satellite import SatelliteMetadata, SatelliteProjector, deg2num, num2deg  # type: ignore
    except ImportError:
        write_cmesh_file = None  # type: ignore[assignment]
        SatelliteMetadata = None  # type: ignore[assignment]
        SatelliteProjector = None  # type: ignore[assignment]
        deg2num = None  # type: ignore[assignment]
        num2deg = None  # type: ignore[assignment]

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


# =============================================================================
# 1. Configuration (All 5 Features Independently Opt-In, Default OFF)
# =============================================================================

@dataclass
class SatelliteCompareConfig:
    """Per-feature on/off gates and tuning knobs for satellite image comparison."""
    islands_enabled: bool = False
    roofs_enabled: bool = False
    setbacks_enabled: bool = False
    road_surface_enabled: bool = False
    markings_enabled: bool = False

    high_res_zoom: int = 19       # ~0.18 m/px for gores, islands, crosswalks, bike lanes
    overview_zoom: int = 17       # ~0.73 m/px for building roofs and setback polygons
    allow_online_fetch: bool = True
    max_workers: int = 8
    tile_timeout_s: float = 4.0

    def any_enabled(self) -> bool:
        return bool(
            self.islands_enabled
            or self.roofs_enabled
            or self.setbacks_enabled
            or self.road_surface_enabled
            or self.markings_enabled
        )

    def active_flags(self) -> list[str]:
        flags: list[str] = []
        if self.islands_enabled:
            flags.append("islands")
        if self.roofs_enabled:
            flags.append("roofs")
        if self.setbacks_enabled:
            flags.append("setbacks")
        if self.road_surface_enabled:
            flags.append("road_surface")
        if self.markings_enabled:
            flags.append("markings")
        return flags

    def to_dict(self) -> dict[str, Any]:
        return {
            "islands_enabled": self.islands_enabled,
            "roofs_enabled": self.roofs_enabled,
            "setbacks_enabled": self.setbacks_enabled,
            "road_surface_enabled": self.road_surface_enabled,
            "markings_enabled": self.markings_enabled,
            "high_res_zoom": self.high_res_zoom,
            "overview_zoom": self.overview_zoom,
        }


# =============================================================================
# 2. High-Res On-Demand / Local Orthophoto Tile Sampler
# =============================================================================

def _geo_to_world_px(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    lat_rad = math.radians(max(-85.0511, min(85.0511, lat)))
    n = 2.0 ** zoom
    wpx = (lon + 180.0) / 360.0 * n * 256.0
    wpy = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n * 256.0
    return wpx, wpy


class SatelliteTileSampler:
    """
    Unified aerial orthophoto sampler supporting:
      - Local high-res image (`local_image` + `local_projector`, zero network calls).
      - On-demand concurrent ESRI World Imagery tile cache in `.tmp/satellite_cache/tiles/{z}/`.
    Includes an offline circuit breaker so builds without internet fail-open gracefully.
    """

    def __init__(
        self,
        bounds_geo: tuple[float, float, float, float] | None = None,
        project_coord_fn: Callable[[float, float], tuple[float, float, float]] | None = None,
        local_image: Image.Image | None = None,
        local_projector: Any | None = None,
        cache_dir: Path | str | None = None,
        allow_online_fetch: bool = True,
        max_workers: int = 8,
        tile_timeout_s: float = 4.0,
    ):
        self.bounds_geo = bounds_geo
        self.project_coord_fn = project_coord_fn
        self.local_image = local_image.convert("RGB") if local_image is not None else None
        self._local_arr: np.ndarray | None = (
            np.asarray(self.local_image, dtype=np.float32) if self.local_image is not None else None
        )
        self.local_projector = local_projector
        self.cache_dir = Path(cache_dir or (_local_tmp / "satellite_cache" / "tiles"))
        self.allow_online_fetch = allow_online_fetch
        self.max_workers = max(1, int(max_workers))
        self.tile_timeout_s = float(tile_timeout_s)

        self._lock = threading.Lock()
        self._tile_mem: dict[tuple[int, int, int], np.ndarray | None] = {}
        self._affine_by_zoom: dict[int, np.ndarray] = {}
        self._inv_affine_by_zoom: dict[int, np.ndarray] = {}
        self._online_failed_streak = 0
        self._offline = False
        self.tiles_loaded_cache = 0
        self.tiles_downloaded = 0

        if self.local_image is None and self.bounds_geo is not None and self.project_coord_fn is not None:
            self._ensure_zoom_affine(17)
            self._ensure_zoom_affine(19)

    @property
    def is_local_image(self) -> bool:
        return self._local_arr is not None and self.local_projector is not None

    @property
    def is_available(self) -> bool:
        if self.is_local_image:
            return True
        return (self.bounds_geo is not None and self.project_coord_fn is not None and not self._offline)

    def _ensure_zoom_affine(self, zoom: int) -> np.ndarray | None:
        if zoom in self._affine_by_zoom:
            return self._affine_by_zoom[zoom]
        if self.bounds_geo is None or self.project_coord_fn is None:
            return None
        min_lat, min_lon, max_lat, max_lon = self.bounds_geo
        pts_c: list[list[float]] = []
        pts_p: list[list[float]] = []
        for la in np.linspace(min_lat, max_lat, 5):
            for lo in np.linspace(min_lon, max_lon, 5):
                xc, yc, _ = self.project_coord_fn(float(la), float(lo))
                px, py = _geo_to_world_px(float(la), float(lo), zoom)
                pts_c.append([xc, yc, 1.0])
                pts_p.append([px, py])
        A, _, _, _ = np.linalg.lstsq(np.array(pts_c, dtype=np.float64), np.array(pts_p, dtype=np.float64), rcond=None)
        self._affine_by_zoom[zoom] = A
        m2 = A[:2, :].T
        tr = A[2, :]
        m2_inv = np.linalg.inv(m2)
        A_inv = np.zeros((3, 2), dtype=np.float64)
        A_inv[:2, :] = m2_inv.T
        A_inv[2, :] = -tr @ m2_inv.T
        self._inv_affine_by_zoom[zoom] = A_inv
        return A

    def carla_to_wpx(self, x: float, y: float, zoom: int) -> tuple[float, float]:
        if self.is_local_image:
            return self.local_projector.carla_to_pixel(x, y)
        A = self._ensure_zoom_affine(zoom)
        if A is None:
            return 0.0, 0.0
        v = np.array([x, y, 1.0], dtype=np.float64) @ A
        return float(v[0]), float(v[1])

    def carla_to_wpx_batch(self, xs: np.ndarray, ys: np.ndarray, zoom: int) -> tuple[np.ndarray, np.ndarray]:
        xs_f = np.asarray(xs, dtype=np.float64)
        ys_f = np.asarray(ys, dtype=np.float64)
        if self.is_local_image:
            if hasattr(self.local_projector, "A_carla_to_px"):
                A = np.asarray(self.local_projector.A_carla_to_px, dtype=np.float64)
                return (
                    xs_f * A[0, 0] + ys_f * A[1, 0] + A[2, 0],
                    xs_f * A[0, 1] + ys_f * A[1, 1] + A[2, 1],
                )
            pxs = np.empty_like(xs_f, dtype=np.float64)
            pys = np.empty_like(ys_f, dtype=np.float64)
            for i in range(len(xs_f)):
                pxs[i], pys[i] = self.local_projector.carla_to_pixel(float(xs_f[i]), float(ys_f[i]))
            return pxs, pys
        A = self._ensure_zoom_affine(zoom)
        if A is None:
            return np.zeros_like(xs_f, dtype=np.float64), np.zeros_like(ys_f, dtype=np.float64)
        return (
            xs_f * A[0, 0] + ys_f * A[1, 0] + A[2, 0],
            xs_f * A[0, 1] + ys_f * A[1, 1] + A[2, 1],
        )

    def _get_tile_arr(self, zoom: int, tx: int, ty: int) -> np.ndarray | None:
        key = (zoom, tx, ty)
        with self._lock:
            if key in self._tile_mem:
                return self._tile_mem[key]

        tile_path = self.cache_dir / str(zoom) / f"{tx}_{ty}.jpg"
        if tile_path.is_file():
            try:
                im = Image.open(tile_path).convert("RGB")
                arr = np.asarray(im, dtype=np.float32)
                with self._lock:
                    self._tile_mem[key] = arr
                    self.tiles_loaded_cache += 1
                return arr
            except Exception:
                pass

        if not self.allow_online_fetch or self._offline:
            with self._lock:
                self._tile_mem[key] = None
            return None

        url = f"https://services.arcgisonline.com/arcgis/rest/services/World_Imagery/MapServer/tile/{zoom}/{ty}/{tx}"
        req = urllib.request.Request(url, headers={"User-Agent": "CARLA-Map-Maker/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=self.tile_timeout_s) as resp:
                data = resp.read()
            im = Image.open(io.BytesIO(data)).convert("RGB")
            arr = np.asarray(im, dtype=np.float32)
            tile_path.parent.mkdir(parents=True, exist_ok=True)
            tile_path.write_bytes(data)
            with self._lock:
                self._tile_mem[key] = arr
                self._online_failed_streak = 0
                self.tiles_downloaded += 1
            return arr
        except Exception:
            with self._lock:
                self._tile_mem[key] = None
                self._online_failed_streak += 1
                if self._online_failed_streak >= 4 and self.tiles_downloaded == 0:
                    self._offline = True
            return None

    def prefetch_tiles_for_world_boxes(
        self,
        boxes_xy: Sequence[tuple[float, float, float, float]],
        zoom: int,
        pad_px: int = 8,
        max_tiles: int = 256,
    ) -> int:
        """Concurrently downloads/caches all tiles covering a list of world (min_x, min_y, max_x, max_y) boxes."""
        if self.is_local_image or not boxes_xy or self._offline:
            return 0
        needed: set[tuple[int, int]] = set()
        for x0, y0, x1, y1 in boxes_xy:
            corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            wpts = [self.carla_to_wpx(cx, cy, zoom) for cx, cy in corners]
            px0 = int(math.floor(min(p[0] for p in wpts))) - pad_px
            py0 = int(math.floor(min(p[1] for p in wpts))) - pad_px
            px1 = int(math.ceil(max(p[0] for p in wpts))) + pad_px
            py1 = int(math.ceil(max(p[1] for p in wpts))) + pad_px
            for tx in range(px0 // 256, (px1 - 1) // 256 + 1):
                for ty in range(py0 // 256, (py1 - 1) // 256 + 1):
                    if (zoom, tx, ty) not in self._tile_mem:
                        needed.add((tx, ty))
                    if len(needed) >= max_tiles:
                        break
                if len(needed) >= max_tiles:
                    break
            if len(needed) >= max_tiles:
                break

        if not needed:
            return 0

        # Probe 1 tile synchronously first so offline builds bail out instantly without queueing workers
        first_tx, first_ty = next(iter(needed))
        first_arr = self._get_tile_arr(zoom, first_tx, first_ty)
        needed.discard((first_tx, first_ty))
        if first_arr is None and self._offline:
            return 0
        loaded = 1 if first_arr is not None else 0

        if needed and not self._offline:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futs = [pool.submit(self._get_tile_arr, zoom, tx, ty) for tx, ty in needed]
                for f in futs:
                    if f.result() is not None:
                        loaded += 1
        return loaded

    def sample_points_rgb(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        zoom: int = 19,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized RGB sampler for CARLA world coordinates `(xs, ys)` -> `(rgb[N,3], valid[N])`."""
        n = len(xs)
        rgb = np.zeros((n, 3), dtype=np.float32)
        valid = np.zeros(n, dtype=bool)
        if n == 0:
            return rgb, valid

        pxs, pys = self.carla_to_wpx_batch(xs, ys, zoom)
        if self.is_local_image and self._local_arr is not None:
            H, W, _ = self._local_arr.shape
            ix = np.rint(pxs).astype(np.int64)
            iy = np.rint(pys).astype(np.int64)
            ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
            rgb[ok] = self._local_arr[iy[ok], ix[ok]]
            valid[ok] = True
            return rgb, valid

        ix = np.floor(pxs).astype(np.int64)
        iy = np.floor(pys).astype(np.int64)
        tx = ix // 256
        ty = iy // 256
        lx = ix - tx * 256
        ly = iy - ty * 256

        # Group queries by unique tile (fast vectorized lookup)
        unique_tiles = set(zip(tx.tolist(), ty.tolist()))
        for utx, uty in unique_tiles:
            t_arr = self._get_tile_arr(zoom, utx, uty)
            if t_arr is None:
                continue
            m = (tx == utx) & (ty == uty)
            rgb[m] = t_arr[ly[m], lx[m]]
            valid[m] = True
        return rgb, valid

    def sample_polygon_pixels(
        self,
        poly_xy: Sequence[tuple[float, float]],
        zoom: int = 17,
        step_m: float = 0.8,
        erode_m: float = 0.0,
        max_samples: int = 2500,
    ) -> np.ndarray:
        """
        Samples RGB pixels strictly inside a 2D CARLA polygon (optionally eroded inward
        by `erode_m` to avoid building facades/edges). Returns `(M, 3)` float32 RGB array.
        """
        if len(poly_xy) < 3:
            return np.zeros((0, 3), dtype=np.float32)
        xs = [p[0] for p in poly_xy]
        ys = [p[1] for p in poly_xy]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        dx = max_x - min_x
        dy = max_y - min_y
        if dx < 0.3 or dy < 0.3:
            return np.zeros((0, 3), dtype=np.float32)

        eff_step = max(step_m, math.sqrt((dx * dy) / max(100, max_samples)))
        W = max(3, int(math.ceil(dx / eff_step)) + 1)
        H = max(3, int(math.ceil(dy / eff_step)) + 1)

        if cv2 is not None:
            mask = np.zeros((H, W), dtype=np.uint8)
            pts = np.array(
                [[int(round((px - min_x) / eff_step)), int(round((py - min_y) / eff_step))] for px, py in poly_xy],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [pts], 1)
            if erode_m > 0.05:
                r_px = int(round(erode_m / eff_step))
                if r_px >= 1 and min(W, H) > 2 * r_px + 2:
                    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))
                    eroded = cv2.erode(mask, kern)
                    if np.count_nonzero(eroded) >= 4:
                        mask = eroded
            gy, gx = np.nonzero(mask)
            if len(gx) == 0:
                # Fallback to centroid
                qxs = np.array([sum(xs) / len(xs)], dtype=np.float64)
                qys = np.array([sum(ys) / len(ys)], dtype=np.float64)
            else:
                qxs = min_x + gx.astype(np.float64) * eff_step
                qys = min_y + gy.astype(np.float64) * eff_step
        else:
            qxs = np.array([sum(xs) / len(xs)], dtype=np.float64)
            qys = np.array([sum(ys) / len(ys)], dtype=np.float64)

        rgb, valid = self.sample_points_rgb(qxs, qys, zoom=zoom)
        return rgb[valid]

    def crop_world_patch(
        self,
        cx: float,
        cy: float,
        half_m: float = 18.0,
        size_px: int = 220,
        zoom: int = 19,
    ) -> tuple[Image.Image, Callable[[float, float], tuple[float, float]]] | None:
        """
        Renders a square RGB orthophoto crop centered on CARLA `(cx, cy)` with a helper
        mapping CARLA `(x, y)` -> crop `(u_px, v_px)` for diagnostic visual overlays.
        """
        cpx, cpy = self.carla_to_wpx(cx, cy, zoom)
        p_dx, p_dy = self.carla_to_wpx(cx + 1.0, cy, zoom)
        px_per_m = max(0.25, math.hypot(p_dx - cpx, p_dy - cpy))
        half_src = max(12.0, half_m * px_per_m)
        x0 = int(round(cpx - half_src))
        y0 = int(round(cpy - half_src))
        span_src = max(24, int(round(2.0 * half_src)))
        x1 = x0 + span_src
        y1 = y0 + span_src

        if self.is_local_image and self.local_image is not None:
            crop = Image.new("RGB", (span_src, span_src), (40, 42, 46))
            sx0 = max(0, x0)
            sy0 = max(0, y0)
            sx1 = min(self.local_image.width, x1)
            sy1 = min(self.local_image.height, y1)
            if sx1 > sx0 and sy1 > sy0:
                sub = self.local_image.crop((sx0, sy0, sx1, sy1))
                crop.paste(sub, (sx0 - x0, sy0 - y0))
        else:
            crop = Image.new("RGB", (span_src, span_src), (40, 42, 46))
            any_tile = False
            for tx in range(x0 // 256, (x1 - 1) // 256 + 1):
                for ty in range(y0 // 256, (y1 - 1) // 256 + 1):
                    t_arr = self._get_tile_arr(zoom, tx, ty)
                    if t_arr is not None:
                        any_tile = True
                        t_im = Image.fromarray(t_arr.astype(np.uint8))
                        crop.paste(t_im, (tx * 256 - x0, ty * 256 - y0))
            if not any_tile:
                return None

        resized = crop.resize((size_px, size_px), Image.Resampling.BILINEAR)
        scale = size_px / float(span_src)

        def _world_to_crop(wx: float, wy: float) -> tuple[float, float]:
            wpx, wpy = self.carla_to_wpx(wx, wy, zoom)
            return (wpx - x0) * scale, (wpy - y0) * scale

        return resized, _world_to_crop

    def build_overview_image(
        self,
        map_bounds_xy: tuple[float, float, float, float],
        max_dim_px: int = 1200,
        zoom: int = 17,
    ) -> tuple[Image.Image, Callable[[float, float], tuple[float, float]]] | None:
        """Builds a map-wide orthophoto overview image + world-to-image projector for diagnostics."""
        min_x, max_x, min_y, max_y = map_bounds_xy
        if self.is_local_image and self.local_image is not None:
            w, h = self.local_image.size
            scale = min(1.0, max_dim_px / float(max(w, h)))
            ow, oh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
            im = self.local_image.resize((ow, oh), Image.Resampling.BILINEAR)
            sx, sy = ow / float(w), oh / float(h)
            return im, lambda wx, wy: (
                self.carla_to_wpx(wx, wy, zoom)[0] * sx,
                self.carla_to_wpx(wx, wy, zoom)[1] * sy,
            )

        corners = [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)]
        # Pick a zoom that keeps tile count <= 80 for overview image
        eff_z = zoom
        while eff_z > 14:
            wpts = [self.carla_to_wpx(cx, cy, eff_z) for cx, cy in corners]
            px0, px1 = int(math.floor(min(p[0] for p in wpts))), int(math.ceil(max(p[0] for p in wpts)))
            py0, py1 = int(math.floor(min(p[1] for p in wpts))), int(math.ceil(max(p[1] for p in wpts)))
            tx0, tx1 = px0 // 256, (px1 - 1) // 256
            ty0, ty1 = py0 // 256, (py1 - 1) // 256
            if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) <= 80:
                break
            eff_z -= 1

        self.prefetch_tiles_for_world_boxes([(min_x, min_y, max_x, max_y)], zoom=eff_z, max_tiles=80)
        wpts = [self.carla_to_wpx(cx, cy, eff_z) for cx, cy in corners]
        px0, px1 = int(math.floor(min(p[0] for p in wpts))), int(math.ceil(max(p[0] for p in wpts)))
        py0, py1 = int(math.floor(min(p[1] for p in wpts))), int(math.ceil(max(p[1] for p in wpts)))
        span_w = max(64, px1 - px0)
        span_h = max(64, py1 - py0)
        canvas = Image.new("RGB", (span_w, span_h), (38, 40, 44))
        any_tile = False
        for tx in range(px0 // 256, (px1 - 1) // 256 + 1):
            for ty in range(py0 // 256, (py1 - 1) // 256 + 1):
                t_arr = self._get_tile_arr(eff_z, tx, ty)
                if t_arr is not None:
                    any_tile = True
                    canvas.paste(Image.fromarray(t_arr.astype(np.uint8)), (tx * 256 - px0, ty * 256 - py0))
        if not any_tile:
            return None
        scale = min(1.0, max_dim_px / float(max(span_w, span_h)))
        ow, oh = max(64, int(round(span_w * scale))), max(64, int(round(span_h * scale)))
        im = canvas.resize((ow, oh), Image.Resampling.BILINEAR)
        sx, sy = ow / float(span_w), oh / float(span_h)
        return im, lambda wx, wy: (
            (self.carla_to_wpx(wx, wy, eff_z)[0] - px0) * sx,
            (self.carla_to_wpx(wx, wy, eff_z)[1] - py0) * sy,
        )


# =============================================================================
# 3. Feature #1: Traffic Island vs. Painted Gore Classifier + 3D Curbed Builder
# =============================================================================

def _sample_polyline_at_s_local(
    pts: Sequence[tuple[float, float]],
    cum_s: Sequence[float],
    s_target: float,
) -> tuple[float, float]:
    if not pts:
        return (0.0, 0.0)
    if s_target <= 0.0 or len(pts) == 1:
        return pts[0]
    if s_target >= cum_s[-1]:
        return pts[-1]
    lo, hi = 0, len(cum_s) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if cum_s[mid] <= s_target:
            lo = mid
        else:
            hi = mid
    ds = cum_s[hi] - cum_s[lo]
    t = (s_target - cum_s[lo]) / ds if ds > 1e-9 else 0.0
    return (
        pts[lo][0] + t * (pts[hi][0] - pts[lo][0]),
        pts[lo][1] + t * (pts[hi][1] - pts[lo][1]),
    )


def classify_gore_zone_satellite(
    sampler: SatelliteTileSampler,
    bl: Sequence[tuple[float, float]],
    br: Sequence[tuple[float, float]],
    cum_l: Sequence[float],
    cum_r: Sequence[float],
    span: float,
    width_m: float,
    zoom: int = 19,
    step_m: float = 0.20,
) -> dict[str, Any]:
    """
    Classifies a candidate road gore / non_driving island zone using shadow-invariant
    2D diagonal structure tensor + longitudinal high-pass periodicity + vegetation ExG:

      - `"painted_gore"`: Periodic diagonal white hatch stripes on asphalt (or dark shadow fallback).
      - `"physical_planted"`: Raised physical curbed island with planted grass / vegetation cap.
      - `"physical_stone"`: Raised physical curbed island with stone / concrete paved cap.
    """
    n_u = max(12, int(round(span / step_m)))
    n_v = max(5, min(25, int(round(max(width_m, 0.8) / step_m))))

    # Build vectorized sampling grid across interior [12%..88%] width to exclude curb outer edges
    qxs = np.empty(n_u * n_v, dtype=np.float64)
    qys = np.empty(n_u * n_v, dtype=np.float64)
    k = 0
    for iu in range(n_u):
        f = (iu + 0.5) / n_u
        pl = _sample_polyline_at_s_local(bl, cum_l, f * cum_l[-1])
        pr = _sample_polyline_at_s_local(br, cum_r, f * cum_r[-1])
        dx, dy = pr[0] - pl[0], pr[1] - pl[1]
        for iv in range(n_v):
            tv = 0.12 + 0.76 * (iv / max(1, n_v - 1))
            qxs[k] = pl[0] + tv * dx
            qys[k] = pl[1] + tv * dy
            k += 1

    rgb_flat, valid_flat = sampler.sample_points_rgb(qxs, qys, zoom=zoom)
    valid_ratio = float(np.mean(valid_flat)) if len(valid_flat) else 0.0
    if valid_ratio < 0.65:
        return {
            "classification": "painted_gore",
            "reason": "no_imagery",
            "diag_coherence": 0.0,
            "grad_rms": 0.0,
            "fft_hp": 0.0,
            "veg_fraction": 0.0,
            "median_lum": 0.0,
        }

    strip = rgb_flat.reshape((n_u, n_v, 3))
    lum = strip.mean(axis=2)
    med_lum = float(np.median(lum))

    # AD safety shadow guard: never erect a raised 3D collision island inside an unreadable deep shadow
    if med_lum < 38.0:
        return {
            "classification": "painted_gore",
            "reason": "shadow_fallback",
            "diag_coherence": 0.0,
            "grad_rms": 0.0,
            "fft_hp": 0.0,
            "veg_fraction": 0.0,
            "median_lum": round(med_lum, 1),
        }

    # Shadow-invariant log-luminance + isotropic central gradients (gu, gv)
    log_l = np.log(np.maximum(lum, 5.0) + 15.0)
    dv = max(0.10, (width_m * 0.76) / max(1, n_v - 1))
    gu = (log_l[2:, 1:-1] - log_l[:-2, 1:-1]) / (2.0 * step_m)
    gv = (log_l[1:-1, 2:] - log_l[1:-1, :-2]) / (2.0 * dv)

    Juu = float(np.mean(gu * gu))
    Jvv = float(np.mean(gv * gv))
    Juv = float(np.mean(gu * gv))
    trace = Juu + Jvv + 1e-8
    diag_coh = abs(2.0 * Juv) / trace
    grad_rms = math.sqrt(trace)

    # High-pass spectral concentration in typical hatch-stripe pitch (0.8 m .. 3.3 m)
    win = max(5, min((n_u // 2) * 2 + 1, int(round(2.8 / step_m)) | 1))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    hp_peaks: list[float] = []
    for c in range(1, max(2, n_v - 1)):
        col = log_l[:, c]
        low = np.convolve(np.pad(col, win // 2, mode="edge"), kernel, mode="valid")
        sig = col - low
        spec = np.abs(np.fft.rfft(sig)) ** 2
        freqs = np.fft.rfftfreq(len(sig), d=step_m)
        band = (freqs >= 0.30) & (freqs <= 1.25)
        hp_band = freqs >= 0.25
        pk = float(np.max(spec[band])) / (float(np.sum(spec[hp_band])) + 1e-8) if np.any(band) else 0.0
        hp_peaks.append(pk)
    fft_hp = float(np.mean(hp_peaks)) if hp_peaks else 0.0

    # True chlorophyll vegetation (grass/shrubs strongly absorb blue -> g - b >= 16, avoiding cool grey-green cast)
    r, g, b = strip[:, :, 0], strip[:, :, 1], strip[:, :, 2]
    nexg = (2.0 * g - r - b) / (r + g + b + 1e-5)
    veg_mask = (nexg > 0.10) & ((g - r) >= 10.0) & ((g - b) >= 16.0)
    veg_frac = float(np.mean(veg_mask))
    mean_nexg = float(np.mean(nexg))

    # Painted diagonal hatch gore requires coherent ±45° parallel stripes with meaningful contrast
    is_painted_gore = (
        (diag_coh >= 0.34 and grad_rms >= 0.12)
        or (diag_coh >= 0.25 and fft_hp >= 0.35 and grad_rms >= 0.10 and veg_frac < 0.15)
    )

    if is_painted_gore:
        cls = "painted_gore"
        reason = "diagonal_hatch_detected"
    elif veg_frac >= 0.28 and mean_nexg >= 0.10 and med_lum < 155.0:
        cls = "physical_planted"
        reason = "vegetated_raised_island"
    else:
        cls = "physical_stone"
        reason = "solid_curbed_island"

    return {
        "classification": cls,
        "reason": reason,
        "diag_coherence": round(diag_coh, 3),
        "grad_rms": round(grad_rms, 3),
        "fft_hp": round(fft_hp, 3),
        "veg_fraction": round(veg_frac, 3),
        "mean_nexg": round(mean_nexg, 3),
        "median_lum": round(med_lum, 1),
    }


def classify_divided_median_satellite(
    sampler: SatelliteTileSampler,
    stations: Sequence[tuple[float, float, float, float, float, float, bool]],
    zoom: int = 19,
) -> dict[str, Any]:
    """
    Classifies a dual-carriageway divided central median strip (`stations` of
    `(ax, ay, bx, by, z, s, is_flush)`) as `"planted"` (grass/planted green median)
    vs. `"stone"` (paved stone central median).
    """
    if len(stations) < 2:
        return {"surface": "stone", "veg_fraction": 0.0, "mean_nexg": 0.0, "median_lum": 0.0}

    qxs_l: list[float] = []
    qys_l: list[float] = []
    for st in stations:
        if st[6]:  # flush crosswalk cut-through
            continue
        ax, ay, bx, by = st[0], st[1], st[2], st[3]
        for tv in (0.25, 0.42, 0.58, 0.75):
            qxs_l.append(ax + tv * (bx - ax))
            qys_l.append(ay + tv * (by - ay))

    if len(qxs_l) < 6:
        return {"surface": "stone", "veg_fraction": 0.0, "mean_nexg": 0.0, "median_lum": 0.0}

    rgb, valid = sampler.sample_points_rgb(np.array(qxs_l), np.array(qys_l), zoom=zoom)
    rgb = rgb[valid]
    if len(rgb) < 6:
        return {"surface": "stone", "veg_fraction": 0.0, "mean_nexg": 0.0, "median_lum": 0.0}

    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    lum = (r + g + b) / 3.0
    med_lum = float(np.median(lum))
    nexg = (2.0 * g - r - b) / (r + g + b + 1e-5)
    veg_frac = float(np.mean((nexg > 0.10) & ((g - r) >= 10.0) & ((g - b) >= 16.0)))
    mean_nexg = float(np.mean(nexg))

    surface = "planted" if (veg_frac >= 0.28 and mean_nexg >= 0.10 and 38.0 <= med_lum <= 160.0) else "stone"
    return {
        "surface": surface,
        "veg_fraction": round(veg_frac, 3),
        "mean_nexg": round(mean_nexg, 3),
        "median_lum": round(med_lum, 1),
    }


def _append_oriented_quad_ue(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    norms: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
    desired_n: tuple[float, float, float],
    quad_uvs: Sequence[tuple[float, float]],
) -> None:
    """Appends a quad wound so its UE left-handed front face aligns with `desired_n`."""
    idx = len(verts)
    verts.extend([p0, p1, p2, p3])
    nl = math.sqrt(desired_n[0] ** 2 + desired_n[1] ** 2 + desired_n[2] ** 2)
    dn = (desired_n[0] / nl, desired_n[1] / nl, desired_n[2] / nl) if nl > 1e-9 else (0.0, 0.0, 1.0)
    norms.extend([dn, dn, dn, dn])
    uvs.extend(quad_uvs)

    # Unreal left-handed front-face normal for (v0, v1, v2) is (v2 - v0) x (v1 - v0)
    e1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    e2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
    fn = (
        e2[1] * e1[2] - e2[2] * e1[1],
        e2[2] * e1[0] - e2[0] * e1[2],
        e2[0] * e1[1] - e2[1] * e1[0],
    )
    dot = fn[0] * dn[0] + fn[1] * dn[1] + fn[2] * dn[2]
    if dot >= 0.0:
        tris.append((idx, idx + 1, idx + 2))
        tris.append((idx, idx + 2, idx + 3))
    else:
        tris.append((idx, idx + 2, idx + 1))
        tris.append((idx, idx + 3, idx + 2))


def build_physical_traffic_islands_meshes(
    islands: Sequence[dict[str, Any]],
    carla_map: Any = None,
    deck_elevation_m: float = 0.152,
    chamfer_m: float = 0.03,
    curb_top_width_m: float = 0.14,
    submerge_depth_m: float = 0.08,
    edge_inset_m: float = 0.05,
    sample_step_m: float = 1.5,
) -> dict[str, Any]:
    """
    Synthesizes watertight 3D raised curbed traffic islands from satellite-verified
    physical island polygons:
      - `curb`: Beveled 15.2 cm cut-granite perimeter curbstone frame + vertical walls
        + submerged -8 cm foundation + transverse end caps.
      - `cap_stone`: Inset stone-paved top deck (`MI_sidewalk_01`).
      - `cap_planted`: Inset manicured grass/planted top deck (`MI_Grass_Cutted_Yard`).
    """
    curb = {"vertices": [], "triangles": [], "normals": [], "uvs": []}
    cap_stone = {"vertices": [], "triangles": [], "normals": [], "uvs": []}
    cap_planted = {"vertices": [], "triangles": [], "normals": [], "uvs": []}

    lane_mask = None
    if carla_map is not None and carla is not None:
        lane_mask = (
            carla.LaneType.Driving
            | carla.LaneType.Biking
            | carla.LaneType.Shoulder
            | carla.LaneType.Median
            | carla.LaneType.Border
        )

    def _road_z(px: float, py: float, z_hint: float) -> float:
        if carla_map is not None and lane_mask is not None:
            try:
                wp = carla_map.get_waypoint(
                    carla.Location(x=px, y=py, z=z_hint),
                    project_to_road=True,
                    lane_type=lane_mask,
                )
                if wp is not None and abs(float(wp.transform.location.z) - z_hint) <= 1.2:
                    return float(wp.transform.location.z)
            except Exception:
                pass
        return z_hint

    stone_count = 0
    planted_count = 0

    for isl in islands:
        bl = isl["bl"]
        br = isl["br"]
        cum_l = isl["cum_l"]
        cum_r = isl["cum_r"]
        span = float(isl["span"])
        z_hint = float(isl.get("z_hint", 0.0))
        surf_cls = str(isl.get("surface_class", "physical_stone"))
        target_cap = cap_planted if surf_cls == "physical_planted" else cap_stone

        n_seg = max(2, int(math.ceil(span / max(0.5, sample_step_m))))
        # Sample valid stations where width >= 0.30 m (cleanly trims razor-thin taper tips)
        stations: list[tuple[float, float, float, float, float, float, float, float]] = []
        for k in range(n_seg + 1):
            f = k / float(n_seg)
            s_cur = f * span
            pl = _sample_polyline_at_s_local(bl, cum_l, f * cum_l[-1])
            pr = _sample_polyline_at_s_local(br, cum_r, f * cum_r[-1])
            dx, dy = pr[0] - pl[0], pr[1] - pl[1]
            w = math.hypot(dx, dy)
            if w < 0.30:
                continue
            ux, uy = dx / w, dy / w
            ins = min(edge_inset_m, w * 0.12)
            ax, ay = pl[0] + ins * ux, pl[1] + ins * uy
            bx, by = pr[0] - ins * ux, pr[1] - ins * uy
            eff_w = max(0.20, w - 2.0 * ins)
            z_base = _road_z(0.5 * (ax + bx), 0.5 * (ay + by), z_hint)
            stations.append((ax, ay, bx, by, ux, uy, eff_w, z_base, s_cur))

        if len(stations) < 2:
            continue
        if surf_cls == "physical_planted":
            planted_count += 1
        else:
            stone_count += 1

        for i in range(len(stations) - 1):
            ax0, ay0, bx0, by0, u0x, u0y, w0, z0, s0 = stations[i]
            ax1, ay1, bx1, by1, u1x, u1y, w1, z1, s1 = stations[i + 1]

            b0 = min(chamfer_m, w0 * 0.18)
            b1 = min(chamfer_m, w1 * 0.18)
            cw0 = min(curb_top_width_m, max(0.04, (w0 - 2.0 * b0) * 0.38))
            cw1 = min(curb_top_width_m, max(0.04, (w1 - 2.0 * b1) * 0.38))

            zt0 = z0 + deck_elevation_m
            zt1 = z1 + deck_elevation_m
            zb0 = z0 - submerge_depth_m
            zb1 = z1 - submerge_depth_m

            # Outer base & bevel bottom on A and B sides
            ab0 = (ax0, ay0, zb0)
            ab1 = (ax1, ay1, zb1)
            ac0 = (ax0, ay0, zt0 - b0)
            ac1 = (ax1, ay1, zt1 - b1)
            at0 = (ax0 + b0 * u0x, ay0 + b0 * u0y, zt0)
            at1 = (ax1 + b1 * u1x, ay1 + b1 * u1y, zt1)
            ai0 = (ax0 + (b0 + cw0) * u0x, ay0 + (b0 + cw0) * u0y, zt0)
            ai1 = (ax1 + (b1 + cw1) * u1x, ay1 + (b1 + cw1) * u1y, zt1)

            bb0 = (bx0, by0, zb0)
            bb1 = (bx1, by1, zb1)
            bc0 = (bx0, by0, zt0 - b0)
            bc1 = (bx1, by1, zt1 - b1)
            bt0 = (bx0 - b0 * u0x, by0 - b0 * u0y, zt0)
            bt1 = (bx1 - b1 * u1x, by1 - b1 * u1y, zt1)
            bi0 = (bx0 - (b0 + cw0) * u0x, by0 - (b0 + cw0) * u0y, zt0)
            bi1 = (bx1 - (b1 + cw1) * u1x, by1 - (b1 + cw1) * u1y, zt1)

            na = (-0.5 * (u0x + u1x), -0.5 * (u0y + u1y), 0.0)
            nb = (0.5 * (u0x + u1x), 0.5 * (u0y + u1y), 0.0)

            # Granite curb vertical face + chamfer + top rim on side A
            _append_oriented_quad_ue(
                curb["vertices"], curb["triangles"], curb["normals"], curb["uvs"],
                ab0, ac0, ac1, ab1, na,
                [(s0 * 0.5, 0.0), (s0 * 0.5, 0.45), (s1 * 0.5, 0.45), (s1 * 0.5, 0.0)],
            )
            _append_oriented_quad_ue(
                curb["vertices"], curb["triangles"], curb["normals"], curb["uvs"],
                ac0, at0, at1, ac1, (na[0] * 0.707, na[1] * 0.707, 0.707),
                [(s0 * 0.5, 0.45), (s0 * 0.5, 0.55), (s1 * 0.5, 0.55), (s1 * 0.5, 0.45)],
            )
            _append_oriented_quad_ue(
                curb["vertices"], curb["triangles"], curb["normals"], curb["uvs"],
                at0, ai0, ai1, at1, (0.0, 0.0, 1.0),
                [(s0 * 0.5, 0.55), (s0 * 0.5, 0.90), (s1 * 0.5, 0.90), (s1 * 0.5, 0.55)],
            )

            # Granite curb vertical face + chamfer + top rim on side B
            _append_oriented_quad_ue(
                curb["vertices"], curb["triangles"], curb["normals"], curb["uvs"],
                bb0, bc0, bc1, bb1, nb,
                [(s0 * 0.5, 0.0), (s0 * 0.5, 0.45), (s1 * 0.5, 0.45), (s1 * 0.5, 0.0)],
            )
            _append_oriented_quad_ue(
                curb["vertices"], curb["triangles"], curb["normals"], curb["uvs"],
                bc0, bt0, bt1, bc1, (nb[0] * 0.707, nb[1] * 0.707, 0.707),
                [(s0 * 0.5, 0.45), (s0 * 0.5, 0.55), (s1 * 0.5, 0.55), (s1 * 0.5, 0.45)],
            )
            _append_oriented_quad_ue(
                curb["vertices"], curb["triangles"], curb["normals"], curb["uvs"],
                bi0, bt0, bt1, bi1, (0.0, 0.0, 1.0),
                [(s0 * 0.5, 0.55), (s0 * 0.5, 0.90), (s1 * 0.5, 0.90), (s1 * 0.5, 0.55)],
            )

            # Interior top cap (stone paving or planted grass) when wide enough beyond both granite rims
            rem0 = w0 - 2.0 * (b0 + cw0)
            rem1 = w1 - 2.0 * (b1 + cw1)
            if rem0 > 0.04 or rem1 > 0.04:
                _append_oriented_quad_ue(
                    target_cap["vertices"], target_cap["triangles"], target_cap["normals"], target_cap["uvs"],
                    ai0, bi0, bi1, ai1, (0.0, 0.0, 1.0),
                    [(ai0[0] * 0.25, ai0[1] * 0.25), (bi0[0] * 0.25, bi0[1] * 0.25),
                     (bi1[0] * 0.25, bi1[1] * 0.25), (ai1[0] * 0.25, ai1[1] * 0.25)],
                )
            else:
                # Narrow granite island (< 35 cm): bridge top seamlessly with granite curbstone
                _append_oriented_quad_ue(
                    curb["vertices"], curb["triangles"], curb["normals"], curb["uvs"],
                    at0, bt0, bt1, at1, (0.0, 0.0, 1.0),
                    [(s0 * 0.5, 0.55), (s0 * 0.5, 0.95), (s1 * 0.5, 0.95), (s1 * 0.5, 0.55)],
                )

        # Watertight granite end-caps closing both longitudinal tips of the raised island
        for idx_e, idx_n in ((0, 1), (len(stations) - 1, len(stations) - 2)):
            ae_x, ae_y, be_x, be_y, uex, uey, we, ze, _ = stations[idx_e]
            an_x, an_y, bn_x, bn_y, *_ = stations[idx_n]
            tx = 0.5 * (ae_x + be_x) - 0.5 * (an_x + bn_x)
            ty = 0.5 * (ae_y + be_y) - 0.5 * (an_y + bn_y)
            tl = math.hypot(tx, ty)
            ncap = (tx / tl, ty / tl, 0.0) if tl > 1e-6 else (1.0, 0.0, 0.0)
            be = min(chamfer_m, we * 0.18)
            _append_oriented_quad_ue(
                curb["vertices"], curb["triangles"], curb["normals"], curb["uvs"],
                (ae_x, ae_y, ze - submerge_depth_m),
                (ae_x + be * uex, ae_y + be * uey, ze + deck_elevation_m),
                (be_x - be * uex, be_y - be * uey, ze + deck_elevation_m),
                (be_x, be_y, ze - submerge_depth_m),
                ncap,
                [(0.0, 0.0), (0.0, 0.45), (we * 0.5, 0.45), (we * 0.5, 0.0)],
            )

    return {
        "curb": curb,
        "cap_stone": cap_stone,
        "cap_planted": cap_planted,
        "metrics": {
            "total_islands": stone_count + planted_count,
            "stone_islands": stone_count,
            "planted_islands": planted_count,
            "curb_vertices": len(curb["vertices"]),
            "stone_vertices": len(cap_stone["vertices"]),
            "planted_vertices": len(cap_planted["vertices"]),
        },
    }


# =============================================================================
# 4. Feature #2: Building Roof Material & Color Classifier
# =============================================================================

def classify_building_roof_satellite(
    sampler: SatelliteTileSampler,
    poly_xy: Sequence[tuple[float, float]],
    zoom: int = 17,
) -> dict[str, Any] | None:
    """
    Samples the eroded interior of a building footprint on satellite imagery and
    classifies its roof archetype:
      - `"roofs_green"`      : Living green / sedum vegetated rooftop
      - `"roofs_terracotta"` : Warm red/orange terracotta clay tiles
      - `"roofs_pitched"`    : Dark slate / anthracite / charcoal roof
      - `"roofs_flat"`       : Light grey / gravel / concrete flat roof
    Returns `None` if footprint is too small, shadowed, or lacks imagery.
    """
    if len(poly_xy) < 3:
        return None
    xs = [p[0] for p in poly_xy]
    ys = [p[1] for p in poly_xy]
    dx, dy = max(xs) - min(xs), max(ys) - min(ys)
    if min(dx, dy) < 4.5 or (dx * dy) < 25.0:
        return None

    erode_m = min(2.0, min(dx, dy) * 0.22)
    rgb = sampler.sample_polygon_pixels(poly_xy, zoom=zoom, step_m=1.0, erode_m=erode_m, max_samples=400)
    if len(rgb) < 6:
        return None

    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    lum = (r + g + b) / 3.0
    # Drop pitch-black cast shadows from adjacent towers before computing roof medians
    lit = lum >= 36.0
    if int(np.sum(lit)) < max(4, int(len(rgb) * 0.30)):
        return None
    r, g, b, lum = r[lit], g[lit], b[lit], lum[lit]

    med_r = float(np.median(r))
    med_g = float(np.median(g))
    med_b = float(np.median(b))
    med_lum = float(np.median(lum))

    nexg = (2.0 * g - r - b) / (r + g + b + 1e-5)
    # Real living green roofs absorb blue strongly (g - b >= 22, r >= b - 4);
    # cool cyan/grey sensor casts & copper patina have low (g - b) or b > r.
    veg_frac = float(np.mean((nexg >= 0.125) & ((g - r) >= 14.0) & ((g - b) >= 22.0) & (r >= b - 4.0)))
    mean_nexg = float(np.mean(nexg))

    terra_mask = (r >= 95.0) & ((r - b) >= 18.0) & ((r - g) >= 7.0) & (g < 185.0)
    terra_frac = float(np.mean(terra_mask))

    if veg_frac >= 0.34 and mean_nexg >= 0.115:
        roof_key = "roofs_green"
    elif terra_frac >= 0.30 or (med_r >= 105.0 and (med_r - med_b) >= 20.0 and (med_r - med_g) >= 8.0 and med_g < 185.0):
        roof_key = "roofs_terracotta"
    elif med_lum < 105.0:
        roof_key = "roofs_pitched"
    else:
        roof_key = "roofs_flat"

    return {
        "roof_key": roof_key,
        "median_rgb": [round(med_r, 1), round(med_g, 1), round(med_b, 1)],
        "median_lum": round(med_lum, 1),
        "veg_fraction": round(veg_frac, 3),
        "terracotta_fraction": round(terra_frac, 3),
        "samples": int(len(r)),
    }


def classify_buildings_roofs_batch(
    sampler: SatelliteTileSampler,
    footprints: Sequence[Any],
    project_coord_fn: Callable[[float, float], tuple[float, float, float]],
    zoom: int = 17,
) -> tuple[dict[str, str], list[dict[str, Any]], dict[str, int]]:
    """Prefetches overview tiles and classifies roof archetypes across all OSM footprints."""
    projected: list[tuple[str, list[tuple[float, float]]]] = []
    boxes: list[tuple[float, float, float, float]] = []
    for fp in footprints:
        if not getattr(fp, "nodes", None) or len(fp.nodes) < 3:
            continue
        pts = [project_coord_fn(lat, lon)[:2] for lat, lon in fp.nodes]
        projected.append((str(fp.osm_id), pts))
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        boxes.append((min(xs), min(ys), max(xs), max(ys)))

    sampler.prefetch_tiles_for_world_boxes(boxes, zoom=zoom, max_tiles=120)

    overrides: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    counts: dict[str, int] = {
        "roofs_terracotta": 0,
        "roofs_pitched": 0,
        "roofs_flat": 0,
        "roofs_green": 0,
        "skipped": 0,
    }
    for osm_id, pts in projected:
        res = classify_building_roof_satellite(sampler, pts, zoom=zoom)
        if res is None:
            counts["skipped"] += 1
            continue
        rk = res["roof_key"]
        overrides[osm_id] = rk
        counts[rk] = counts.get(rk, 0) + 1
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        records.append({
            "osm_id": osm_id,
            "center_xy": [round(cx, 1), round(cy, 1)],
            "roof_key": rk,
            "median_rgb": res["median_rgb"],
            "polygon": [[round(p[0], 1), round(p[1], 1)] for p in pts[:24]],
        })
    return overrides, records, counts


# =============================================================================
# 5. Feature #3: Building-Setback Lawn vs. Paved Forecourt Classifier
# =============================================================================

def classify_setback_polygon_satellite(
    sampler: SatelliteTileSampler,
    poly_xy: Sequence[tuple[float, float]],
    zoom: int = 17,
) -> dict[str, Any]:
    """
    Classifies a width-gated sidewalk-to-building setback polygon into:
      - `"grass"`: Green lawn, garden, planted verge, or shadowed soil (default).
      - `"paved"`: Bright, neutral stone plaza / concrete forecourt / paved courtyard.
    """
    rgb = sampler.sample_polygon_pixels(poly_xy, zoom=zoom, step_m=0.6, erode_m=0.35, max_samples=500)
    if len(rgb) < 4:
        return {"surface": "grass", "reason": "insufficient_samples", "veg_fraction": 0.0, "median_lum": 0.0}

    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    lum = (r + g + b) / 3.0
    med_lum = float(np.median(lum))
    if med_lum < 38.0:
        return {"surface": "grass", "reason": "shadow_fallback", "veg_fraction": 0.0, "median_lum": round(med_lum, 1)}

    nexg = (2.0 * g - r - b) / (r + g + b + 1e-5)
    veg_frac = float(np.mean((nexg > 0.09) & ((g - r) >= 8.0) & ((g - b) >= 14.0)))
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    med_chroma = float(np.median(chroma))
    bright_neutral_frac = float(np.mean((lum >= 118.0) & (chroma <= 26.0)))

    if veg_frac >= 0.14:
        surface = "grass"
        reason = "vegetation_detected"
    elif (med_lum >= 120.0 and med_chroma <= 26.0 and veg_frac < 0.08) or (bright_neutral_frac >= 0.55 and veg_frac < 0.06):
        surface = "paved"
        reason = "paved_forecourt_detected"
    else:
        surface = "grass"
        reason = "default_lawn"

    return {
        "surface": surface,
        "reason": reason,
        "veg_fraction": round(veg_frac, 3),
        "median_lum": round(med_lum, 1),
        "median_chroma": round(med_chroma, 1),
        "bright_neutral_frac": round(bright_neutral_frac, 3),
    }


# =============================================================================
# 6. Feature #4: Road Surface & Bike Lane Color Verifier
# =============================================================================

def classify_bike_lane_surface_satellite(
    sampler: SatelliteTileSampler,
    stations_3d: Sequence[tuple[float, float, float, float, float, float, float]],
    zoom: int = 19,
) -> dict[str, Any]:
    """
    Samples a bike-lane corridor `(lx, ly, zl, rx, ry, zr, s)` on high-res aerial
    imagery to classify its true surface color: `"red"`, `"green"`, or `"asphalt"`.
    """
    if len(stations_3d) < 2:
        return {"color": "red", "reason": "short_fallback", "red_fraction": 0.0, "green_fraction": 0.0}

    qxs_l: list[float] = []
    qys_l: list[float] = []
    stride = max(1, len(stations_3d) // 40)
    for st in stations_3d[::stride]:
        lx, ly, _zl, rx, ry, _zr, _s = st
        for tv in (0.30, 0.50, 0.70):
            qxs_l.append(lx + tv * (rx - lx))
            qys_l.append(ly + tv * (ry - ly))

    rgb, valid = sampler.sample_points_rgb(np.array(qxs_l), np.array(qys_l), zoom=zoom)
    rgb = rgb[valid]
    if len(rgb) < 4:
        return {"color": "red", "reason": "no_imagery", "red_fraction": 0.0, "green_fraction": 0.0}

    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    lum = (r + g + b) / 3.0
    # Exclude deep shadows and specular white paint/roofs
    mid = (lum >= 40.0) & (lum <= 210.0)
    if int(np.sum(mid)) < 4:
        return {"color": "asphalt", "reason": "shadow_fallback", "red_fraction": 0.0, "green_fraction": 0.0}
    r, g, b = r[mid], g[mid], b[mid]

    # Require authentic paint saturation so slight ESRI olive/greenish-grey asphalt
    # white-balance casts (G - R ~ +8..12) are classified as neutral asphalt, not green paint!
    nexg = (2.0 * g - r - b) / (r + g + b + 1e-5)
    red_frac = float(np.mean((r >= 80.0) & ((r - g) >= 12.0) & ((r - b) >= 16.0)))
    green_frac = float(np.mean((g >= 70.0) & ((g - r) >= 22.0) & ((g - b) >= 18.0) & (nexg >= 0.14)))
    med_rg = float(np.median(r - g))
    med_rb = float(np.median(r - b))
    med_gr = float(np.median(g - r))
    med_gb = float(np.median(g - b))

    if red_frac >= 0.24 or (med_rg >= 10.0 and med_rb >= 14.0):
        color = "red"
        reason = "red_tint_detected"
    elif green_frac >= 0.24 or (med_gr >= 22.0 and med_gb >= 18.0):
        color = "green"
        reason = "green_tint_detected"
    else:
        color = "asphalt"
        reason = "neutral_asphalt"

    return {
        "color": color,
        "reason": reason,
        "red_fraction": round(red_frac, 3),
        "green_fraction": round(green_frac, 3),
        "median_rgb": [round(float(np.median(r)), 1), round(float(np.median(g)), 1), round(float(np.median(b)), 1)],
    }


def classify_road_surfaces_cobblestone(
    sampler: SatelliteTileSampler,
    carla_map: Any,
    xodr_xml: str,
    zoom: int = 19,
    max_roads: int = 150,
) -> dict[str, Any]:
    """
    Audits representative non-junction driving road segments against high-res aerial
    imagery to detect cobblestone/stone-paved streets vs. dark asphalt.
    """
    if carla_map is None or not xodr_xml:
        return {"total_audited": 0, "cobblestone_roads": [], "asphalt_count": 0}

    import xml.etree.ElementTree as ET
    root = ET.fromstring(xodr_xml)
    candidates: list[tuple[int, list[tuple[float, float]]]] = []
    boxes: list[tuple[float, float, float, float]] = []

    for road in root.findall("road"):
        if int(road.get("junction", "-1")) != -1:
            continue
        length = float(road.get("length", "0.0"))
        if length < 12.0:
            continue
        rid = int(road.get("id", "0"))
        pts: list[tuple[float, float]] = []
        n_s = min(20, max(6, int(length / 4.0)))
        for k in range(n_s):
            s_q = 2.0 + (length - 4.0) * (k / max(1, n_s - 1))
            for lid in (-1, 1, -2, 2):
                wp = carla_map.get_waypoint_xodr(rid, lid, s_q)
                if wp is not None and wp.lane_type == carla.LaneType.Driving:
                    pts.append((float(wp.transform.location.x), float(wp.transform.location.y)))
                    break
        if len(pts) >= 5:
            candidates.append((rid, pts))
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            boxes.append((min(xs) - 2.0, min(ys) - 2.0, max(xs) + 2.0, max(ys) + 2.0))
        if len(candidates) >= max_roads:
            break

    if not candidates:
        return {"total_audited": 0, "cobblestone_roads": [], "asphalt_count": 0}

    sampler.prefetch_tiles_for_world_boxes(boxes, zoom=zoom, max_tiles=120)

    cobble_roads: list[dict[str, Any]] = []
    asphalt_count = 0
    for rid, pts in candidates:
        # Sample small 3x3 cross at each station to measure micro-texture + warm stone reflectance
        qxs: list[float] = []
        qys: list[float] = []
        for px, py in pts:
            for ox in (-0.35, 0.0, 0.35):
                for oy in (-0.35, 0.0, 0.35):
                    qxs.append(px + ox)
                    qys.append(py + oy)
        rgb, valid = sampler.sample_points_rgb(np.array(qxs), np.array(qys), zoom=zoom)
        rgb = rgb[valid]
        if len(rgb) < 12:
            continue
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        lum = (r + g + b) / 3.0
        lit = (lum >= 45.0) & (lum <= 215.0)
        if int(np.sum(lit)) < 10:
            asphalt_count += 1
            continue
        r, g, b, lum = r[lit], g[lit], b[lit], lum[lit]
        med_lum = float(np.median(lum))
        warm_rb = float(np.median(r - b))
        lum_std = float(np.std(lum))
        # Historic stone / cobblestone streets are warmer & brighter with higher texture roughness
        if med_lum >= 132.0 and warm_rb >= 6.0 and lum_std >= 14.0:
            cobble_roads.append({
                "road_id": rid,
                "center_xy": [round(pts[len(pts) // 2][0], 1), round(pts[len(pts) // 2][1], 1)],
                "median_lum": round(med_lum, 1),
                "warm_rb": round(warm_rb, 1),
                "texture_std": round(lum_std, 1),
            })
        else:
            asphalt_count += 1

    return {
        "total_audited": len(cobble_roads) + asphalt_count,
        "cobblestone_roads": cobble_roads,
        "asphalt_count": asphalt_count,
    }


# =============================================================================
# 7. Feature #5: Crosswalk White-Paint Reflectance Verifier
# =============================================================================

def classify_crosswalk_marking_satellite(
    sampler: SatelliteTileSampler,
    cw: Any,
    zoom: int = 19,
    step_m: float = 0.18,
) -> dict[str, Any]:
    """
    Inspects a candidate crosswalk (`CrosswalkItem`) on high-res aerial imagery to
    verify whether painted white zebra stripes exist across the carriageway:
      - `"zebra"`            : Periodic bright white bars (~0.6–1.6 m wavelength) detected
                               OR shadow/imagery fallback (conservative).
      - `"signalized_guide"` : Unmarked / signalized asphalt crossing with no zebra bars ->
                               render authentic parallel dashed pedestrian guide lines.
    """
    cx, cy, _cz = cw.location
    yaw_rad = math.radians(cw.heading_deg)
    tx, ty = math.cos(yaw_rad), math.sin(yaw_rad)    # along traffic (along zebra bars)
    nx, ny = -math.sin(yaw_rad), math.cos(yaw_rad)   # across carriageway (perpendicular to zebra bars)

    L = max(1.8, float(cw.corridor_length))
    W = max(2.4, float(cw.carriageway_width) - 0.6)
    n_along = max(7, min(21, int(round(L / step_m))))
    n_across = max(16, min(90, int(round(W / step_m))))

    qxs = np.empty(n_along * n_across, dtype=np.float64)
    qys = np.empty(n_along * n_across, dtype=np.float64)
    k = 0
    for ia in range(n_along):
        da = ((ia + 0.5) / n_along - 0.5) * (L * 0.78)
        for ic in range(n_across):
            dc = ((ic + 0.5) / n_across - 0.5) * W
            qxs[k] = cx + da * tx + dc * nx
            qys[k] = cy + da * ty + dc * ny
            k += 1

    rgb_flat, valid_flat = sampler.sample_points_rgb(qxs, qys, zoom=zoom)
    if len(valid_flat) == 0 or float(np.mean(valid_flat)) < 0.65:
        return {
            "crossing_type": cw.crossing_type,
            "verified_zebra": True,
            "reason": "no_imagery",
            "zebra_fft_peak": 0.0,
            "zebra_contrast": 0.0,
            "median_lum": 0.0,
        }

    patch = rgb_flat.reshape((n_along, n_across, 3))
    lum = patch.mean(axis=2)
    med_lum = float(np.median(lum))

    # Shadow guard: keep OSM crossing type when crossing is buried in deep building shadow
    if med_lum < 38.0:
        return {
            "crossing_type": cw.crossing_type,
            "verified_zebra": True,
            "reason": "shadow_fallback",
            "zebra_fft_peak": 0.0,
            "zebra_contrast": 0.0,
            "median_lum": round(med_lum, 1),
        }

    # Average along the bar axis (boosts bar SNR by ~3-4x while suppressing cars/noise)
    log_l = np.log(np.maximum(lum, 5.0) + 15.0)
    prof = np.mean(log_l, axis=0)  # shape (n_across,)

    # Shadow-invariant high-pass across road (window ~2.4 m)
    win = max(5, min((n_across // 2) * 2 + 1, int(round(2.4 / step_m)) | 1))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    low = np.convolve(np.pad(prof, win // 2, mode="edge"), kernel, mode="valid")
    hp = prof - low

    spec = np.abs(np.fft.rfft(hp)) ** 2
    freqs = np.fft.rfftfreq(len(hp), d=step_m)
    # Standard zebra stripe pitch: 0.65 m .. 1.60 m -> 0.62 .. 1.55 cyc/m
    band = (freqs >= 0.62) & (freqs <= 1.55)
    hp_band = freqs >= 0.30
    fft_peak = float(np.max(spec[band])) / (float(np.sum(spec[hp_band])) + 1e-8) if np.any(band) else 0.0

    # Peak-to-trough Weber contrast of transverse profile
    p90 = float(np.percentile(hp, 90))
    p10 = float(np.percentile(hp, 10))
    contrast = p90 - p10

    # Also check white-paint neutrality on bright peaks
    bright_col_mask = hp >= np.percentile(hp, 78)
    bright_rgb = patch[:, bright_col_mask, :].reshape(-1, 3)
    if len(bright_rgb) > 0:
        chroma_bright = float(np.median(np.max(bright_rgb, axis=1) - np.min(bright_rgb, axis=1)))
    else:
        chroma_bright = 50.0

    is_zebra = (fft_peak >= 0.24 and contrast >= 0.13 and chroma_bright <= 32.0) or (
        fft_peak >= 0.36 and contrast >= 0.09 and chroma_bright <= 30.0
    )

    return {
        "crossing_type": "zebra" if is_zebra else "signalized_guide",
        "verified_zebra": bool(is_zebra),
        "reason": "zebra_bars_detected" if is_zebra else "unmarked_or_signalized_guide",
        "zebra_fft_peak": round(fft_peak, 3),
        "zebra_contrast": round(contrast, 3),
        "bright_chroma": round(chroma_bright, 1),
        "median_lum": round(med_lum, 1),
    }


def verify_crosswalks_batch(
    sampler: SatelliteTileSampler,
    crosswalks: Sequence[Any],
    zoom: int = 19,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Prefetches zoom-19 tiles and classifies every crosswalk in place."""
    boxes = [
        (
            cw.location[0] - cw.carriageway_width * 0.6 - 2.0,
            cw.location[1] - cw.carriageway_width * 0.6 - 2.0,
            cw.location[0] + cw.carriageway_width * 0.6 + 2.0,
            cw.location[1] + cw.carriageway_width * 0.6 + 2.0,
        )
        for cw in crosswalks
    ]
    sampler.prefetch_tiles_for_world_boxes(boxes, zoom=zoom, max_tiles=200)

    records: list[dict[str, Any]] = []
    counts = {"zebra_confirmed": 0, "signalized_guide": 0, "shadow_or_skipped": 0, "shadow_inherited_guide": 0}
    for cw in crosswalks:
        res = classify_crosswalk_marking_satellite(sampler, cw, zoom=zoom)
        if res["reason"] in ("shadow_fallback", "no_imagery"):
            counts["shadow_or_skipped"] += 1
        elif res["crossing_type"] == "zebra":
            cw.crossing_type = "zebra"
            counts["zebra_confirmed"] += 1
        else:
            cw.crossing_type = "signalized_guide"
            counts["signalized_guide"] += 1
        records.append({
            "crosswalk_id": cw.crosswalk_id,
            "location": [round(cw.location[0], 1), round(cw.location[1], 1)],
            **res,
        })

    # Intersection consistency pass: if an arm sits in a dark building shadow
    # (`shadow_fallback`) while sunlit sibling arms on the SAME intersection (<= 38 m)
    # are unanimously `signalized_guide` (and none are confirmed `zebra`), inherit
    # `signalized_guide` so all arms of a signalized intersection stay consistent.
    for idx, cw in enumerate(crosswalks):
        rec = records[idx]
        if rec.get("reason") != "shadow_fallback":
            continue
        cx, cy = cw.location[0], cw.location[1]
        near_sig = 0
        near_zeb = 0
        for j, other in enumerate(crosswalks):
            if j == idx:
                continue
            orec = records[j]
            if orec.get("reason") in ("shadow_fallback", "no_imagery", "shadow_inherited_intersection_guide"):
                continue
            if math.hypot(other.location[0] - cx, other.location[1] - cy) <= 38.0:
                if orec.get("crossing_type") == "signalized_guide":
                    near_sig += 1
                elif orec.get("crossing_type") == "zebra":
                    near_zeb += 1
        if near_sig >= 1 and near_zeb == 0:
            cw.crossing_type = "signalized_guide"
            rec["crossing_type"] = "signalized_guide"
            rec["verified_zebra"] = False
            rec["reason"] = "shadow_inherited_intersection_guide"
            counts["shadow_or_skipped"] = max(0, counts["shadow_or_skipped"] - 1)
            counts["signalized_guide"] += 1
            counts["shadow_inherited_guide"] += 1

    return records, counts


# =============================================================================
# 8. Manifest Serialization & Multi-Panel Diagnostic Visual Overlay
# =============================================================================

def save_satellite_comparison_manifest(
    report: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Saves structured satellite-comparison results to `Placements/satellite_comparison.json`."""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return p


def render_satellite_comparison_overlay(
    sampler: SatelliteTileSampler,
    report: dict[str, Any],
    map_bounds_xy: tuple[float, float, float, float],
    output_path: str | Path,
) -> Path | None:
    """
    Renders a multi-panel diagnostic verification figure:
      - Top-Left: Map-wide overview of classified Physical Islands (amber/green) vs.
                  Painted Gores (cyan) and Setback Lawns vs. Paved Forecourts.
      - Top-Right: Satellite-classified Building Roofs map (Terracotta / Slate / Flat / Green).
      - Bottom Strip: Zoom-19 high-res inset crops of real Physical Islands vs. Painted Gores
                      with exact 2D structure-tensor metrics overlaid.
    """
    ov = sampler.build_overview_image(map_bounds_xy, max_dim_px=760, zoom=17)
    if ov is None:
        return None
    base_im, w2p = ov
    pw, ph = base_im.size

    # Panel 1: Islands, Gores & Setbacks overview
    p1 = base_im.convert("RGBA")
    ov1 = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d1 = ImageDraw.Draw(ov1)

    setback_recs = report.get("setbacks", {}).get("records", [])
    for rec in setback_recs:
        pts = [w2p(x, y) for x, y in rec.get("polygon", [])]
        if len(pts) >= 3:
            if rec.get("surface") == "paved":
                d1.polygon(pts, fill=(140, 175, 225, 110), outline=(180, 215, 255, 200))
            else:
                d1.polygon(pts, fill=(45, 195, 75, 110), outline=(70, 240, 100, 200))

    island_recs = report.get("islands", {}).get("gore_records", [])
    for rec in island_recs:
        cx, cy = rec.get("center_xy", [0.0, 0.0])
        px, py = w2p(cx, cy)
        cls = rec.get("classification", "painted_gore")
        col = (0, 225, 255, 240) if cls == "painted_gore" else (
            (55, 235, 90, 240) if cls == "physical_planted" else (255, 170, 30, 240)
        )
        d1.ellipse([px - 6, py - 6, px + 6, py + 6], fill=col, outline=(0, 0, 0, 255))

    p1 = Image.alpha_composite(p1, ov1).convert("RGB")
    t1 = ImageDraw.Draw(p1)
    isl_m = report.get("islands", {}).get("summary", {})
    sb_m = report.get("setbacks", {}).get("summary", {})
    t1.rectangle([6, 6, pw - 6, 36], fill=(12, 14, 18))
    t1.text(
        (12, 14),
        f"1. Islands (Amber/Green={isl_m.get('physical_islands', 0)}) vs Painted Gores (Cyan={isl_m.get('painted_gores', 0)}) | Setbacks Grass={sb_m.get('grass', 0)} Paved={sb_m.get('paved', 0)}",
        fill=(255, 255, 255),
    )

    # Panel 2: Building Roof Classification overview
    p2 = base_im.convert("RGBA")
    ov2 = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d2 = ImageDraw.Draw(ov2)
    roof_palette = {
        "roofs_terracotta": ((215, 82, 48, 175), (255, 125, 85, 240)),
        "roofs_pitched": ((65, 72, 92, 175), (120, 130, 160, 220)),
        "roofs_flat": ((200, 204, 210, 155), (235, 238, 242, 220)),
        "roofs_green": ((42, 185, 72, 195), (90, 245, 120, 240)),
    }
    for rec in report.get("roofs", {}).get("records", []):
        pts = [w2p(x, y) for x, y in rec.get("polygon", [])]
        if len(pts) >= 3:
            fill_c, out_c = roof_palette.get(rec.get("roof_key", "roofs_flat"), roof_palette["roofs_flat"])
            d2.polygon(pts, fill=fill_c, outline=out_c)
    p2 = Image.alpha_composite(p2, ov2).convert("RGB")
    t2 = ImageDraw.Draw(p2)
    rf_m = report.get("roofs", {}).get("counts", {})
    t2.rectangle([6, 6, pw - 6, 36], fill=(12, 14, 18))
    t2.text(
        (12, 14),
        f"2. Satellite Roofs: Terracotta={rf_m.get('roofs_terracotta', 0)} Slate={rf_m.get('roofs_pitched', 0)} Flat={rf_m.get('roofs_flat', 0)} Green={rf_m.get('roofs_green', 0)}",
        fill=(255, 255, 255),
    )

    # Bottom Strip: Up to 6 high-res Zoom-19 inset tiles (mix of physical islands & painted gores)
    phys_list = [r for r in island_recs if r.get("classification") != "painted_gore"]
    paint_list = [r for r in island_recs if r.get("classification") == "painted_gore"]
    picks = phys_list[:3] + paint_list[:3]
    if len(picks) < 6:
        for r in island_recs:
            if r not in picks:
                picks.append(r)
            if len(picks) >= 6:
                break

    total_w = pw * 2 + 12
    inset_h = 220 if picks else 0
    out_h = ph + (inset_h + 12 if picks else 0)
    canvas = Image.new("RGB", (total_w, out_h), (18, 20, 24))
    canvas.paste(p1, (0, 0))
    canvas.paste(p2, (pw + 12, 0))

    if picks:
        cell_w = total_w // len(picks)
        cell_sz = min(cell_w - 6, inset_h)
        for idx, rec in enumerate(picks):
            cx, cy = rec.get("center_xy", [0.0, 0.0])
            patch_res = sampler.crop_world_patch(cx, cy, half_m=18.0, size_px=cell_sz, zoom=19)
            if patch_res is None:
                continue
            crop_im, c_w2p = patch_res
            dc = ImageDraw.Draw(crop_im)
            cls = rec.get("classification", "painted_gore")
            out_col = (0, 230, 255) if cls == "painted_gore" else (
                (60, 245, 95) if cls == "physical_planted" else (255, 175, 35)
            )
            poly_xy = rec.get("polygon", [])
            if len(poly_xy) >= 3:
                cpts = [c_w2p(x, y) for x, y in poly_xy]
                dc.polygon(cpts, outline=out_col)
            dc.rectangle([0, 0, cell_sz, 24], fill=(10, 12, 16))
            tag = "PAINTED GORE" if cls == "painted_gore" else ("PLANTED ISL" if cls == "physical_planted" else "STONE ISLAND")
            dc.text((5, 5), f"{tag} (coh={rec.get('diag_coherence', 0.0):.2f})", fill=out_col)
            canvas.paste(crop_im, (idx * cell_w + (cell_w - cell_sz) // 2, ph + 12))

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p)
    return out_p
