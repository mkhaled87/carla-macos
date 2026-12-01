#!/usr/bin/env python3
"""
Satellite & Aerial Imagery Integration Engine for CARLA Map Maker.

Milestone 12 (M12):
  - Fetches and caches high-resolution aerial orthophoto / satellite tiles
    (e.g., ESRI World Imagery / OpenAerialMap / Bavaria DOP20) across map bounds.
  - Computes spectral indices:
      * Excess Green Index (ExG = 2G - R - B) & Normalized ExG (NExG)
      * Neutral-reflectance asphalt/pavement luminance and variance indices
  - Cross-references unbuilt parcels: BBox \\ (OSM Buildings ∪ OpenDRIVE Roads)
  - Identifies:
      1. Green Park & Garden Canopies: Populates dense grass terrain layers and
         native CARLA 3D trees (Oak, Maple, Pine, Cypress) and bushes.
      2. Open Surface Parking Lots: Generates asphalt ground geometry, standard
         white parking stall marking lines (2.5m x 5.0m), and curbside/lot parked
         vehicles from CARLA's vehicle catalog.
  - Renders 4-panel diagnostic visual feedback orthophoto overlays.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Any, Callable, Sequence
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import carla
except ImportError:
    carla = None  # type: ignore[assignment]

try:
    from Util.MapBuilder.cmesh import write_cmesh_file
    from Util.MapBuilder.osm_buildings import triangulate_polygon_2d
    from Util.MapBuilder.osm_crosswalks import make_lat_lon_projector
    from Util.MapBuilder.osm_terrain import (
        TerrainPolygon,
        build_road_corridor_grid_for_terrain,
        carve_and_triangulate_landuse_polygon,
        point_in_polygon_2d,
        triangulate_terrain_polygon,
    )
    from Util.MapBuilder.osm_vegetation import (
        CARLA_CONIFER_TREES,
        CARLA_DECIDUOUS_TREES,
        CARLA_BUSH_ASSETS,
        CARLA_PLAZA_PLANTERS,
        generate_trunk_obstacle_proxy,
    )
    from Util.MapBuilder.osm_clutter import (
        FACTORY_PAINT_COLORS,
        PARKED_CAR_BLUEPRINTS,
        ClutterItem,
    )
except ImportError:
    from cmesh import write_cmesh_file
    from osm_buildings import triangulate_polygon_2d
    from osm_crosswalks import make_lat_lon_projector
    from osm_terrain import (
        TerrainPolygon,
        build_road_corridor_grid_for_terrain,
        carve_and_triangulate_landuse_polygon,
        point_in_polygon_2d,
        triangulate_terrain_polygon,
    )
    from osm_vegetation import (
        CARLA_CONIFER_TREES,
        CARLA_DECIDUOUS_TREES,
        CARLA_BUSH_ASSETS,
        CARLA_PLAZA_PLANTERS,
        generate_trunk_obstacle_proxy,
    )
    from osm_clutter import (
        FACTORY_PAINT_COLORS,
        PARKED_CAR_BLUEPRINTS,
        ClutterItem,
    )


def _dist_point_to_polyline_2d(px: float, py: float, pts: Sequence[tuple[float, float]]) -> float:
    best = float("inf")
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            d = math.hypot(px - ax, py - ay)
        else:
            t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
            d = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
        if d < best:
            best = d
    return best


def is_location_on_road(
    gx: float,
    gy: float,
    gz: float,
    carla_map: Any,
    buffer_m: float = 1.8,
    include_sidewalk: bool = False,
) -> bool:
    """Checks if a location is on or near an active OpenDRIVE roadway (and optionally sidewalk)."""
    if carla_map is None or carla is None:
        return False
    try:
        roadway_mask = (
            carla.LaneType.Driving
            | carla.LaneType.Biking
            | carla.LaneType.Shoulder
            | carla.LaneType.Parking
            | carla.LaneType.Restricted
            | carla.LaneType.Bidirectional
            | carla.LaneType.Stop
        )
        direct_mask = roadway_mask | carla.LaneType.Sidewalk if include_sidewalk else roadway_mask
        loc = carla.Location(gx, gy, gz)
        wp = carla_map.get_waypoint(
            loc,
            project_to_road=False,
            lane_type=direct_mask,
        )
        if wp is not None:
            return True
        nearest = carla_map.get_waypoint(
            loc,
            project_to_road=True,
            lane_type=roadway_mask,
        )
        if nearest is not None:
            d = math.hypot(gx - nearest.transform.location.x, gy - nearest.transform.location.y)
            if d < (0.5 * nearest.lane_width + buffer_m):
                return True
        if include_sidewalk:
            sw = carla_map.get_waypoint(
                loc,
                project_to_road=True,
                lane_type=carla.LaneType.Sidewalk,
            )
            if sw is not None:
                d_sw = math.hypot(gx - sw.transform.location.x, gy - sw.transform.location.y)
                if d_sw < (0.5 * sw.lane_width + 0.35):
                    return True
    except Exception:
        pass
    return False


@dataclass
class FoliageItem:
    """Represents a foliage item for serialization."""
    item_id: str
    category: str
    asset_path: str
    location: tuple[float, float, float]
    rotation: tuple[float, float, float]
    scale: float
    source: str = "satellite_canopy"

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


# =============================================================================
# 1. Geographic Tile & Coordinate Conversions
# =============================================================================

def deg2num(lat_deg: float, lon_deg: float, zoom: int) -> tuple[int, int]:
    """Converts geographic WGS84 (lat, lon) to Web Mercator tile indices."""
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def num2deg(xtile: int | float, ytile: int | float, zoom: int) -> tuple[float, float]:
    """Converts Web Mercator tile index to geographic WGS84 (lat, lon) of tile top-left corner."""
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return lat_deg, lon_deg


@dataclass
class SatelliteMetadata:
    """Georeferencing metadata for an aerial orthophoto / satellite image."""
    image_path: Path
    width: int
    height: int
    zoom: int
    tile_x0: int
    tile_x1: int
    tile_y0: int
    tile_y1: int
    bounds_geo: tuple[float, float, float, float]  # (min_lat, min_lon, max_lat, max_lon)
    is_synthetic: bool = False

    def geo_to_pixel(self, lat: float, lon: float) -> tuple[float, float]:
        """Maps WGS84 (lat, lon) to image pixel coordinate (px, py)."""
        lat_rad = math.radians(lat)
        n = 2.0 ** self.zoom
        x_frac = (lon + 180.0) / 360.0 * n
        y_frac = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
        px = (x_frac - self.tile_x0) * 256.0
        py = (y_frac - self.tile_y0) * 256.0
        return px, py

    def pixel_to_geo(self, px: float, py: float) -> tuple[float, float]:
        """Maps image pixel coordinate (px, py) to WGS84 (lat, lon)."""
        x_frac = self.tile_x0 + (px / 256.0)
        y_frac = self.tile_y0 + (py / 256.0)
        return num2deg(x_frac, y_frac, self.zoom)


# =============================================================================
# 2. Aerial Imagery Ingestion, Caching & Offline Fallback
# =============================================================================

def find_companion_satellite_image(osm_path: str | Path | None) -> Path | None:
    """Returns a matching local <osm_stem>_satellite.{jpg,png} orthophoto if present."""
    if osm_path is None:
        return None
    osm_p = Path(osm_path)
    candidates = [
        osm_p.with_name(f"{osm_p.stem}_satellite.jpg"),
        osm_p.with_name(f"{osm_p.stem}_satellite.png"),
        _repo_root / "Docs" / "map-maker" / "output" / f"{osm_p.stem}_satellite.jpg",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def fetch_or_load_satellite_imagery(
    min_lat: float,
    min_lon: float,
    max_lat: float,
    max_lon: float,
    zoom: int = 18,
    custom_image_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    osm_path: str | Path | None = None,
) -> tuple[Image.Image, SatelliteMetadata]:
    """
    Loads aerial imagery for the given bounding box.
    Order of preference:
      1. Explicit `custom_image_path` if provided.
      2. Companion satellite image next to OSM file (e.g. `munich_stachus_satellite.jpg`).
      3. Local disk cache file in `cache_dir`.
      4. Online fetch from ESRI World Imagery / OpenAerialMap tiles.
      5. Synthetic fallback aerial image with park vegetation and asphalt lots.
    """
    x0, y1 = deg2num(min_lat, min_lon, zoom)
    x1, y0 = deg2num(max_lat, max_lon, zoom)
    cols = max(1, x1 - x0 + 1)
    rows = max(1, y1 - y0 + 1)

    top_lat, left_lon = num2deg(x0, y0, zoom)
    bot_lat, right_lon = num2deg(x1 + 1, y1 + 1, zoom)
    geo_bounds = (bot_lat, left_lon, top_lat, right_lon)

    # 1. Check custom path
    if custom_image_path is not None:
        p = Path(custom_image_path)
        if p.is_file():
            img = Image.open(p).convert("RGB")
            meta = SatelliteMetadata(
                image_path=p,
                width=img.width,
                height=img.height,
                zoom=zoom,
                tile_x0=x0,
                tile_x1=x1,
                tile_y0=y0,
                tile_y1=y1,
                bounds_geo=geo_bounds,
            )
            return img, meta

    # 2. Check companion satellite image matching this OSM file's stem (never load another city's image)
    companion = find_companion_satellite_image(osm_path)
    if companion is not None:
        img = Image.open(companion).convert("RGB")
        meta = SatelliteMetadata(
            image_path=companion,
            width=img.width,
            height=img.height,
            zoom=zoom,
            tile_x0=x0,
            tile_x1=x1,
            tile_y0=y0,
            tile_y1=y1,
            bounds_geo=geo_bounds,
            is_synthetic=False,
        )
        return img, meta

    # 3. Auto-adjust zoom for large maps before cache/online tile fetch so we stay <= 64 tiles
    eff_zoom = zoom
    while eff_zoom > 14 and (cols * rows) > 64:
        eff_zoom -= 1
        x0, y1 = deg2num(min_lat, min_lon, eff_zoom)
        x1, y0 = deg2num(max_lat, max_lon, eff_zoom)
        cols = max(1, x1 - x0 + 1)
        rows = max(1, y1 - y0 + 1)
        top_lat, left_lon = num2deg(x0, y0, eff_zoom)
        bot_lat, right_lon = num2deg(x1 + 1, y1 + 1, eff_zoom)
        geo_bounds = (bot_lat, left_lon, top_lat, right_lon)

    # Check cache directory
    c_dir = Path(cache_dir or (_local_tmp / "satellite_cache"))
    c_dir.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.md5(f"{min_lat:.5f}_{min_lon:.5f}_{max_lat:.5f}_{max_lon:.5f}_{eff_zoom}".encode()).hexdigest()
    cached_path = c_dir / f"sat_{cache_key}.jpg"
    if cached_path.is_file():
        img = Image.open(cached_path).convert("RGB")
        meta = SatelliteMetadata(
            image_path=cached_path,
            width=img.width,
            height=img.height,
            zoom=eff_zoom,
            tile_x0=x0,
            tile_x1=x1,
            tile_y0=y0,
            tile_y1=y1,
            bounds_geo=geo_bounds,
            is_synthetic=False,
        )
        return img, meta

    # 4. Attempt online download of tiles
    full_w = cols * 256
    full_h = rows * 256
    composite_img = Image.new("RGB", (full_w, full_h), color=(120, 120, 120))
    online_success = False

    try:
        tiles_downloaded = 0
        for tx in range(x0, x1 + 1):
            for ty in range(y0, y1 + 1):
                url = f"https://services.arcgisonline.com/arcgis/rest/services/World_Imagery/MapServer/tile/{eff_zoom}/{ty}/{tx}"
                req = urllib.request.Request(url, headers={"User-Agent": "CARLA-Map-Maker/1.0"})
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    t_img = Image.open(io.BytesIO(resp.read())).convert("RGB")
                    composite_img.paste(t_img, ((tx - x0) * 256, (ty - y0) * 256))
                    tiles_downloaded += 1
        if tiles_downloaded > 0:
            online_success = True
            composite_img.save(cached_path)
    except Exception:
        online_success = False

    if online_success:
        meta = SatelliteMetadata(
            image_path=cached_path,
            width=composite_img.width,
            height=composite_img.height,
            zoom=eff_zoom,
            tile_x0=x0,
            tile_x1=x1,
            tile_y0=y0,
            tile_y1=y1,
            bounds_geo=geo_bounds,
            is_synthetic=False,
        )
        return composite_img, meta

    # 5. Synthetic Offline Fallback (Deterministic pattern for unit tests only; not cached as real imagery)
    draw = ImageDraw.Draw(composite_img)
    # Background neutral asphalt
    draw.rectangle([0, 0, full_w, full_h], fill=(95, 95, 100))
    # Green park area on north-west quadrant
    draw.rectangle([int(full_w * 0.1), int(full_h * 0.1), int(full_w * 0.45), int(full_h * 0.55)], fill=(34, 139, 34))
    # Open surface parking lot on south-east quadrant
    draw.rectangle([int(full_w * 0.6), int(full_h * 0.6), int(full_w * 0.85), int(full_h * 0.85)], fill=(75, 75, 80))

    meta = SatelliteMetadata(
        image_path=cached_path,
        width=composite_img.width,
        height=composite_img.height,
        zoom=eff_zoom,
        tile_x0=x0,
        tile_x1=x1,
        tile_y0=y0,
        tile_y1=y1,
        bounds_geo=geo_bounds,
        is_synthetic=True,
    )
    return composite_img, meta


# =============================================================================
# 3. Spectral Index Calculation & Classification
# =============================================================================

@dataclass
class SpectralClassification:
    """Binary masks and indices extracted from aerial orthophoto."""
    vegetation_mask: np.ndarray  # boolean 2D array
    asphalt_mask: np.ndarray     # boolean 2D array
    nexg: np.ndarray             # float32 2D array: Normalized Excess Green
    luminance: np.ndarray        # float32 2D array: (R+G+B)/3
    veg_percentage: float
    asphalt_percentage: float


def compute_spectral_classification(
    image: Image.Image,
    nexg_threshold: float = 0.08,
    min_green_channel: float = 40.0,
    min_green_dominance: float = 10.0,
    max_color_delta: float = 18.0,
    min_asphalt_lum: float = 45.0,
    max_asphalt_lum: float = 165.0,
) -> SpectralClassification:
    """
    Computes vegetation (ExG/NExG with strict green-channel dominance so warm beige/tan
    stone, concrete, and roofs are never misclassified as grass) and asphalt masks from an
    RGB orthophoto.
    """
    arr = np.asarray(image, dtype=np.float32)
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    # Normalized Excess Green Index: (2G - R - B) / (R + G + B + eps)
    denom = r + g + b + 1e-5
    nexg = (2.0 * g - r - b) / denom

    # Require true green dominance (G strictly exceeds both R and B by at least min_green_dominance)
    # so warm sandstone/concrete/beige roofs (low B, R >= G) never trigger false vegetation parcels.
    veg_mask = (
        (nexg > nexg_threshold)
        & (g > min_green_channel)
        & (g > r)
        & (g > b)
        & ((g - np.maximum(r, b)) >= min_green_dominance)
    )

    # Asphalt / Bitumen: Neutral color reflectance with medium luminance
    color_diff = np.maximum(np.maximum(np.abs(r - g), np.abs(g - b)), np.abs(r - b))
    lum = (r + g + b) / 3.0
    asphalt_mask = (
        (color_diff <= max_color_delta)
        & (lum >= min_asphalt_lum)
        & (lum <= max_asphalt_lum)
        & (~veg_mask)
    )

    veg_pct = float(np.sum(veg_mask) / veg_mask.size) * 100.0
    asphalt_pct = float(np.sum(asphalt_mask) / asphalt_mask.size) * 100.0

    return SpectralClassification(
        vegetation_mask=veg_mask,
        asphalt_mask=asphalt_mask,
        nexg=nexg,
        luminance=lum,
        veg_percentage=veg_pct,
        asphalt_percentage=asphalt_pct,
    )


# =============================================================================
# 4. Coordinate Alignment & Unprojector Engine
# =============================================================================

class SatelliteProjector:
    """
    Bidirectional projector between CARLA coordinates (x, y) and Aerial Pixel coordinates (px, py).
    Uses a least-squares affine transformation fitted over geographic anchor points.
    """
    def __init__(
        self,
        meta: SatelliteMetadata,
        project_coord_fn: Callable[[float, float], tuple[float, float, float]],
    ):
        self.meta = meta
        self.project_coord_fn = project_coord_fn

        # Fit affine matrix from a 5x5 grid across bounding box
        min_lat, min_lon, max_lat, max_lon = meta.bounds_geo
        pts_carla = []
        pts_pixels = []

        for lat in np.linspace(min_lat, max_lat, 5):
            for lon in np.linspace(min_lon, max_lon, 5):
                xc, yc, _ = project_coord_fn(lat, lon)
                px, py = meta.geo_to_pixel(lat, lon)
                pts_carla.append([xc, yc, 1.0])
                pts_pixels.append([px, py])

        # A_carla_to_px: [3 x 2] matrix such that [x, y, 1] @ A = [px, py]
        self.A_carla_to_px, _, _, _ = np.linalg.lstsq(np.array(pts_carla), np.array(pts_pixels), rcond=None)

        # Invert affine matrix for pixel -> carla mapping
        m2x2 = self.A_carla_to_px[:2, :].T  # shape (2, 2)
        trans = self.A_carla_to_px[2, :]     # shape (2,)
        m2x2_inv = np.linalg.inv(m2x2)
        self.A_px_to_carla = np.zeros((3, 2), dtype=np.float64)
        self.A_px_to_carla[:2, :] = m2x2_inv.T
        self.A_px_to_carla[2, :] = -trans @ m2x2_inv.T

    def carla_to_pixel(self, x: float, y: float) -> tuple[float, float]:
        """Converts CARLA (x, y) coordinate to aerial pixel (px, py)."""
        vec = np.array([x, y, 1.0]) @ self.A_carla_to_px
        return float(vec[0]), float(vec[1])

    def pixel_to_carla(self, px: float, py: float) -> tuple[float, float]:
        """Converts aerial pixel (px, py) to CARLA (x, y) coordinate."""
        vec = np.array([px, py, 1.0]) @ self.A_px_to_carla
        return float(vec[0]), float(vec[1])


# =============================================================================
# 5. Unbuilt Parcel Spatial Analysis & Classification
# =============================================================================

@dataclass
class SatelliteGreenParcel:
    """Satellite-verified green vegetation park / lawn parcel."""
    parcel_id: str
    polygon_carla: list[tuple[float, float]]
    area_m2: float
    vegetation_fraction: float
    center_carla: tuple[float, float]
    inner_holes: list[list[tuple[float, float]]] = field(default_factory=list)


@dataclass
class SatelliteParkingLot:
    """Satellite-detected open surface parking lot."""
    lot_id: str
    polygon_carla: list[tuple[float, float]]
    area_m2: float
    asphalt_fraction: float
    center_carla: tuple[float, float]
    heading_deg: float
    num_stalls: int
    stall_centers: list[tuple[float, float]]
    inner_holes: list[list[tuple[float, float]]] = field(default_factory=list)


def _extract_cluster_polygon_and_holes(
    cluster_cells: Sequence[tuple[int, int]],
    min_x: float,
    min_y: float,
    cell_size: float,
) -> tuple[list[tuple[float, float]], list[list[tuple[float, float]]], float, float]:
    """
    Computes the exact non-convex outer boundary polygon and any interior holes of a
    grid-cell cluster (instead of an axis-aligned bounding box that would swallow roads).
    """
    gxs = [c[0] for c in cluster_cells]
    gys = [c[1] for c in cluster_cells]
    gx0, gx1 = min(gxs), max(gxs)
    gy0, gy1 = min(gys), max(gys)
    center_x = min_x + (sum(gxs) / len(gxs) + 0.5) * cell_size
    center_y = min_y + (sum(gys) / len(gys) + 0.5) * cell_size

    fallback_poly = [
        (min_x + gx0 * cell_size, min_y + gy0 * cell_size),
        (min_x + (gx1 + 1) * cell_size, min_y + gy0 * cell_size),
        (min_x + (gx1 + 1) * cell_size, min_y + (gy1 + 1) * cell_size),
        (min_x + gx0 * cell_size, min_y + (gy1 + 1) * cell_size),
    ]
    if len(cluster_cells) <= 2:
        return fallback_poly, [], center_x, center_y

    try:
        import cv2  # type: ignore
    except ImportError:
        return fallback_poly, [], center_x, center_y

    scale = 4
    pad = 1
    w_cells = (gx1 - gx0 + 1) + 2 * pad
    h_cells = (gy1 - gy0 + 1) + 2 * pad
    mask = np.zeros((h_cells * scale, w_cells * scale), dtype=np.uint8)
    for gx, gy in cluster_cells:
        rx0 = (gx - gx0 + pad) * scale
        ry0 = (gy - gy0 + pad) * scale
        mask[ry0 : ry0 + scale, rx0 : rx0 + scale] = 1

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return fallback_poly, [], center_x, center_y

    px_m = cell_size / float(scale)
    ox = min_x + (gx0 - pad) * cell_size
    oy = min_y + (gy0 - pad) * cell_size

    outer_idx = -1
    outer_area = -1.0
    for idx_c, cnt in enumerate(contours):
        if hierarchy[0][idx_c][3] == -1:
            a = float(cv2.contourArea(cnt))
            if a > outer_area and len(cnt) >= 3:
                outer_area = a
                outer_idx = idx_c

    if outer_idx < 0:
        return fallback_poly, [], center_x, center_y

    def _cnt_to_world(cnt: np.ndarray) -> list[tuple[float, float]]:
        approx = cv2.approxPolyDP(cnt, 0.5, True)
        pts = approx if len(approx) >= 3 else cnt
        return [(ox + (float(pt[0][0]) + 0.5) * px_m, oy + (float(pt[0][1]) + 0.5) * px_m) for pt in pts]

    outer_poly = _cnt_to_world(contours[outer_idx])
    holes: list[list[tuple[float, float]]] = []
    for idx_c, cnt in enumerate(contours):
        if hierarchy[0][idx_c][3] == outer_idx and len(cnt) >= 3:
            h_pts = _cnt_to_world(cnt)
            if len(h_pts) >= 3:
                holes.append(h_pts)

    return outer_poly, holes, center_x, center_y


def analyze_satellite_parcels(
    meta: SatelliteMetadata,
    classification: SpectralClassification,
    projector: SatelliteProjector,
    building_polygons: Sequence[Sequence[tuple[float, float]]],
    carla_map: Any,
    map_bounds: tuple[float, float, float, float],
    cell_size: float = 12.0,
    min_park_area: float = 80.0,
    min_parking_area: float = 90.0,
    max_parking_area: float = 4000.0,
    water_polys: Sequence[Sequence[tuple[float, float]]] = (),
    bridge_lines: Sequence[Sequence[tuple[float, float]]] = (),
    elevation_fn: Callable[[float, float], float] | None = None,
) -> tuple[list[SatelliteGreenParcel], list[SatelliteParkingLot]]:
    """
    Scans unbuilt grid regions across the map, samples spectral masks,
    and clusters candidate parcels into Green Parks or Open Surface Parking Lots.
    """
    min_x, max_x, min_y, max_y = map_bounds
    nx = int(math.ceil((max_x - min_x) / cell_size))
    ny = int(math.ceil((max_y - min_y) / cell_size))

    # Grid cell status: 0 = excluded (road/sidewalk/building/water/bridge), 1 = green, 2 = asphalt
    grid = np.zeros((ny, nx), dtype=np.int32)
    img_h, img_w = classification.vegetation_mask.shape

    for iy in range(ny):
        for ix in range(nx):
            cx = min_x + (ix + 0.5) * cell_size
            cy = min_y + (iy + 0.5) * cell_size
            cz = float(elevation_fn(cx, cy)) if elevation_fn is not None else 0.0

            # Check road collision (fine sidewalk carving is handled at 0.25 m resolution during mesh synthesis)
            if is_location_on_road(cx, cy, cz, carla_map, buffer_m=1.5, include_sidewalk=False):
                continue

            # Check water / bridge exclusion
            if water_polys and any(point_in_polygon_2d((cx, cy), wpoly) for wpoly in water_polys):
                continue
            if bridge_lines and any(_dist_point_to_polyline_2d(cx, cy, bl) < 14.0 for bl in bridge_lines):
                continue

            # Check building containment
            if any(point_in_polygon_2d((cx, cy), bpoly) for bpoly in building_polygons):
                continue

            # Map cell to aerial pixel coordinates
            px, py = projector.carla_to_pixel(cx, cy)
            half_p = int(cell_size * 0.5 * (meta.width / (max_x - min_x)))
            half_p = max(2, min(20, half_p))

            r0 = max(0, int(py - half_p))
            r1 = min(img_h, int(py + half_p))
            c0 = max(0, int(px - half_p))
            c1 = min(img_w, int(px + half_p))

            if r1 <= r0 or c1 <= c0:
                continue

            sub_veg = classification.vegetation_mask[r0:r1, c0:c1]
            sub_asph = classification.asphalt_mask[r0:r1, c0:c1]
            total_sub = sub_veg.size

            veg_frac = float(np.sum(sub_veg)) / total_sub
            asph_frac = float(np.sum(sub_asph)) / total_sub

            if veg_frac >= 0.38:
                grid[iy, ix] = 1  # Green vegetation candidate
            elif asph_frac >= 0.45:
                grid[iy, ix] = 2  # Asphalt parking candidate

    # Cluster contiguous grid cells using 4-way flood-fill
    visited = np.zeros((ny, nx), dtype=bool)
    green_parcels: list[SatelliteGreenParcel] = []
    parking_lots: list[SatelliteParkingLot] = []

    for iy in range(ny):
        for ix in range(nx):
            val = grid[iy, ix]
            if val == 0 or visited[iy, ix]:
                continue

            # Flood-fill cluster
            cluster_cells: list[tuple[int, int]] = []
            queue = [(ix, iy)]
            visited[iy, ix] = True

            while queue:
                qx, qy = queue.pop(0)
                cluster_cells.append((qx, qy))
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nx_pos, ny_pos = qx + dx, qy + dy
                    if 0 <= nx_pos < nx and 0 <= ny_pos < ny:
                        if not visited[ny_pos, nx_pos] and grid[ny_pos, nx_pos] == val:
                            visited[ny_pos, nx_pos] = True
                            queue.append((nx_pos, ny_pos))

            cluster_area = len(cluster_cells) * (cell_size ** 2)

            # Extract exact non-convex cluster contour + holes (never a giant bbox over roads)
            poly_pts, inner_holes, center_x, center_y = _extract_cluster_polygon_and_holes(
                cluster_cells, min_x, min_y, cell_size
            )

            if val == 1 and cluster_area >= min_park_area:
                parcel_id = f"sat_green_{len(green_parcels) + 1:03d}"
                green_parcels.append(
                    SatelliteGreenParcel(
                        parcel_id=parcel_id,
                        polygon_carla=poly_pts,
                        area_m2=cluster_area,
                        vegetation_fraction=0.65,
                        center_carla=(center_x, center_y),
                        inner_holes=inner_holes,
                    )
                )

            elif val == 2 and min_parking_area <= cluster_area <= max_parking_area:
                # Find orientation towards nearest road
                heading_deg = 0.0
                if carla_map is not None and carla is not None:
                    try:
                        cz_lot = float(elevation_fn(center_x, center_y)) if elevation_fn is not None else 0.0
                        wp = carla_map.get_waypoint(
                            carla.Location(center_x, center_y, cz_lot),
                            project_to_road=True,
                            lane_type=carla.LaneType.Driving,
                        )
                        if wp is not None:
                            heading_deg = wp.transform.rotation.yaw
                    except Exception:
                        pass

                # Calculate stall centers inside lot
                stall_w = 2.5
                stall_l = 5.0
                stalls: list[tuple[float, float]] = []

                rad = math.radians(heading_deg)
                ux, uy = math.cos(rad), math.sin(rad)
                vx, vy = -uy, ux

                num_stalls_raw = int(min(25, max(4, cluster_area / (stall_w * stall_l * 1.5))))

                start_x = center_x - vx * ((num_stalls_raw - 1) * stall_w * 0.5)
                start_y = center_y - vy * ((num_stalls_raw - 1) * stall_w * 0.5)

                for si in range(num_stalls_raw):
                    sx = start_x + vx * (si * stall_w)
                    sy = start_y + vy * (si * stall_w)
                    sz = float(elevation_fn(sx, sy)) if elevation_fn is not None else 0.0
                    if (
                        not is_location_on_road(sx, sy, sz, carla_map, buffer_m=1.0, include_sidewalk=False)
                        and not any(point_in_polygon_2d((sx, sy), bpoly) for bpoly in building_polygons)
                        and not any(point_in_polygon_2d((sx, sy), wpoly) for wpoly in water_polys)
                    ):
                        stalls.append((sx, sy))

                if len(stalls) >= 3:
                    lot_id = f"sat_lot_{len(parking_lots) + 1:03d}"
                    parking_lots.append(
                        SatelliteParkingLot(
                            lot_id=lot_id,
                            polygon_carla=poly_pts,
                            area_m2=cluster_area,
                            asphalt_fraction=0.72,
                            center_carla=(center_x, center_y),
                            heading_deg=heading_deg,
                            num_stalls=len(stalls),
                            stall_centers=stalls,
                            inner_holes=inner_holes,
                        )
                    )

    return green_parcels, parking_lots


# =============================================================================
# 6. 3D Geometry Synthesis: Satellite Parks & Vegetation
# =============================================================================

def generate_satellite_green_mesh_and_foliage(
    green_parcels: Sequence[SatelliteGreenParcel],
    carla_map: Any,
    building_polygons: Sequence[Sequence[tuple[float, float]]] = (),
    base_z: float = -0.025,
    road_grid: dict[tuple[int, int], list[Any]] | None = None,
    water_polys: Sequence[Sequence[tuple[float, float]]] = (),
    bridge_lines: Sequence[Sequence[tuple[float, float]]] = (),
    elev_rail_corridors: Sequence[Sequence[tuple[float, float]]] = (),
    existing_terrain_polys: Sequence[Sequence[tuple[float, float]]] = (),
    occupied_coords: Sequence[tuple[float, float]] | None = None,
    elevation_fn: Callable[[float, float], float] | None = None,
) -> tuple[
    dict[str, Any],                      # Mesh dictionary for OSM_Terrain_Satellite_Grass
    list[dict[str, Any]],               # HISM Placements
    list[tuple[list[Any], list[Any]]],  # NavMesh trunk obstacles
    list[FoliageItem],                  # Foliage inventory
]:
    """
    Generates road-carved, 3D-elevation-draped grass terrain geometry and native CARLA 3D
    tree/bush placements strictly outside roads, sidewalks, buildings, water, bridges,
    elevated railways, and existing OSM parks/plazas.
    """
    vertices: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []

    hism_placements: list[dict[str, Any]] = []
    obstacles: list[tuple[list[Any], list[Any]]] = []
    foliage_items: list[FoliageItem] = []

    if road_grid is None and carla_map is not None:
        road_grid = build_road_corridor_grid_for_terrain(carla_map)

    exclude_polys: list[Sequence[tuple[float, float]]] = [
        poly for poly in building_polygons if len(poly) >= 3
    ] + [
        poly for poly in existing_terrain_polys if len(poly) >= 3
    ]

    # Spatial occupancy hash (4 m cells) to prevent stacking trees on existing OSM clutter/trees
    occ_grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    if occupied_coords:
        for ox, oy in occupied_coords:
            occ_grid.setdefault((int(math.floor(ox / 4.0)), int(math.floor(oy / 4.0))), []).append((ox, oy))

    def _is_too_close(px: float, py: float, min_dist: float) -> bool:
        r2 = min_dist * min_dist
        r_cells = int(math.ceil(min_dist / 4.0))
        gx, gy = int(math.floor(px / 4.0)), int(math.floor(py / 4.0))
        for dx in range(-r_cells, r_cells + 1):
            for dy in range(-r_cells, r_cells + 1):
                for ox, oy in occ_grid.get((gx + dx, gy + dy), ()):
                    if (px - ox) * (px - ox) + (py - oy) * (py - oy) < r2:
                        return True
        return False

    def _mark_occ(px: float, py: float) -> None:
        occ_grid.setdefault((int(math.floor(px / 4.0)), int(math.floor(py / 4.0))), []).append((px, py))

    def _in_excluded_zone(px: float, py: float, is_bush: bool = False) -> bool:
        if building_polygons and any(point_in_polygon_2d((px, py), bpoly) for bpoly in building_polygons):
            return True
        if water_polys and any(point_in_polygon_2d((px, py), wpoly) for wpoly in water_polys):
            return True
        if existing_terrain_polys and any(point_in_polygon_2d((px, py), tpoly) for tpoly in existing_terrain_polys):
            return True
        if bridge_lines and any(_dist_point_to_polyline_2d(px, py, bl) < 15.0 for bl in bridge_lines):
            return True
        if not is_bush and elev_rail_corridors and any(_dist_point_to_polyline_2d(px, py, rl) < 3.8 for rl in elev_rail_corridors):
            return True
        return False

    tree_models = CARLA_DECIDUOUS_TREES + CARLA_CONIFER_TREES
    model_transforms: dict[str, list[dict[str, Any]]] = {m: [] for m in tree_models}

    # Group bushes (use only natural ground foliage and shrubs, not street planters)
    bush_models = CARLA_BUSH_ASSETS
    bush_transforms: dict[str, list[dict[str, Any]]] = {b: [] for b in bush_models}

    rng = random.Random(42)

    for p in green_parcels:
        poly = p.polygon_carla
        holes = getattr(p, "inner_holes", ()) or ()
        if road_grid is not None:
            v_p, t_p, n_p, uv_p = carve_and_triangulate_landuse_polygon(
                poly,
                inner_holes=holes,
                road_grid=road_grid,
                water_polys=water_polys,
                exclude_polys=exclude_polys,
                base_z=base_z,
                skirt_depth=0.45,
                uv_scale=8.0,
                elevation_fn=elevation_fn,
                road_margin_m=1.0,
                sidewalk_margin_m=0.5,
            )
        else:
            v_p, t_p, n_p, uv_p = triangulate_terrain_polygon(
                poly,
                inner_holes=holes,
                base_z=base_z,
                skirt_depth=0.45,
                uv_scale=8.0,
                elevation_fn=elevation_fn,
            )

        if not v_p or not t_p:
            # Entire parcel was carved away by roads, sidewalks, buildings, water, or existing OSM terrain
            continue

        base_idx = len(vertices)
        vertices.extend(v_p)
        normals.extend(n_p)
        uvs.extend(uv_p)
        for t in t_p:
            triangles.append((base_idx + t[0], base_idx + t[1], base_idx + t[2]))

        # Compute surviving carved surface area to scale tree/bush count realistically
        surv_xs = [v[0] for v in v_p]
        surv_ys = [v[1] for v in v_p]
        min_x, max_x = min(surv_xs), max(surv_xs)
        min_y, max_y = min(surv_ys), max(surv_ys)
        if (max_x - min_x) < 2.0 or (max_y - min_y) < 2.0:
            continue

        # Infill native CARLA trees (moderate density: ~1 tree per 120 m^2)
        num_trees = max(1, int(p.area_m2 / 120.0))

        placed_in_parcel = 0
        attempts = 0
        while placed_in_parcel < num_trees and attempts < num_trees * 25:
            attempts += 1
            tx = rng.uniform(min_x + 1.0, max_x - 1.0)
            ty = rng.uniform(min_y + 1.0, max_y - 1.0)

            # Strictly require point to lie inside the green parcel polygon (and outside holes)
            if not point_in_polygon_2d((tx, ty), poly):
                continue
            if holes and any(point_in_polygon_2d((tx, ty), h) for h in holes):
                continue
            tz = float(elevation_fn(tx, ty)) if elevation_fn is not None else 0.0
            # Check road & sidewalk clearance
            if is_location_on_road(tx, ty, tz, carla_map, buffer_m=2.5, include_sidewalk=True):
                continue
            # Check buildings, water, bridges, elevated railways, existing OSM parks
            if _in_excluded_zone(tx, ty, is_bush=False):
                continue
            # Avoid stacking trees on existing vegetation/clutter
            if _is_too_close(tx, ty, 5.5):
                continue

            model = rng.choice(tree_models)
            yaw = rng.uniform(0.0, 360.0)
            scale = rng.uniform(0.9, 1.25)
            tree_z = tz + base_z + 0.05

            # Pitch = 0, Yaw = yaw, Roll = 0 (Unreal FRotator is [Pitch, Yaw, Roll])
            model_transforms[model].append({
                "location": [round(tx, 3), round(ty, 3), round(tree_z, 3)],
                "rotation": [0.0, round(yaw, 1), 0.0],
                "scale": [round(scale, 2), round(scale, 2), round(scale, 2)],
            })
            _mark_occ(tx, ty)

            foliage_items.append(
                FoliageItem(
                    item_id=f"sat_tree_{len(foliage_items) + 1:04d}",
                    category="tree",
                    asset_path=model,
                    location=(tx, ty, tree_z),
                    rotation=(0.0, yaw, 0.0),
                    scale=scale,
                    source="satellite_canopy",
                )
            )

            # NavMesh collision obstacle
            obs_v, obs_t = generate_trunk_obstacle_proxy(tx, ty, tree_z, radius=0.45 * scale, height=7.0 * scale)
            obstacles.append((obs_v, obs_t))
            placed_in_parcel += 1

        # Infill flowering bushes
        num_bushes = max(1, int(p.area_m2 / 140.0))
        b_placed = 0
        b_attempts = 0
        while b_placed < num_bushes and b_attempts < num_bushes * 25:
            b_attempts += 1
            bx = rng.uniform(min_x + 0.5, max_x - 0.5)
            by = rng.uniform(min_y + 0.5, max_y - 0.5)

            if not point_in_polygon_2d((bx, by), poly):
                continue
            if holes and any(point_in_polygon_2d((bx, by), h) for h in holes):
                continue
            bz = float(elevation_fn(bx, by)) if elevation_fn is not None else 0.0
            if is_location_on_road(bx, by, bz, carla_map, buffer_m=1.5, include_sidewalk=True):
                continue
            if _in_excluded_zone(bx, by, is_bush=True):
                continue
            if _is_too_close(bx, by, 2.5):
                continue

            bmodel = rng.choice(bush_models)
            byaw = rng.uniform(0.0, 360.0)
            bscale = rng.uniform(0.9, 1.3)
            bush_z = bz + base_z + 0.02

            # Pitch = 0, Yaw = byaw, Roll = 0
            bush_transforms[bmodel].append({
                "location": [round(bx, 3), round(by, 3), round(bush_z, 3)],
                "rotation": [0.0, round(byaw, 1), 0.0],
                "scale": [round(bscale, 2), round(bscale, 2), round(bscale, 2)],
            })
            _mark_occ(bx, by)
            b_placed += 1

    # Assemble HISM placements for trees
    for model, t_list in model_transforms.items():
        if t_list:
            hism_placements.append({
                "asset_path": model,
                "semantic_label": "Vegetation",
                "mobility": "Static",
                "transforms": t_list,
            })

    # Assemble HISM placements for bushes
    for model, t_list in bush_transforms.items():
        if t_list:
            hism_placements.append({
                "asset_path": model,
                "semantic_label": "Vegetation",
                "mobility": "Static",
                "transforms": t_list,
            })

    mesh_data = {
        "vertices": vertices,
        "triangles": triangles,
        "normals": normals,
        "uvs": uvs,
    }

    return mesh_data, hism_placements, obstacles, foliage_items


# =============================================================================
# 7. 3D Geometry Synthesis: Open Surface Parking Lots & Parked Vehicles
# =============================================================================

def generate_satellite_parking_layers(
    parking_lots: Sequence[SatelliteParkingLot],
    carla_map: Any,
    base_z: float = 0.008,
    road_grid: dict[tuple[int, int], list[Any]] | None = None,
    water_polys: Sequence[Sequence[tuple[float, float]]] = (),
    building_polygons: Sequence[Sequence[tuple[float, float]]] = (),
    elevation_fn: Callable[[float, float], float] | None = None,
    max_parked_cars: int = 80,
) -> tuple[
    dict[str, Any],     # Lot asphalt mesh: OSM_Parking_Lots
    dict[str, Any],     # Stall marking mesh: OSM_Parking_Stalls
    list[ClutterItem],  # Parked vehicle clutter items
]:
    """
    Generates road-carved, 3D-draped asphalt lot pavement geometry, white parking stall
    line ribbons, and places static parked vehicles from CARLA's vehicle catalog.
    """
    # 1. Asphalt lot pavement
    lot_verts: list[tuple[float, float, float]] = []
    lot_tris: list[tuple[int, int, int]] = []
    lot_norms: list[tuple[float, float, float]] = []
    lot_uvs: list[tuple[float, float]] = []

    # 2. Stall white line ribbons (crosswalk retroreflective material)
    stall_verts: list[tuple[float, float, float]] = []
    stall_tris: list[tuple[int, int, int]] = []
    stall_norms: list[tuple[float, float, float]] = []
    stall_uvs: list[tuple[float, float]] = []

    parked_cars: list[ClutterItem] = []
    rng = random.Random(101)

    if road_grid is None and carla_map is not None:
        road_grid = build_road_corridor_grid_for_terrain(carla_map)

    stall_w = 2.5
    stall_l = 5.0
    line_w = 0.12
    hw = stall_w * 0.5
    hl = line_w * 0.5

    for lot in parking_lots:
        holes = getattr(lot, "inner_holes", ()) or ()
        if road_grid is not None:
            v_l, t_l, n_l, uv_l = carve_and_triangulate_landuse_polygon(
                lot.polygon_carla,
                inner_holes=holes,
                road_grid=road_grid,
                water_polys=water_polys,
                exclude_polys=building_polygons,
                base_z=base_z,
                skirt_depth=0.3,
                uv_scale=6.0,
                elevation_fn=elevation_fn,
                road_margin_m=0.8,
                sidewalk_margin_m=0.4,
            )
        else:
            v_l, t_l, n_l, uv_l = triangulate_terrain_polygon(
                lot.polygon_carla,
                inner_holes=holes,
                base_z=base_z,
                skirt_depth=0.3,
                uv_scale=6.0,
                elevation_fn=elevation_fn,
            )
        if not v_l or not t_l:
            continue

        base_idx = len(lot_verts)
        lot_verts.extend(v_l)
        lot_norms.extend(n_l)
        lot_uvs.extend(uv_l)
        for t in t_l:
            lot_tris.append((base_idx + t[0], base_idx + t[1], base_idx + t[2]))

        # Synthesize stall marking stripes
        rad = math.radians(lot.heading_deg)
        ux, uy = math.cos(rad), math.sin(rad)
        vx, vy = -uy, ux

        for sx, sy in lot.stall_centers:
            sz = float(elevation_fn(sx, sy)) if elevation_fn is not None else 0.0
            if is_location_on_road(sx, sy, sz, carla_map, buffer_m=1.0, include_sidewalk=False):
                continue
            if building_polygons and any(point_in_polygon_2d((sx, sy), bp) for bp in building_polygons):
                continue
            if water_polys and any(point_in_polygon_2d((sx, sy), wp) for wp in water_polys):
                continue

            # Back center of stall
            bc_x = sx - ux * (stall_l * 0.5)
            bc_y = sy - uy * (stall_l * 0.5)

            # 3 boundary lines of a parking bay: Left, Back, Right
            lines = [
                # Left line
                ((bc_x - vx * hw, bc_y - vy * hw), (bc_x - vx * hw + ux * stall_l, bc_y - vy * hw + uy * stall_l)),
                # Back line
                ((bc_x - vx * hw, bc_y - vy * hw), (bc_x + vx * hw, bc_y + vy * hw)),
                # Right line
                ((bc_x + vx * hw, bc_y + vy * hw), (bc_x + vx * hw + ux * stall_l, bc_y + vy * hw + uy * stall_l)),
            ]

            z_mark = sz + base_z + 0.02
            for p0, p1 in lines:
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                dist = math.hypot(dx, dy)
                if dist < 1e-4:
                    continue
                nx, ny = -dy / dist * hl, dx / dist * hl
                idx = len(stall_verts)
                v0 = (p0[0] - nx, p0[1] - ny, z_mark)
                v1 = (p0[0] + nx, p0[1] + ny, z_mark)
                v2 = (p1[0] + nx, p1[1] + ny, z_mark)
                v3 = (p1[0] - nx, p1[1] - ny, z_mark)

                stall_verts.extend([v0, v1, v2, v3])
                stall_norms.extend([(0.0, 0.0, 1.0)] * 4)
                stall_uvs.extend([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
                stall_tris.append((idx, idx + 1, idx + 2))
                stall_tris.append((idx, idx + 2, idx + 3))

            # Populate parked car with 70% probability (bounded by max_parked_cars to protect runtime FPS)
            if len(parked_cars) < max_parked_cars and rng.random() < 0.70:
                bp = rng.choice(PARKED_CAR_BLUEPRINTS)
                color = rng.choice(FACTORY_PAINT_COLORS)
                # Rotate car facing the stall heading
                car_yaw = lot.heading_deg
                parked_cars.append(
                    ClutterItem(
                        category="parked_car",
                        blueprint_id=bp,
                        location=(sx, sy, sz + base_z + 0.40),
                        rotation=(0.0, car_yaw, 0.0),
                        color=color,
                        source="satellite_parking_lot",
                    )
                )

    lot_mesh = {
        "vertices": lot_verts,
        "triangles": lot_tris,
        "normals": lot_norms,
        "uvs": lot_uvs,
    }
    stall_mesh = {
        "vertices": stall_verts,
        "triangles": stall_tris,
        "normals": stall_norms,
        "uvs": stall_uvs,
    }

    return lot_mesh, stall_mesh, parked_cars


# =============================================================================
# 8. Manifest Serialization & Diagnostic Image Renderer
# =============================================================================

def save_satellite_manifest(
    green_parcels: Sequence[SatelliteGreenParcel],
    parking_lots: Sequence[SatelliteParkingLot],
    parked_cars: Sequence[ClutterItem],
    output_path: str | Path,
) -> None:
    """Saves the satellite analysis metadata to Placements/satellite_analysis.json."""
    data = {
        "version": "1.0",
        "total_green_parcels": len(green_parcels),
        "total_parking_lots": len(parking_lots),
        "total_stalls": sum(p.num_stalls for p in parking_lots),
        "total_parked_cars": len(parked_cars),
        "green_parcels": [asdict(p) for p in green_parcels],
        "parking_lots": [asdict(lot) for lot in parking_lots],
        "parked_cars": [c.to_dict() for c in parked_cars],
    }
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def render_satellite_diagnostic_overlay(
    orthophoto: Image.Image,
    meta: SatelliteMetadata,
    classification: SpectralClassification,
    projector: SatelliteProjector,
    green_parcels: Sequence[SatelliteGreenParcel],
    parking_lots: Sequence[SatelliteParkingLot],
    output_path: str | Path,
) -> Path:
    """
    Renders a 4-panel visual verification suite comparing:
      1. Raw High-Resolution Aerial Orthophoto
      2. Spectral Classification Mask (Vegetation & Asphalt)
      3. Satellite Green Parcels Overlay
      4. Open Surface Parking Lots & Stalls Overlay
    """
    w, h = orthophoto.size
    panel_w = min(800, w)
    panel_h = int(h * (panel_w / w))

    # Base resized image
    base_ortho = orthophoto.resize((panel_w, panel_h), Image.Resampling.BILINEAR)

    # 1. Raw Orthophoto
    panel_1 = base_ortho.copy()
    d1 = ImageDraw.Draw(panel_1)
    d1.rectangle([10, 10, 360, 42], fill=(0, 0, 0, 180))
    d1.text((16, 16), "1. Raw Aerial Orthophoto (ESRI 0.6m/px)", fill=(255, 255, 255))

    # 2. Spectral Mask
    mask_rgb = np.zeros((classification.vegetation_mask.shape[0], classification.vegetation_mask.shape[1], 3), dtype=np.uint8)
    # Background dark blue-grey
    mask_rgb[:, :] = [30, 35, 45]
    # Asphalt: light grey
    mask_rgb[classification.asphalt_mask] = [160, 165, 175]
    # Vegetation: bright green
    mask_rgb[classification.vegetation_mask] = [40, 200, 60]
    panel_2 = Image.fromarray(mask_rgb).resize((panel_w, panel_h), Image.Resampling.NEAREST)
    d2 = ImageDraw.Draw(panel_2)
    d2.rectangle([10, 10, 430, 42], fill=(0, 0, 0, 180))
    d2.text(
        (16, 16),
        f"2. Spectral Mask (Veg: {classification.veg_percentage:.1f}%, Asph: {classification.asphalt_percentage:.1f}%)",
        fill=(255, 255, 255),
    )

    # 3. Green Parcels Overlay
    panel_3 = base_ortho.copy()
    overlay_3 = Image.new("RGBA", (panel_w, panel_h), (0, 0, 0, 0))
    d3 = ImageDraw.Draw(overlay_3)
    scale_x = panel_w / w
    scale_y = panel_h / h

    for gp in green_parcels:
        px_pts = []
        for cx, cy in gp.polygon_carla:
            px, py = projector.carla_to_pixel(cx, cy)
            px_pts.append((px * scale_x, py * scale_y))
        if len(px_pts) >= 3:
            d3.polygon(px_pts, fill=(34, 180, 50, 110), outline=(20, 255, 60, 240))

    panel_3 = Image.alpha_composite(panel_3.convert("RGBA"), overlay_3).convert("RGB")
    d3_draw = ImageDraw.Draw(panel_3)
    d3_draw.rectangle([10, 10, 380, 42], fill=(0, 0, 0, 180))
    d3_draw.text((16, 16), f"3. Detected Green Parks ({len(green_parcels)} parcels)", fill=(255, 255, 255))

    # 4. Surface Parking Lots & Stalls Overlay
    panel_4 = base_ortho.copy()
    overlay_4 = Image.new("RGBA", (panel_w, panel_h), (0, 0, 0, 0))
    d4 = ImageDraw.Draw(overlay_4)

    total_stalls = sum(lot.num_stalls for lot in parking_lots)
    for lot in parking_lots:
        px_pts = []
        for cx, cy in lot.polygon_carla:
            px, py = projector.carla_to_pixel(cx, cy)
            px_pts.append((px * scale_x, py * scale_y))
        if len(px_pts) >= 3:
            d4.polygon(px_pts, fill=(50, 80, 220, 110), outline=(80, 140, 255, 255))

        # Stalls
        for sx, sy in lot.stall_centers:
            spx, spy = projector.carla_to_pixel(sx, sy)
            d4.ellipse([spx * scale_x - 3, spy * scale_y - 3, spx * scale_x + 3, spy * scale_y + 3], fill=(255, 255, 0, 255))

    panel_4 = Image.alpha_composite(panel_4.convert("RGBA"), overlay_4).convert("RGB")
    d4_draw = ImageDraw.Draw(panel_4)
    d4_draw.rectangle([10, 10, 420, 42], fill=(0, 0, 0, 180))
    d4_draw.text((16, 16), f"4. Detected Parking Lots ({len(parking_lots)} lots, {total_stalls} stalls)", fill=(255, 255, 255))

    # Combine into 2x2 grid
    grid_img = Image.new("RGB", (panel_w * 2 + 10, panel_h * 2 + 10), color=(20, 20, 25))
    grid_img.paste(panel_1, (0, 0))
    grid_img.paste(panel_2, (panel_w + 10, 0))
    grid_img.paste(panel_3, (0, panel_h + 10))
    grid_img.paste(panel_4, (panel_w + 10, panel_h + 10))

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    grid_img.save(out_p)
    return out_p
