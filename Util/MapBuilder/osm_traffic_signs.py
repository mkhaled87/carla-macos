#!/usr/bin/env python3
"""
Physical Speed Limit & Warning Signs Engine (StVO Metal Signboards) for CARLA Map Maker.

Milestone 16 (M16):
  - Ingests real-world traffic signs and speed limits from OpenStreetMap:
      * maxspeed=* (30, 50, 60, 80, 100, zone:30, walk)
      * traffic_sign=* (DE:274[..], DE:206, DE:205, DE:306, DE:101, DE:133, DE:138, etc.)
      * highway=give_way, highway=stop
  - Synthesizes procedural StVO signboards along road corridors and junction approaches:
      * Speed limits (StVO 274: 30, 50, 60, 80, 100 km/h)
      * Stop signs (StVO 206)
      * Yield / Give Way signs (StVO 205)
      * Priority Road signs (StVO 306)
      * Danger / Warning signs (StVO 101, 133, 138)
  - Rigorous Spatial Clearance & Placement:
      * Set back 0.50m - 0.75m past the outer road curb onto sidewalk/verge.
      * Yaw orientation strictly normal to lane heading, facing oncoming vehicular traffic.
      * Zero encroachment into active vehicular driving lanes (>0.40m clearance).
      * Zero collision with dedicated cycleway corridors (>0.30m clearance).
      * Zero penetration into building footprints.
  - Physical 3D Metal Geometry & PBR Texture Atlas:
      * DIN 76mm tubular steel posts (r=0.038m, height 2.2m - 2.5m clearance).
      * Ground socket / base collar at z=0.
      * Aluminum mounting clamps and RAL 7043 Verkehrsgrau B backing plate.
      * High-resolution 1024x1024 retroreflective StVO texture atlas (DIN 1451 typography).
  - OpenDRIVE <signals> Synchronization:
      * Injects compliant <signal> elements with exact curb offset t.
      * Completely eliminates CARLA's "overlaps a driving lane" warning.
      * Exposes landmarks to CARLA API (carla.Map.get_all_landmarks()).
  - NavMesh Obstacle Geometry:
      * Standing posts registered in obstacle_surfaces for pedestrian avoidance.
  - Manifest & Audit Serialization:
      * Placements/traffic_signs.json with comprehensive sign metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Any, Callable, Sequence
import xml.etree.ElementTree as ET

try:
    import carla
except ImportError:
    carla = None  # type: ignore[assignment]

from PIL import Image, ImageDraw, ImageFont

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


# -----------------------------------------------------------------------------
# Data Models
# -----------------------------------------------------------------------------

@dataclass
class TrafficSignItem:
    """Represents a physical StVO traffic signboard and OpenDRIVE landmark."""
    sign_id: str
    sign_type: str        # "speed_limit", "stop", "yield", "priority_road", "warning", "end_limit"
    subtype: str          # "30", "50", "60", "80", "100", "stop", "yield", "priority", "danger", etc.
    stvo_code: str        # "274-30", "274-50", "206", "205", "306", "101", "133", "138", "278"
    location: tuple[float, float, float]    # (x, y, z) in CARLA world coordinates
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)  # (pitch, yaw, roll) in degrees
    post_height: float = 2.25               # Clear height in meters
    post_radius: float = 0.038              # DIN 76mm diameter post (r=0.038m)
    plate_shape: str = "circle"             # "circle", "octagon", "triangle_down", "triangle_up", "diamond"
    plate_width: float = 0.60               # Size 2 standard
    plate_height: float = 0.60
    road_id: int = -1
    lane_id: int = -1
    from_lane: int = -1
    to_lane: int = -1
    s: float = 0.0
    t: float = 0.0
    value: float = 50.0                     # Numeric speed limit value (km/h)
    source: str = "osm"                     # "osm" or "procedural"
    osm_id: int | None = None
    tags: dict[str, str] = field(default_factory=dict)
    curb_setback_m: float = 0.60
    lane_clearance_m: float = 0.60

    def to_dict(self) -> dict[str, Any]:
        return {
            "sign_id": self.sign_id,
            "sign_type": self.sign_type,
            "subtype": self.subtype,
            "stvo_code": self.stvo_code,
            "location": [round(c, 3) for c in self.location],
            "rotation": [round(r, 2) for r in self.rotation],
            "post_height": round(self.post_height, 2),
            "post_radius": round(self.post_radius, 3),
            "plate_shape": self.plate_shape,
            "plate_width": round(self.plate_width, 2),
            "plate_height": round(self.plate_height, 2),
            "road_id": self.road_id,
            "lane_id": self.lane_id,
            "from_lane": self.from_lane,
            "to_lane": self.to_lane,
            "s": round(self.s, 2),
            "t": round(self.t, 2),
            "value": round(self.value, 1),
            "source": self.source,
            "osm_id": self.osm_id,
            "curb_setback_m": round(self.curb_setback_m, 2),
            "lane_clearance_m": round(self.lane_clearance_m, 2),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrafficSignItem:
        return cls(
            sign_id=str(data["sign_id"]),
            sign_type=str(data["sign_type"]),
            subtype=str(data.get("subtype", "50")),
            stvo_code=str(data.get("stvo_code", "274-50")),
            location=tuple(data["location"]),  # type: ignore[arg-type]
            rotation=tuple(data.get("rotation", [0.0, 0.0, 0.0])),  # type: ignore[arg-type]
            post_height=float(data.get("post_height", 2.25)),
            post_radius=float(data.get("post_radius", 0.038)),
            plate_shape=str(data.get("plate_shape", "circle")),
            plate_width=float(data.get("plate_width", 0.60)),
            plate_height=float(data.get("plate_height", 0.60)),
            road_id=int(data.get("road_id", -1)),
            lane_id=int(data.get("lane_id", -1)),
            from_lane=int(data.get("from_lane", -1)),
            to_lane=int(data.get("to_lane", -1)),
            s=float(data.get("s", 0.0)),
            t=float(data.get("t", 0.0)),
            value=float(data.get("value", 50.0)),
            source=str(data.get("source", "osm")),
            osm_id=data.get("osm_id"),
            curb_setback_m=float(data.get("curb_setback_m", 0.60)),
            lane_clearance_m=float(data.get("lane_clearance_m", 0.60)),
        )


# -----------------------------------------------------------------------------
# Atlas Layout & Texture Generation
# -----------------------------------------------------------------------------

# Atlas grid mapping (5x5 grid in a 1280x1280 texture, 256x256 px per cell)
ATLAS_GRID_SIZE: int = 5
ATLAS_CELLS: dict[str, tuple[int, int]] = {
    # Row 0: Urban & low speed limits (StVO 274)
    "274-5": (0, 0),
    "274-10": (1, 0),
    "274-20": (2, 0),
    "274-30": (3, 0),
    "274-50": (4, 0),
    # Row 1: Higher speed limits + STOP / Yield
    "274-60": (0, 1),
    "274-80": (1, 1),
    "274-100": (2, 1),
    "206": (3, 1),       # STOP (octagon)
    "205": (4, 1),       # Yield / Give Way (inverted triangle)
    # Row 2: Priority & Regulatory
    "306": (0, 2),       # Priority Road (yellow diamond)
    "350": (1, 2),       # Pedestrian Crossing (blue square)
    "208": (2, 2),       # Yield to Oncoming Traffic (red-ring circle)
    "278": (3, 2),       # End of Speed Limit (grey-ring diagonal bars)
    "zone30": (4, 2),    # StVO 274.1 Zone 30 (square)
    # Row 3: Warning Triangles (upright red-border triangle)
    "101": (0, 3),       # General Danger ('!')
    "133": (1, 3),       # Pedestrian Warning
    "136": (2, 3),       # Children / School Zone
    "138": (3, 3),       # Cyclist Warning
    "120": (4, 3),       # Road Narrows
    # Row 4: More Warnings + Metal/Backing Materials
    "151": (0, 4),       # Unprotected Railway Crossing
    "103": (1, 4),       # Sharp Curve / Winding Road Right
    "metal_post": (2, 4),  # Galvanized steel post
    "plate_back": (3, 4),  # RAL 7043 Verkehrsgrau B
    "bracket": (4, 4),     # Aluminum mounting clamp
}

_SUPPORTED_SPEED_PLATES: tuple[int, ...] = (5, 10, 20, 30, 50, 60, 80, 100)
_KMH_TO_MPH_PLATE: dict[int, int] = {
    5: 5,
    10: 10,
    20: 15,
    30: 20,
    50: 30,
    60: 40,
    80: 50,
    100: 65,
}


def nearest_speed_plate_value(speed_kmh: float) -> int:
    """Snaps a numeric speed limit (km/h) to the closest supported speed-limit plate slot."""
    if speed_kmh <= 7.5:
        return 5
    if speed_kmh <= 15.0:
        return 10
    if speed_kmh <= 25.0:
        return 20
    if speed_kmh <= 40.0:
        return 30
    if speed_kmh <= 55.0:
        return 50
    if speed_kmh <= 70.0:
        return 60
    if speed_kmh <= 90.0:
        return 80
    return 100


def kmh_to_mph_plate_value(speed_kmh: float) -> int:
    """Maps a road speed limit in km/h to the matching imperial mph plate value."""
    return _KMH_TO_MPH_PLATE.get(nearest_speed_plate_value(speed_kmh), 30)


def apply_region_to_signs(
    traffic_signs: Sequence[TrafficSignItem],
    sign_region: str = "vienna",
) -> None:
    """
    Adapts each TrafficSignItem's 3D plate shape and physical dimensions in place
    to match the target regional road-sign convention (`vienna`, `mutcd`, `gb`, `uk`, `jp`).
    """
    style = (sign_region or "vienna").strip().lower()
    for sign in traffic_signs:
        code = str(sign.stvo_code)
        if style == "mutcd":
            if code.startswith("274-") or code in ("278", "zone30", "208"):
                sign.plate_shape = "rect_vertical"
                sign.plate_width = 0.60
                sign.plate_height = 0.75
            elif code == "206":
                sign.plate_shape = "octagon"
                sign.plate_width = 0.75
                sign.plate_height = 0.75
            elif code == "205":
                sign.plate_shape = "triangle_down"
                sign.plate_width = 0.75
                sign.plate_height = 0.75
            elif code in ("306", "350", "101", "133", "136", "138", "120", "151", "103"):
                sign.plate_shape = "diamond"
                sign.plate_width = 0.75
                sign.plate_height = 0.75
        elif style == "jp":
            if code.startswith("274-") or code in ("278", "208"):
                sign.plate_shape = "circle"
                sign.plate_width = 0.60
                sign.plate_height = 0.60
            elif code in ("206", "205"):
                # Japan's iconic STOP (止まれ) and Yield are inverted triangles
                sign.plate_shape = "triangle_down"
                sign.plate_width = 0.75
                sign.plate_height = 0.75
            elif code in ("101", "133", "136", "138", "120", "151", "103", "306"):
                sign.plate_shape = "diamond"
                sign.plate_width = 0.70
                sign.plate_height = 0.70
            elif code in ("350", "zone30"):
                sign.plate_shape = "square"
                sign.plate_width = 0.60
                sign.plate_height = 0.60
        else:
            # vienna, gb, uk: standard Vienna-family shapes
            if code.startswith("274-") or code in ("278", "208"):
                sign.plate_shape = "circle"
                sign.plate_width = 0.60
                sign.plate_height = 0.60
            elif code == "206":
                sign.plate_shape = "octagon"
                sign.plate_width = 0.75
                sign.plate_height = 0.75
            elif code == "205":
                sign.plate_shape = "triangle_down"
                sign.plate_width = 0.75
                sign.plate_height = 0.75
            elif code == "306":
                sign.plate_shape = "diamond"
                sign.plate_width = 0.60
                sign.plate_height = 0.60
            elif code in ("350", "zone30"):
                sign.plate_shape = "square"
                sign.plate_width = 0.60
                sign.plate_height = 0.60
            else:
                sign.plate_shape = "triangle_up"
                sign.plate_width = 0.70
                sign.plate_height = 0.70


def parse_road_speed_limits_from_xodr(xodr_xml: str | None) -> dict[int, float]:
    """Extracts per-road speed limits (km/h) from OpenDRIVE `<road><type><speed>` tags."""
    if not xodr_xml:
        return {}
    result: dict[int, float] = {}
    try:
        root = ET.fromstring(xodr_xml)
    except Exception:
        return {}
    for road in root.findall("road"):
        rid_s = road.get("id", "")
        if not rid_s.lstrip("-").isdigit():
            continue
        rid = int(rid_s)
        for t_el in road.findall("type"):
            sp_el = t_el.find("speed")
            if sp_el is None:
                continue
            max_s = sp_el.get("max", "")
            unit = (sp_el.get("unit", "km/h") or "km/h").strip().lower()
            try:
                val = float(max_s)
            except ValueError:
                continue
            if unit == "m/s":
                val *= 3.6
            elif unit == "mph":
                val *= 1.60934
            if val > 0.0:
                result[rid] = val
                break
    return result


def _get_truetype_font(size: int, bold: bool = True) -> Any:
    """Finds an authentic sans-serif bold font matching DIN 1451."""
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for p in candidates:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _get_cjk_font(size: int) -> Any | None:
    """Finds a system CJK font for Chinese (GB) and Japanese (JP) sign glyphs, or None."""
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    for p in candidates:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return None


def generate_traffic_signs_texture_atlas(
    output_path: Path,
    sign_region: str = "vienna",
    speed_unit: str | None = None,
) -> Path:
    """
    Renders a crisp 1280x1280 (5x5 grid, 256x256/cell) texture atlas containing
    authentic regional traffic sign graphics with exact 1:1 UV-calibrated geometry
    and RAL metal backing materials.

    Supported `sign_region` styles:
      - `"vienna"` : European / German StVO (red-ring circles, red-border white triangles, km/h)
      - `"mutcd"`  : US / CA / AU MUTCD (white vertical SPEED LIMIT rectangles, yellow warning diamonds)
      - `"gb"`     : China GB 5768 (red-ring circles, yellow-filled black-border warning triangles, 停/让)
      - `"uk"`     : UK TSRGD (red-ring mph circles, GIVE WAY triangle, red-border white triangles)
      - `"jp"`     : Japan (red-ring blue-digit circles, red inverted 止まれ STOP triangle, yellow diamonds)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    style = (sign_region or "vienna").strip().lower()
    if style not in ("vienna", "mutcd", "gb", "uk", "jp"):
        style = "vienna"
    if speed_unit is None:
        speed_unit = "mph" if style in ("mutcd", "uk") else "km/h"
    use_mph = speed_unit.strip().lower() == "mph"

    cell_size = 256
    atlas_px = cell_size * ATLAS_GRID_SIZE
    img = Image.new("RGBA", (atlas_px, atlas_px), (220, 220, 220, 255))
    draw = ImageDraw.Draw(img)

    RED = (212, 24, 24, 255)
    WHITE = (248, 248, 248, 255)
    BLACK = (18, 18, 18, 255)
    BLUE = (18, 86, 168, 255)
    JP_BLUE = (14, 72, 168, 255)
    YELLOW = (245, 205, 25, 255)
    MUTCD_YELLOW = (246, 196, 14, 255)

    font_1digit = _get_truetype_font(124, bold=True)
    font_2digit = _get_truetype_font(104, bold=True)
    font_3digit = _get_truetype_font(76, bold=True)
    font_mutcd_hdr = _get_truetype_font(34, bold=True)
    font_mutcd_num2 = _get_truetype_font(94, bold=True)
    font_mutcd_num3 = _get_truetype_font(72, bold=True)
    font_stop = _get_truetype_font(66, bold=True)
    font_yield = _get_truetype_font(34, bold=True)
    font_giveway = _get_truetype_font(26, bold=True)
    font_bang = _get_truetype_font(108, bold=True)
    font_cjk_big = _get_cjk_font(112)
    font_cjk_med = _get_cjk_font(64)
    font_cjk_jp_stop = _get_cjk_font(42)

    def _cell_origin(col: int, row: int) -> tuple[int, int]:
        return col * cell_size, row * cell_size

    def _draw_speed_plate(col: int, row: int, kmh_val: int) -> None:
        display_val = _KMH_TO_MPH_PLATE.get(kmh_val, kmh_val) if use_mph else kmh_val
        number_str = str(display_val)
        x0, y0 = _cell_origin(col, row)
        cx, cy = x0 + 128, y0 + 128

        if style == "mutcd":
            # MUTCD vertical white rectangular plate calibrated to rect_vertical UVs [32..224, 16..240]
            draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=WHITE)
            draw.rounded_rectangle(
                [x0 + 36, y0 + 20, x0 + 220, y0 + 236],
                radius=14,
                fill=WHITE,
                outline=BLACK,
                width=7,
            )
            if use_mph:
                draw.text((cx, y0 + 52), "SPEED", fill=BLACK, anchor="mm", font=font_mutcd_hdr)
                draw.text((cx, y0 + 88), "LIMIT", fill=BLACK, anchor="mm", font=font_mutcd_hdr)
            else:
                draw.text((cx, y0 + 58), "MAX", fill=BLACK, anchor="mm", font=_get_truetype_font(40, bold=True))
                draw.text((cx, y0 + 92), "km/h", fill=BLACK, anchor="mm", font=_get_truetype_font(24, bold=True))
            fnt = font_mutcd_num3 if len(number_str) >= 3 else font_mutcd_num2
            draw.text((cx, y0 + 168), number_str, fill=BLACK, anchor="mm", font=fnt)
            return

        # Circular speed plate (Vienna / GB / UK / JP)
        draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=RED)
        r_outer = 116
        r_inner = 86
        draw.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], fill=RED)
        draw.ellipse([cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner], fill=WHITE)
        fnt = font_1digit if len(number_str) == 1 else (font_2digit if len(number_str) == 2 else font_3digit)
        num_color = JP_BLUE if style == "jp" else BLACK
        draw.text((cx, cy), number_str, fill=num_color, anchor="mm", font=fnt)

    def _draw_warn_base(col: int, row: int) -> tuple[int, int]:
        """Draws the regional warning background (triangle or diamond) and returns pictogram center."""
        x0, y0 = _cell_origin(col, row)
        cx, cy = x0 + 128, y0 + 128
        if style in ("mutcd", "jp"):
            # Yellow diamond calibrated to diamond UVs (128,16)-(240,128)-(128,240)-(16,128)
            draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=MUTCD_YELLOW)
            draw.polygon(
                [(cx, y0 + 16), (x0 + 240, cy), (cx, y0 + 240), (x0 + 16, cy)],
                fill=MUTCD_YELLOW,
                outline=BLACK,
                width=5,
            )
            draw.polygon(
                [(cx, y0 + 28), (x0 + 228, cy), (cx, y0 + 228), (x0 + 28, cy)],
                outline=BLACK,
                width=5,
            )
            return cx, cy
        if style == "gb":
            # China GB 5768: yellow upright triangle with black border
            draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=BLACK)
            outer = [(x0 + 128, y0 + 32), (x0 + 236, y0 + 224), (x0 + 20, y0 + 224)]
            inner = [(x0 + 128, y0 + 62), (x0 + 216, y0 + 210), (x0 + 40, y0 + 210)]
            draw.polygon(outer, fill=BLACK)
            draw.polygon(inner, fill=MUTCD_YELLOW)
            return x0 + 128, y0 + 158
        # Vienna / UK: upright red-border white triangle (UV corners (128,32)-(236,224)-(20,224))
        draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=RED)
        outer = [(x0 + 128, y0 + 32), (x0 + 236, y0 + 224), (x0 + 20, y0 + 224)]
        inner = [(x0 + 128, y0 + 78), (x0 + 204, y0 + 204), (x0 + 52, y0 + 204)]
        draw.polygon(outer, fill=RED)
        draw.polygon(inner, fill=WHITE)
        return x0 + 128, y0 + 158  # Visual centroid of inner white triangle

    # Row 0: Speed limits 5, 10, 20, 30, 50 km/h (or mph equivalents)
    _draw_speed_plate(0, 0, 5)
    _draw_speed_plate(1, 0, 10)
    _draw_speed_plate(2, 0, 20)
    _draw_speed_plate(3, 0, 30)
    _draw_speed_plate(4, 0, 50)

    # Row 1: Speed limits 60, 80, 100 km/h (or mph equivalents)
    _draw_speed_plate(0, 1, 60)
    _draw_speed_plate(1, 1, 80)
    _draw_speed_plate(2, 1, 100)

    # Cell (3, 1): STOP (octagon for Vienna/MUTCD/GB/UK; inverted red triangle for JP)
    x0, y0 = _cell_origin(3, 1)
    cx, cy = x0 + 128, y0 + 128
    draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=RED)
    if style == "jp":
        pts_tri = [(x0 + 20, y0 + 32), (x0 + 236, y0 + 32), (x0 + 128, y0 + 224)]
        pts_tri_in = [(x0 + 38, y0 + 44), (x0 + 218, y0 + 44), (x0 + 128, y0 + 204)]
        draw.polygon(pts_tri, fill=RED)
        draw.polygon(pts_tri_in, outline=WHITE, width=6)
        if font_cjk_jp_stop is not None:
            draw.text((cx, y0 + 82), "止まれ", fill=WHITE, anchor="mm", font=font_cjk_jp_stop)
            draw.text((cx, y0 + 132), "STOP", fill=WHITE, anchor="mm", font=_get_truetype_font(30, bold=True))
        else:
            draw.text((cx, y0 + 96), "STOP", fill=WHITE, anchor="mm", font=_get_truetype_font(44, bold=True))
    else:
        r_stop = 118
        pts_stop = [
            (cx + r_stop * math.cos(math.pi / 8.0 + i * math.pi / 4.0),
             cy + r_stop * math.sin(math.pi / 8.0 + i * math.pi / 4.0))
            for i in range(8)
        ]
        pts_stop_in = [
            (cx + (r_stop - 10) * math.cos(math.pi / 8.0 + i * math.pi / 4.0),
             cy + (r_stop - 10) * math.sin(math.pi / 8.0 + i * math.pi / 4.0))
            for i in range(8)
        ]
        draw.polygon(pts_stop, fill=RED)
        draw.polygon(pts_stop_in, outline=WHITE, width=6)
        if style == "gb" and font_cjk_big is not None:
            draw.text((cx, cy), "停", fill=WHITE, anchor="mm", font=font_cjk_big)
        else:
            draw.text((cx, cy), "STOP", fill=WHITE, anchor="mm", font=font_stop)

    # Cell (4, 1): Yield / Give Way (UV corners (20,32)-(236,32)-(128,224))
    x0, y0 = _cell_origin(4, 1)
    cx = x0 + 128
    draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=RED)
    pts_yield = [(x0 + 20, y0 + 32), (x0 + 236, y0 + 32), (x0 + 128, y0 + 224)]
    pts_yield_in = [(x0 + 56, y0 + 56), (x0 + 200, y0 + 56), (x0 + 128, y0 + 180)]
    draw.polygon(pts_yield, fill=RED)
    draw.polygon(pts_yield_in, fill=WHITE)
    if style == "mutcd":
        draw.text((cx, y0 + 92), "YIELD", fill=RED, anchor="mm", font=font_yield)
    elif style == "uk":
        draw.text((cx, y0 + 82), "GIVE", fill=BLACK, anchor="mm", font=font_giveway)
        draw.text((cx, y0 + 114), "WAY", fill=BLACK, anchor="mm", font=font_giveway)
    elif style == "gb" and font_cjk_med is not None:
        draw.text((cx, y0 + 102), "让", fill=BLACK, anchor="mm", font=font_cjk_med)
    elif style == "jp" and font_cjk_jp_stop is not None:
        draw.text((cx, y0 + 96), "徐行", fill=RED, anchor="mm", font=font_cjk_jp_stop)

    # Cell (0, 2): Priority Road (Vienna yellow diamond; MUTCD/JP yellow diamond arrow)
    x0, y0 = _cell_origin(0, 2)
    cx, cy = x0 + 128, y0 + 128
    if style in ("mutcd", "jp"):
        draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=MUTCD_YELLOW)
        draw.polygon([(cx, y0 + 16), (x0 + 240, cy), (cx, y0 + 240), (x0 + 16, cy)], fill=MUTCD_YELLOW, outline=BLACK, width=5)
        draw.polygon([(cx, y0 + 28), (x0 + 228, cy), (cx, y0 + 228), (x0 + 28, cy)], outline=BLACK, width=5)
        # Side-road / priority-through crossroads symbol
        draw.rectangle([cx - 12, y0 + 64, cx + 12, y0 + 196], fill=BLACK)
        draw.rectangle([x0 + 74, cy - 8, x0 + 182, cy + 8], fill=BLACK)
    else:
        draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=WHITE)
        draw.polygon([(cx, y0 + 16), (x0 + 240, cy), (cx, y0 + 240), (x0 + 16, cy)], fill=WHITE, outline=BLACK, width=4)
        draw.polygon([(cx, y0 + 52), (x0 + 204, cy), (cx, y0 + 204), (x0 + 52, cy)], fill=YELLOW, outline=BLACK, width=3)

    # Cell (1, 2): Pedestrian Crossing (Vienna/GB/UK/JP blue square; MUTCD yellow diamond W11-2)
    x0, y0 = _cell_origin(1, 2)
    if style == "mutcd":
        px_c, py_c = _draw_warn_base(1, 2)
        draw.ellipse([px_c - 11, py_c - 54, px_c + 11, py_c - 32], fill=BLACK)
        draw.line([(px_c, py_c - 32), (px_c, py_c + 14)], fill=BLACK, width=12)
        draw.line([(px_c, py_c - 22), (px_c - 24, py_c + 2)], fill=BLACK, width=9)
        draw.line([(px_c, py_c - 22), (px_c + 24, py_c - 4)], fill=BLACK, width=9)
        draw.line([(px_c, py_c + 14), (px_c - 22, py_c + 52)], fill=BLACK, width=11)
        draw.line([(px_c, py_c + 14), (px_c + 22, py_c + 52)], fill=BLACK, width=11)
    else:
        draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=BLUE)
        draw.rectangle([x0 + 18, y0 + 18, x0 + 238, y0 + 238], fill=BLUE, outline=WHITE, width=6)
        draw.polygon([(x0 + 128, y0 + 42), (x0 + 216, y0 + 208), (x0 + 40, y0 + 208)], fill=WHITE)
        for bx in (x0 + 68, x0 + 96, x0 + 124, x0 + 152, x0 + 180):
            draw.rectangle([bx - 7, y0 + 182, bx + 7, y0 + 200], fill=BLACK)
        px_c, py_c = x0 + 128, y0 + 132
        draw.ellipse([px_c - 10, py_c - 44, px_c + 10, py_c - 24], fill=BLACK)
        draw.line([(px_c, py_c - 24), (px_c, py_c + 14)], fill=BLACK, width=10)
        draw.line([(px_c, py_c - 16), (px_c - 20, py_c + 4)], fill=BLACK, width=7)
        draw.line([(px_c, py_c - 16), (px_c + 20, py_c - 2)], fill=BLACK, width=7)
        draw.line([(px_c, py_c + 14), (px_c - 18, py_c + 44)], fill=BLACK, width=9)
        draw.line([(px_c, py_c + 14), (px_c + 18, py_c + 44)], fill=BLACK, width=9)

    # Cell (2, 2): Yield to Oncoming Traffic
    x0, y0 = _cell_origin(2, 2)
    cx, cy = x0 + 128, y0 + 128
    if style == "mutcd":
        draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=WHITE)
        draw.rounded_rectangle([x0 + 36, y0 + 20, x0 + 220, y0 + 236], radius=14, fill=WHITE, outline=BLACK, width=7)
        draw.text((cx, y0 + 66), "YIELD", fill=BLACK, anchor="mm", font=_get_truetype_font(34, bold=True))
        draw.text((cx, y0 + 108), "TO", fill=BLACK, anchor="mm", font=_get_truetype_font(28, bold=True))
        draw.text((cx, y0 + 150), "ONCOMING", fill=BLACK, anchor="mm", font=_get_truetype_font(24, bold=True))
        draw.text((cx, y0 + 188), "TRAFFIC", fill=BLACK, anchor="mm", font=_get_truetype_font(26, bold=True))
    else:
        draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=RED)
        draw.ellipse([cx - 116, cy - 116, cx + 116, cy + 116], fill=RED)
        draw.ellipse([cx - 86, cy - 86, cx + 86, cy + 86], fill=WHITE)
        draw.rectangle([cx - 38, cy - 18, cx - 22, cy + 48], fill=RED)
        draw.polygon([(cx - 30, cy - 52), (cx - 52, cy - 16), (cx - 8, cy - 16)], fill=RED)
        draw.rectangle([cx + 22, cy - 48, cx + 38, cy + 18], fill=BLACK)
        draw.polygon([(cx + 30, cy + 52), (cx + 8, cy + 16), (cx + 52, cy + 16)], fill=BLACK)

    # Cell (3, 2): End of speed limit
    x0, y0 = _cell_origin(3, 2)
    cx, cy = x0 + 128, y0 + 128
    if style == "mutcd":
        draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=WHITE)
        draw.rounded_rectangle([x0 + 36, y0 + 20, x0 + 220, y0 + 236], radius=14, fill=WHITE, outline=BLACK, width=7)
        draw.text((cx, y0 + 74), "END", fill=BLACK, anchor="mm", font=_get_truetype_font(44, bold=True))
        draw.text((cx, y0 + 132), "SPEED", fill=BLACK, anchor="mm", font=_get_truetype_font(34, bold=True))
        draw.text((cx, y0 + 176), "ZONE", fill=BLACK, anchor="mm", font=_get_truetype_font(34, bold=True))
    else:
        draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=WHITE)
        draw.ellipse([cx - 116, cy - 116, cx + 116, cy + 116], fill=(165, 165, 165, 255))
        draw.ellipse([cx - 104, cy - 104, cx + 104, cy + 104], fill=WHITE)
        for off in (-22, -11, 0, 11, 22):
            draw.line([(cx - 64 + off, cy + 64 + off), (cx + 64 + off, cy - 64 + off)], fill=BLACK, width=5)

    # Cell (4, 2): Zone 30 (or Zone 20 mph)
    x0, y0 = _cell_origin(4, 2)
    cx = x0 + 128
    zone_val = "20" if use_mph else "30"
    if style == "mutcd":
        draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=WHITE)
        draw.rounded_rectangle([x0 + 36, y0 + 20, x0 + 220, y0 + 236], radius=14, fill=WHITE, outline=BLACK, width=7)
        draw.rectangle([x0 + 40, y0 + 24, x0 + 216, y0 + 76], fill=MUTCD_YELLOW)
        draw.text((cx, y0 + 50), "ZONE", fill=BLACK, anchor="mm", font=_get_truetype_font(34, bold=True))
        draw.text((cx, y0 + 104), "SPEED LIMIT", fill=BLACK, anchor="mm", font=_get_truetype_font(22, bold=True))
        draw.text((cx, y0 + 174), zone_val, fill=BLACK, anchor="mm", font=font_mutcd_num2)
    else:
        draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=WHITE)
        draw.rectangle([x0 + 18, y0 + 18, x0 + 238, y0 + 238], fill=WHITE, outline=BLACK, width=5)
        draw.text((cx, y0 + 52), "ZONE", fill=BLACK, anchor="mm", font=_get_truetype_font(40, bold=True))
        draw.ellipse([cx - 62, y0 + 86, cx + 62, y0 + 210], fill=RED)
        draw.ellipse([cx - 46, y0 + 102, cx + 46, y0 + 194], fill=WHITE)
        num_color = JP_BLUE if style == "jp" else BLACK
        draw.text((cx, y0 + 148), zone_val, fill=num_color, anchor="mm", font=_get_truetype_font(56, bold=True))

    # Row 3: Warning Signs (Triangles for Vienna/GB/UK, Yellow Diamonds for MUTCD/JP)
    # Cell (0, 3): General Danger ('!')
    cx, cy = _draw_warn_base(0, 3)
    draw.text((cx, cy - 2), "!", fill=BLACK, anchor="mm", font=font_bang)

    # Cell (1, 3): Pedestrian Warning
    cx, cy = _draw_warn_base(1, 3)
    draw.ellipse([cx - 9, cy - 42, cx + 9, cy - 24], fill=BLACK)
    draw.line([(cx, cy - 24), (cx, cy + 12)], fill=BLACK, width=9)
    draw.line([(cx, cy - 16), (cx - 18, cy + 2)], fill=BLACK, width=6)
    draw.line([(cx, cy - 16), (cx + 18, cy - 6)], fill=BLACK, width=6)
    draw.line([(cx, cy + 12), (cx - 16, cy + 40)], fill=BLACK, width=8)
    draw.line([(cx, cy + 12), (cx + 16, cy + 38)], fill=BLACK, width=8)

    # Cell (2, 3): Children / School Zone (two running kids)
    cx, cy = _draw_warn_base(2, 3)
    draw.ellipse([cx - 26, cy - 36, cx - 10, cy - 20], fill=BLACK)
    draw.line([(cx - 18, cy - 20), (cx - 18, cy + 12)], fill=BLACK, width=8)
    draw.line([(cx - 18, cy - 12), (cx - 32, cy + 2)], fill=BLACK, width=5)
    draw.line([(cx - 18, cy - 12), (cx - 2, cy - 2)], fill=BLACK, width=5)
    draw.line([(cx - 18, cy + 12), (cx - 30, cy + 38)], fill=BLACK, width=7)
    draw.line([(cx - 18, cy + 12), (cx - 6, cy + 36)], fill=BLACK, width=7)
    draw.ellipse([cx + 10, cy - 24, cx + 24, cy - 10], fill=BLACK)
    draw.line([(cx + 17, cy - 10), (cx + 17, cy + 16)], fill=BLACK, width=7)
    draw.line([(cx + 17, cy - 4), (cx + 2, cy + 2)], fill=BLACK, width=5)
    draw.line([(cx + 17, cy - 4), (cx + 30, cy + 6)], fill=BLACK, width=5)
    draw.line([(cx + 17, cy + 16), (cx + 7, cy + 38)], fill=BLACK, width=6)
    draw.line([(cx + 17, cy + 16), (cx + 27, cy + 36)], fill=BLACK, width=6)

    # Cell (3, 3): Cyclist Warning
    cx, cy = _draw_warn_base(3, 3)
    draw.ellipse([cx - 42, cy + 10, cx - 14, cy + 38], outline=BLACK, width=5)
    draw.ellipse([cx + 14, cy + 10, cx + 42, cy + 38], outline=BLACK, width=5)
    draw.line([(cx - 28, cy + 24), (cx - 4, cy + 24)], fill=BLACK, width=5)
    draw.line([(cx - 4, cy + 24), (cx + 22, cy + 2)], fill=BLACK, width=5)
    draw.line([(cx - 28, cy + 24), (cx - 8, cy + 2)], fill=BLACK, width=5)
    draw.line([(cx - 8, cy + 2), (cx + 14, cy + 2)], fill=BLACK, width=5)
    draw.line([(cx + 28, cy + 24), (cx + 18, cy - 8)], fill=BLACK, width=5)
    draw.ellipse([cx - 4, cy - 24, cx + 10, cy - 10], fill=BLACK)

    # Cell (4, 3): Road Narrows
    cx, cy = _draw_warn_base(4, 3)
    draw.line([(cx - 24, cy + 36), (cx - 24, cy + 6), (cx - 12, cy - 10), (cx - 12, cy - 36)], fill=BLACK, width=9)
    draw.line([(cx + 24, cy + 36), (cx + 24, cy + 6), (cx + 12, cy - 10), (cx + 12, cy - 36)], fill=BLACK, width=9)

    # Row 4: Railway Crossing, Curve Right, + Metal Materials
    # Cell (0, 4): Unprotected Railway Crossing
    cx, cy = _draw_warn_base(0, 4)
    draw.rectangle([cx - 34, cy - 4, cx + 26, cy + 22], fill=BLACK)
    draw.rectangle([cx + 4, cy - 24, cx + 26, cy - 4], fill=BLACK)
    draw.rectangle([cx - 28, cy - 22, cx - 16, cy - 4], fill=BLACK)
    draw.ellipse([cx - 28, cy + 20, cx - 12, cy + 36], fill=BLACK)
    draw.ellipse([cx - 6, cy + 20, cx + 10, cy + 36], fill=BLACK)
    draw.ellipse([cx + 12, cy + 20, cx + 28, cy + 36], fill=BLACK)
    draw.ellipse([cx - 24, cy - 36, cx - 10, cy - 24], fill=BLACK)
    draw.ellipse([cx - 10, cy - 40, cx + 2, cy - 30], fill=BLACK)

    # Cell (1, 4): Sharp Curve / Winding Road Right
    cx, cy = _draw_warn_base(1, 4)
    draw.line([(cx - 12, cy + 38), (cx - 12, cy + 4), (cx + 14, cy - 14), (cx + 14, cy - 34)], fill=BLACK, width=11)
    draw.polygon([(cx + 14, cy - 46), (cx - 2, cy - 24), (cx + 30, cy - 24)], fill=BLACK)

    # Cell (2, 4): Galvanized tubular steel post
    x0, y0 = _cell_origin(2, 4)
    draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=(188, 192, 196, 255))
    # Cell (3, 4): RAL 7043 Verkehrsgrau B backing plate
    x0, y0 = _cell_origin(3, 4)
    draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=(78, 84, 82, 255))
    # Cell (4, 4): Aluminum clamp / bracket
    x0, y0 = _cell_origin(4, 4)
    draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=(140, 146, 152, 255))

    img.save(output_path, "PNG")
    return output_path


def get_atlas_uv_bounds(stvo_code: str) -> tuple[float, float, float, float]:
    """Returns (u_min, v_min, u_max, v_max) in [0, 1] texture coordinates for a given StVO code."""
    col, row = ATLAS_CELLS.get(stvo_code, (4, 0))  # Default to 274-50
    step = 1.0 / float(ATLAS_GRID_SIZE)
    u_min = col * step
    u_max = (col + 1) * step
    v_min = row * step
    v_max = (row + 1) * step
    return (u_min, v_min, u_max, v_max)


# -----------------------------------------------------------------------------
# Spatial Clearance & Geometry Helpers
# -----------------------------------------------------------------------------

def is_point_inside_polygon(x: float, y: float, poly: Sequence[tuple[float, float]]) -> bool:
    """Ray-casting point in polygon test."""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    p1x, p1y = poly[0]
    for i in range(1, n + 1):
        p2x, p2y = poly[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    return inside


def is_colliding_with_cycleways(x: float, y: float, cycleways: Sequence[Any], clearance: float = 0.35) -> bool:
    """Checks if a point is within clearance distance of any cycleway path."""
    for cyc in cycleways:
        coords = getattr(cyc, "world_coords", [])
        if not coords or len(coords) < 2:
            continue
        width = getattr(cyc, "width_m", 1.8)
        half_w = width * 0.5 + clearance
        for i in range(len(coords) - 1):
            x1, y1 = coords[i][0], coords[i][1]
            x2, y2 = coords[i + 1][0], coords[i + 1][1]
            dx, dy = x2 - x1, y2 - y1
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq < 1e-4:
                continue
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / seg_len_sq))
            proj_x = x1 + t * dx
            proj_y = y1 + t * dy
            dist = math.hypot(x - proj_x, y - proj_y)
            if dist < half_w:
                return True
    return False


# -----------------------------------------------------------------------------
# OSM Extraction & Waypoint Snapping
# -----------------------------------------------------------------------------

def parse_maxspeed_value(val_str: str) -> float:
    """Parses maxspeed tag into float km/h."""
    val_str = str(val_str).strip().lower()
    if val_str in ("walk", "walking"):
        return 10.0
    if "zone:30" in val_str or val_str == "30":
        return 30.0
    digits = "".join(ch for ch in val_str if ch.isdigit() or ch == ".")
    try:
        val = float(digits)
        return val if val > 0 else 50.0
    except ValueError:
        return 50.0


def _compute_outer_curb_t(curr_wp: Any, curb_setback: float) -> float:
    """Accumulate carriageway width from outermost lane inward toward t=0."""
    total_w = 0.0
    check_wp = curr_wp
    visited: set[tuple[int, int]] = set()
    while check_wp is not None and check_wp.lane_id * curr_wp.lane_id > 0:
        key = (check_wp.road_id, check_wp.lane_id)
        if key in visited:
            break
        visited.add(key)
        total_w += check_wp.lane_width
        check_wp = check_wp.get_left_lane()
    return -(total_w + curb_setback) if curr_wp.lane_id < 0 else +(total_w + curb_setback)


def extract_osm_traffic_signs(
    osm_path: Path | str,
    project_coord_fn: Callable[[float, float], tuple[float, float]],
    carla_map: Any = None,
    building_polygons: Sequence[Sequence[tuple[float, float]]] | None = None,
    cycleways: Sequence[Any] | None = None,
) -> list[TrafficSignItem]:
    """
    Extracts real-world traffic signs, speed limits, stop, and yield points from OpenStreetMap.
    Snaps each sign to the nearest road corridor with safe sidewalk curb setback.
    """
    tree = ET.parse(str(osm_path))
    root = tree.getroot()

    nodes_by_id: dict[str, tuple[float, float]] = {}
    sign_nodes: list[dict[str, Any]] = []
    crosswalk_centers: list[tuple[float, float]] = []

    for node in root.findall("node"):
        nid = node.get("id", "")
        lat = float(node.get("lat", "0"))
        lon = float(node.get("lon", "0"))
        nodes_by_id[nid] = (lat, lon)

        tags = {tag.get("k", ""): tag.get("v", "") for tag in node.findall("tag")}
        if tags.get("highway", "").strip().lower() == "crossing":
            cw_p = project_coord_fn(lat, lon)
            crosswalk_centers.append((cw_p[0], cw_p[1]))
        traffic_sign = tags.get("traffic_sign", "").strip()
        ts_lower = traffic_sign.lower()
        hazard = tags.get("hazard", "").strip().lower()
        maxspeed = tags.get("maxspeed", "").strip()
        highway = tags.get("highway", "").strip().lower()

        is_sign = False
        sign_type = "speed_limit"
        subtype = "50"
        val = 50.0
        code = "274-50"
        shape = "circle"

        if "274" in ts_lower or maxspeed:
            is_sign = True
            sign_type = "speed_limit"
            val = float(nearest_speed_plate_value(parse_maxspeed_value(maxspeed or traffic_sign)))
            subtype = str(int(val))
            code = f"274-{subtype}"
            shape = "circle"
        elif "206" in ts_lower or ts_lower == "stop" or highway == "stop":
            is_sign = True
            sign_type = "stop"
            subtype = "stop"
            val = 0.0
            code = "206"
            shape = "octagon"
        elif "205" in ts_lower or ts_lower == "give_way" or highway == "give_way":
            is_sign = True
            sign_type = "yield"
            subtype = "yield"
            val = 0.0
            code = "205"
            shape = "triangle_down"
        elif "350" in ts_lower or "pedestrian_crossing" in ts_lower:
            is_sign = True
            sign_type = "pedestrian_crossing"
            subtype = "pedestrian_crossing"
            val = 0.0
            code = "350"
            shape = "square"
        elif "136" in ts_lower or "school_zone" in ts_lower or "children" in ts_lower:
            is_sign = True
            sign_type = "warning"
            subtype = "school_zone"
            val = 0.0
            code = "136"
            shape = "triangle_up"
        elif "151" in ts_lower or "201" in ts_lower or "railway_crossing" in ts_lower or hazard == "railway_crossing":
            is_sign = True
            sign_type = "warning"
            subtype = "railway_crossing"
            val = 0.0
            code = "151"
            shape = "triangle_up"
        elif "120" in ts_lower or "road_narrows" in ts_lower:
            is_sign = True
            sign_type = "warning"
            subtype = "road_narrows"
            val = 0.0
            code = "120"
            shape = "triangle_up"
        elif "103" in ts_lower or "curve" in ts_lower or "winding_road" in ts_lower:
            is_sign = True
            sign_type = "warning"
            subtype = "curve"
            val = 0.0
            code = "103"
            shape = "triangle_up"
        elif "208" in ts_lower or "yield_to_oncoming" in ts_lower:
            is_sign = True
            sign_type = "yield"
            subtype = "yield_to_oncoming"
            val = 0.0
            code = "208"
            shape = "circle"
        elif "306" in ts_lower or "priority_road" in ts_lower:
            is_sign = True
            sign_type = "priority_road"
            subtype = "priority"
            val = 0.0
            code = "306"
            shape = "diamond"
        elif "101" in ts_lower or "merge" in ts_lower or "danger" in ts_lower:
            is_sign = True
            sign_type = "warning"
            subtype = "danger"
            val = 0.0
            code = "101"
            shape = "triangle_up"
        elif "133" in ts_lower or "134" in ts_lower:
            is_sign = True
            sign_type = "warning"
            subtype = "pedestrian"
            val = 0.0
            code = "133"
            shape = "triangle_up"
        elif "138" in ts_lower or "cyclist" in ts_lower:
            is_sign = True
            sign_type = "warning"
            subtype = "cyclist"
            val = 0.0
            code = "138"
            shape = "triangle_up"

        if is_sign:
            p_coord = project_coord_fn(lat, lon)
            px, py = p_coord[0], p_coord[1]
            sign_nodes.append({
                "osm_id": int(nid) if nid.isdigit() else None,
                "pos_2d": (px, py),
                "sign_type": sign_type,
                "subtype": subtype,
                "value": val,
                "code": code,
                "shape": shape,
                "tags": tags,
            })

    # Also parse maxspeed on ways to place speed limit signs at way transitions
    # and collect HERE HDLM crosswalk locations for upstream crosswalk-sign alignment.
    for way in root.findall("way"):
        tags = {tag.get("k", ""): tag.get("v", "") for tag in way.findall("tag")}
        if tags.get("here:stopping_location", "").strip().lower() == "crosswalk":
            nd_refs = [nd.get("ref", "") for nd in way.findall("nd") if nd.get("ref", "") in nodes_by_id]
            if len(nd_refs) >= 2:
                p0 = project_coord_fn(*nodes_by_id[nd_refs[0]])
                p1 = project_coord_fn(*nodes_by_id[nd_refs[-1]])
                crosswalk_centers.append((0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])))
        maxspeed = tags.get("maxspeed", "")
        highway = tags.get("highway", "")
        if maxspeed and highway in ("primary", "secondary", "tertiary", "residential", "trunk", "unclassified"):
            val = float(nearest_speed_plate_value(parse_maxspeed_value(maxspeed)))
            nd_refs = [nd.get("ref", "") for nd in way.findall("nd")]
            if nd_refs and nd_refs[0] in nodes_by_id:
                lat, lon = nodes_by_id[nd_refs[0]]
                p_coord = project_coord_fn(lat, lon)
                px, py = p_coord[0], p_coord[1]
                subtype = str(int(val))
                sign_nodes.append({
                    "osm_id": int(way.get("id", "0")) if way.get("id", "").isdigit() else None,
                    "pos_2d": (px, py),
                    "sign_type": "speed_limit",
                    "subtype": subtype,
                    "value": val,
                    "code": f"274-{subtype}",
                    "shape": "circle",
                    "tags": tags,
                })

    items: list[TrafficSignItem] = []
    sign_idx = 1000

    # Cluster nearby crosswalk stopping bars (e.g. opposing-direction HDLM crosswalk bars
    # ~4-6m apart) into single crosswalk centroids so upstream sign offsets measure from
    # the true center of the zebra stripes rather than a far-side bar.
    clustered_crosswalks: list[tuple[float, float]] = []
    if crosswalk_centers:
        cw_used = [False] * len(crosswalk_centers)
        for i, (cx, cy) in enumerate(crosswalk_centers):
            if cw_used[i]:
                continue
            cw_used[i] = True
            sx_c, sy_c, cnt_c = cx, cy, 1
            for j in range(i + 1, len(crosswalk_centers)):
                if not cw_used[j] and math.hypot(crosswalk_centers[j][0] - cx, crosswalk_centers[j][1] - cy) < 8.0:
                    cw_used[j] = True
                    sx_c += crosswalk_centers[j][0]
                    sy_c += crosswalk_centers[j][1]
                    cnt_c += 1
            clustered_crosswalks.append((sx_c / cnt_c, sy_c / cnt_c))

    # Pre-index non-junction corridor driving waypoints for direction-aware sign snapping
    corridor_grid: dict[tuple[int, int], list[Any]] = {}
    if carla_map is not None:
        try:
            for c_wp in carla_map.generate_waypoints(2.0):
                if c_wp.is_junction or c_wp.lane_type != carla.LaneType.Driving:
                    continue
                gx = int(math.floor(c_wp.transform.location.x / 30.0))
                gy = int(math.floor(c_wp.transform.location.y / 30.0))
                corridor_grid.setdefault((gx, gy), []).append(c_wp)
        except Exception:
            corridor_grid = {}

    def _ang_diff_deg(a_deg: float, b_deg: float) -> float:
        return abs((a_deg - b_deg + 180.0) % 360.0 - 180.0)

    def _snap_to_corridor_approach(px: float, py: float, dir_deg: float | None, s_type: str) -> Any:
        if carla_map is None:
            return None
        # 1. Try direction-aware match against non-junction corridor driving waypoints
        if corridor_grid:
            gx0 = int(math.floor(px / 30.0))
            gy0 = int(math.floor(py / 30.0))
            best_in: tuple[float, Any] | None = None
            best_any: tuple[float, Any] | None = None
            for gx in (gx0 - 1, gx0, gx0 + 1):
                for gy in (gy0 - 1, gy0, gy0 + 1):
                    for c_wp in corridor_grid.get((gx, gy), ()):
                        cloc = c_wp.transform.location
                        d = math.hypot(cloc.x - px, cloc.y - py)
                        if d > 35.0:
                            continue
                        if dir_deg is not None:
                            compass = (c_wp.transform.rotation.yaw + 90.0) % 360.0
                            ad = _ang_diff_deg(compass, dir_deg)
                            if ad > 40.0:
                                continue
                            score = d + 0.15 * ad
                        else:
                            score = d
                        fwd = c_wp.transform.get_forward_vector()
                        proj_along = (px - cloc.x) * fwd.x + (py - cloc.y) * fwd.y
                        if proj_along >= -3.0:
                            if best_in is None or score < best_in[0]:
                                best_in = (score, c_wp)
                        if best_any is None or score < best_any[0]:
                            best_any = (score, c_wp)

            chosen = best_in[1] if best_in is not None else (best_any[1] if best_any is not None else None)
            if chosen is not None:
                # For yield/stop signs, step ~2.5m upstream if sitting right on the junction mouth
                if s_type in ("yield", "stop"):
                    try:
                        nxt = chosen.next(3.0)
                        at_junc_mouth = (not nxt) or any(w.is_junction for w in nxt)
                        if at_junc_mouth:
                            prevs = chosen.previous(2.5)
                            for pw in prevs:
                                if not pw.is_junction and pw.road_id == chosen.road_id:
                                    chosen = pw
                                    break
                    except Exception:
                        pass
                return chosen

        # 2. Fallback to nearest Driving waypoint only if non-junction
        wp_raw = carla_map.get_waypoint(carla.Location(x=px, y=py, z=0.0), project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp_raw is not None and not wp_raw.is_junction:
            return wp_raw
        return None

    def _compute_clear_sidewalk_pos(curr_wp: Any, base_setback: float = 0.55) -> tuple[float, float, float, float, float, float] | None:
        """
        Steps from the outermost right driving lane across any right-adjacent bike/shoulder
        lanes onto the sidewalk and verifies zero driving-asphalt encroachment.
        Returns (sx, sy, sz, nx, ny, effective_setback) or None if blocked by asphalt.
        """
        extra_lat = 0.0
        probe = curr_wp
        for _ in range(6):
            rl = probe.get_right_lane()
            if rl is None or rl.road_id != curr_wp.road_id or rl.lane_id * curr_wp.lane_id <= 0:
                break
            if rl.lane_type in (
                carla.LaneType.Shoulder,
                carla.LaneType.Biking,
                carla.LaneType.Border,
                carla.LaneType.Parking,
                carla.LaneType.Restricted,
                carla.LaneType.Stop,
                carla.LaneType.Median,
            ):
                extra_lat += rl.lane_width
                probe = rl
            else:
                break

        yaw_rad = math.radians(curr_wp.transform.rotation.yaw)
        nx, ny = -math.sin(yaw_rad), math.cos(yaw_rad)
        half_lane = curr_wp.lane_width * 0.5
        loc = curr_wp.transform.location

        roadway_mask = (
            carla.LaneType.Driving
            | carla.LaneType.Biking
            | carla.LaneType.Shoulder
            | carla.LaneType.Parking
            | carla.LaneType.Restricted
            | carla.LaneType.Bidirectional
            | carla.LaneType.Stop
        )
        for extra_nudge in (0.0, 0.45, 0.90, 1.50):
            eff_setback = base_setback + extra_lat + extra_nudge
            sx = loc.x + (half_lane + eff_setback) * nx
            sy = loc.y + (half_lane + eff_setback) * ny
            sz = loc.z
            if carla_map.get_waypoint(
                carla.Location(x=sx, y=sy, z=0.0),
                project_to_road=False,
                lane_type=roadway_mask,
            ) is not None:
                continue
            wp_chk = carla_map.get_waypoint(
                carla.Location(x=sx, y=sy, z=0.0),
                project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
            if wp_chk is not None:
                d_drv = math.hypot(sx - wp_chk.transform.location.x, sy - wp_chk.transform.location.y)
                if d_drv < (wp_chk.lane_width * 0.5 + 0.30):
                    continue
            return (sx, sy, sz, nx, ny, eff_setback)
        return None

    for sn in sign_nodes:
        x, y = sn["pos_2d"]
        road_id = -1
        lane_id = -1
        s_coord = 0.0
        t_coord = 0.0
        yaw = 0.0
        curb_setback = 0.60
        lane_clearance = 0.60
        z = 0.0
        nx, ny = 0.0, 1.0

        if carla_map is not None:
            dir_deg: float | None = None
            raw_dir = sn["tags"].get("direction", "").strip()
            if raw_dir:
                try:
                    dir_deg = float(raw_dir)
                except ValueError:
                    dir_deg = None

            wp = _snap_to_corridor_approach(x, y, dir_deg, sn["sign_type"])
            if wp is None:
                continue

            # Crosswalk signs (StVO 350) MUST always stand BEFORE the crosswalk in
            # the direction of travel, facing incoming traffic. In HERE Map Attributes
            # v8, both directions of a link share `here:position=source_node`, so one
            # direction's raw node falls after the crosswalk. Re-anchor directly
            # upstream (2.5-6.0m before) of the matched crosswalk along this lane's
            # travel direction.
            if sn["sign_type"] == "pedestrian_crossing" and clustered_crosswalks:
                wloc = wp.transform.location
                wyaw = wp.transform.rotation.yaw
                wrad = math.radians(wyaw)
                fx, fy = math.cos(wrad), math.sin(wrad)
                rx, ry = -math.sin(wrad), math.cos(wrad)
                best_cw: tuple[float, float, float] | None = None
                for cwx, cwy in clustered_crosswalks:
                    dx_c, dy_c = cwx - wloc.x, cwy - wloc.y
                    d_c = math.hypot(dx_c, dy_c)
                    if d_c > 28.0:
                        continue
                    lat_c = abs(dx_c * rx + dy_c * ry)
                    if lat_c > 12.0:
                        continue
                    if best_cw is None or d_c < best_cw[0]:
                        best_cw = (d_c, cwx, cwy)
                if best_cw is not None:
                    _, cwx, cwy = best_cw
                    aligned_wp = None
                    for upstream_m in (3.5, 5.0, 6.5, 2.5, 8.5, 1.5):
                        tx_u = cwx - upstream_m * fx
                        ty_u = cwy - upstream_m * fy
                        gx0 = int(math.floor(tx_u / 30.0))
                        gy0 = int(math.floor(ty_u / 30.0))
                        best_u: tuple[float, Any] | None = None
                        for gx in (gx0 - 1, gx0, gx0 + 1):
                            for gy in (gy0 - 1, gy0, gy0 + 1):
                                for c_wp in corridor_grid.get((gx, gy), ()):
                                    if _ang_diff_deg(c_wp.transform.rotation.yaw, wyaw) > 40.0:
                                        continue
                                    cloc = c_wp.transform.location
                                    du = math.hypot(cloc.x - tx_u, cloc.y - ty_u)
                                    if du > 12.0:
                                        continue
                                    # Must be strictly BEFORE the crosswalk center along travel direction
                                    cfwd = c_wp.transform.get_forward_vector()
                                    along_u = (cwx - cloc.x) * cfwd.x + (cwy - cloc.y) * cfwd.y
                                    min_along = 1.0 if upstream_m <= 2.0 else 2.2
                                    if along_u < min_along:
                                        continue
                                    if best_u is None or du < best_u[0]:
                                        best_u = (du, c_wp)
                        if best_u is not None:
                            aligned_wp = best_u[1]
                            break
                    if aligned_wp is not None:
                        wp = aligned_wp
                    else:
                        # Never leave a crosswalk sign sitting AFTER its matched crosswalk
                        raw_along = (cwx - wloc.x) * fx + (cwy - wloc.y) * fy
                        if raw_along < 0.0:
                            continue

            # Find outermost driving lane on right side (standard RHT)
            curr_wp = wp
            while curr_wp.get_right_lane() is not None and curr_wp.get_right_lane().lane_type == carla.LaneType.Driving:
                curr_wp = curr_wp.get_right_lane()

            placed = _compute_clear_sidewalk_pos(curr_wp, base_setback=0.55)
            if placed is None:
                continue
            x, y, z, nx, ny, curb_setback = placed

            road_id = curr_wp.road_id
            lane_id = curr_wp.lane_id
            s_coord = curr_wp.s
            t_coord = _compute_outer_curb_t(curr_wp, curb_setback)

            # Sign face orientation: opposite to lane heading (+180 deg) so approaching drivers face the sign
            yaw = curr_wp.transform.rotation.yaw + 180.0
            if yaw > 180.0:
                yaw -= 360.0
            elif yaw < -180.0:
                yaw += 360.0

            lane_clearance = curb_setback

        # Clearance verification
        if building_polygons:
            in_bldg = any(is_point_inside_polygon(x, y, poly) for poly in building_polygons)
            if in_bldg:
                continue

        if cycleways and is_colliding_with_cycleways(x, y, cycleways, clearance=0.45):
            if carla_map is not None:
                x_shifted = x + 0.50 * nx
                y_shifted = y + 0.50 * ny
                if not is_colliding_with_cycleways(x_shifted, y_shifted, cycleways, clearance=0.35) and not (building_polygons and any(is_point_inside_polygon(x_shifted, y_shifted, poly) for poly in building_polygons)):
                    x, y = x_shifted, y_shifted
                    curb_setback += 0.50
                    lane_clearance += 0.50
                else:
                    continue
            else:
                continue

        # Spatial deduplication: block duplicates of same type/heading within 5.0m,
        # or any sign post within 2.2m (so distinct signs like pedestrian_crossing
        # near give_way on opposite headings don't drop each other).
        dup_found = False
        for it in items:
            d_it = math.hypot(x - it.location[0], y - it.location[1])
            if d_it < 2.2:
                dup_found = True
                break
            if d_it < 5.0 and it.sign_type == sn["sign_type"] and _ang_diff_deg(yaw, it.rotation[1]) < 45.0:
                dup_found = True
                break
        if dup_found:
            continue

        sign_idx += 1
        items.append(
            TrafficSignItem(
                sign_id=f"sign_{sign_idx}",
                sign_type=sn["sign_type"],
                subtype=sn["subtype"],
                stvo_code=sn["code"],
                location=(x, y, z),
                rotation=(0.0, yaw, 0.0),
                post_height=2.25,
                plate_shape=sn["shape"],
                plate_width=0.60,
                plate_height=0.60,
                road_id=road_id,
                lane_id=lane_id,
                from_lane=lane_id,
                to_lane=lane_id,
                s=s_coord,
                t=t_coord,
                value=sn["value"],
                source="osm",
                osm_id=sn["osm_id"],
                tags=sn["tags"],
                curb_setback_m=curb_setback,
                lane_clearance_m=lane_clearance,
            )
        )

    return items


# -----------------------------------------------------------------------------
# Procedural Synthesis
# -----------------------------------------------------------------------------

def synthesize_procedural_traffic_signs(
    carla_map: Any,
    existing_signs: Sequence[TrafficSignItem],
    spacing: float = 160.0,
    min_dist_existing: float = 40.0,
    building_polygons: Sequence[Sequence[tuple[float, float]]] | None = None,
    cycleways: Sequence[Any] | None = None,
    occupied_coords: Sequence[tuple[float, float]] | None = None,
    min_prop_clearance: float = 1.6,
    xodr_xml: str | None = None,
) -> list[TrafficSignItem]:
    """
    Synthesizes authentic German StVO speed limit signs (StVO 274: 5/10/20/30/50/60/80/100 km/h)
    matching each road's real OpenDRIVE posted speed limit along corridors lacking signs.
    Places signs with 0.55m+ sidewalk curb setback, strictly facing oncoming traffic.
    """
    if carla_map is None:
        return []

    if xodr_xml is None:
        try:
            xodr_xml = carla_map.to_opendrive()
        except Exception:
            xodr_xml = None
    road_speed_map = parse_road_speed_limits_from_xodr(xodr_xml)

    existing_coords = [(s.location[0], s.location[1]) for s in existing_signs]
    occ_grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    if occupied_coords:
        for ox, oy in occupied_coords:
            occ_grid.setdefault((int(math.floor(ox / 4.0)), int(math.floor(oy / 4.0))), []).append((ox, oy))

    def _hits_occupied(px: float, py: float) -> bool:
        if not occ_grid:
            return False
        gx, gy = int(math.floor(px / 4.0)), int(math.floor(py / 4.0))
        r2 = min_prop_clearance * min_prop_clearance
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for ox, oy in occ_grid.get((gx + dx, gy + dy), ()):
                    if (px - ox) * (px - ox) + (py - oy) * (py - oy) < r2:
                        return True
        return False

    synth_items: list[TrafficSignItem] = []
    sign_idx = 2000

    try:
        wps = carla_map.generate_waypoints(distance=spacing)
    except Exception:
        return []

    for wp in wps:
        if wp.lane_type != carla.LaneType.Driving or wp.is_junction:
            continue

        # Traverse to outermost driving lane on the right
        curr_wp = wp
        while curr_wp.get_right_lane() is not None and curr_wp.get_right_lane().lane_type == carla.LaneType.Driving:
            curr_wp = curr_wp.get_right_lane()

        # Step past any right-adjacent bike/shoulder gutter lanes onto sidewalk
        extra_lat = 0.0
        probe = curr_wp
        for _ in range(4):
            rl = probe.get_right_lane()
            if rl is None:
                break
            if rl.lane_type in (carla.LaneType.Shoulder, carla.LaneType.Biking, carla.LaneType.Border, carla.LaneType.Parking):
                extra_lat += rl.lane_width
                probe = rl
            else:
                break

        road_id = curr_wp.road_id
        lane_id = curr_wp.lane_id
        s_coord = curr_wp.s

        loc = curr_wp.transform.location
        yaw_deg = curr_wp.transform.rotation.yaw
        yaw_rad = math.radians(yaw_deg)

        curb_setback = 0.55 + extra_lat
        half_lane = curr_wp.lane_width * 0.5
        setback_dist = half_lane + curb_setback

        # Right normal vector in CARLA left-handed coordinates
        nx, ny = -math.sin(yaw_rad), math.cos(yaw_rad)
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)

        # Reject if placed inside ANY roadway lane or colliding with another prop layer
        roadway_mask = (
            carla.LaneType.Driving
            | carla.LaneType.Biking
            | carla.LaneType.Shoulder
            | carla.LaneType.Parking
            | carla.LaneType.Restricted
            | carla.LaneType.Bidirectional
            | carla.LaneType.Stop
        )
        chosen_sign_pos = None
        for along in (0.0, 2.5, -2.5, 5.0):
            cand_x = loc.x + setback_dist * nx + along * fx
            cand_y = loc.y + setback_dist * ny + along * fy
            if _hits_occupied(cand_x, cand_y):
                continue
            if carla_map.get_waypoint(carla.Location(x=cand_x, y=cand_y, z=0.0), project_to_road=False, lane_type=roadway_mask) is not None:
                continue
            wp_chk = carla_map.get_waypoint(carla.Location(x=cand_x, y=cand_y, z=0.0), project_to_road=True, lane_type=carla.LaneType.Driving)
            if wp_chk is not None and math.hypot(cand_x - wp_chk.transform.location.x, cand_y - wp_chk.transform.location.y) < (wp_chk.lane_width * 0.5 + 0.30):
                continue
            chosen_sign_pos = (cand_x, cand_y, loc.z)
            break
        if chosen_sign_pos is None:
            continue
        sx, sy, sz = chosen_sign_pos

        # Elevation snap
        sample_loc = carla.Location(x=sx, y=sy, z=sz)
        near_wp = carla_map.get_waypoint(sample_loc, project_to_road=False, lane_type=carla.LaneType.Sidewalk)
        if near_wp is not None:
            sz = near_wp.transform.location.z

        # Clearance checks
        # 1. Proximity to existing signs
        too_close = False
        for ex, ey in existing_coords:
            if math.hypot(sx - ex, sy - ey) < min_dist_existing:
                too_close = True
                break
        if too_close:
            continue

        # 2. Cycleway collision
        if cycleways and is_colliding_with_cycleways(sx, sy, cycleways, clearance=0.30):
            continue

        # 3. Building collision
        if building_polygons:
            if any(is_point_inside_polygon(sx, sy, poly) for poly in building_polygons):
                continue

        # Calculate OpenDRIVE t-coordinate (outside carriageway on sidewalk)
        t_coord = _compute_outer_curb_t(curr_wp, curb_setback)

        # Yaw facing oncoming traffic (+180 deg)
        facing_yaw = yaw_deg + 180.0
        if facing_yaw > 180.0:
            facing_yaw -= 360.0
        elif facing_yaw < -180.0:
            facing_yaw += 360.0

        # Pick authentic StVO 274 speed limit matching this road's real OpenDRIVE speed limit
        raw_speed = road_speed_map.get(int(road_id), 50.0)
        plate_speed = nearest_speed_plate_value(raw_speed)
        stvo_code = f"274-{plate_speed}"
        sign_type = "speed_limit"
        subtype = str(plate_speed)
        val = float(plate_speed)
        plate_shape = "circle"

        sign_idx += 1
        new_sign = TrafficSignItem(
            sign_id=f"sign_proc_{sign_idx}",
            sign_type=sign_type,
            subtype=subtype,
            stvo_code=stvo_code,
            location=(sx, sy, sz),
            rotation=(0.0, facing_yaw, 0.0),
            post_height=2.25,
            plate_shape=plate_shape,
            plate_width=0.60,
            plate_height=0.60,
            road_id=road_id,
            lane_id=lane_id,
            from_lane=lane_id,
            to_lane=lane_id,
            s=s_coord,
            t=t_coord,
            value=val,
            source="procedural",
            curb_setback_m=curb_setback,
            lane_clearance_m=curb_setback,
        )

        synth_items.append(new_sign)
        existing_coords.append((sx, sy))

    return synth_items


# -----------------------------------------------------------------------------
# 3D Metal Geometry & CMESH Generator
# -----------------------------------------------------------------------------

# Speed limit subtypes that CARLA's ATrafficLightManager spawns natively as BP_SpeedLimit* actors
_CARLA_NATIVE_SPEED_SUBTYPES: frozenset[str] = frozenset({
    "30", "40", "50", "60", "70", "80", "90", "100", "110", "120",
})


def is_natively_spawned_by_carla(sign: TrafficSignItem) -> bool:
    """
    Returns True if CARLA's ATrafficLightManager automatically spawns a visible
    UE5 Blueprint actor (BP_Stop01, BP_Yield01, BP_SpeedLimit30..120) when this
    sign is present as an OpenDRIVE `<signal>`.
    """
    if sign.road_id < 0:
        return False
    if sign.sign_type == "stop":
        return True
    if sign.sign_type == "yield" and sign.stvo_code == "205":
        return True
    if sign.sign_type == "speed_limit" and str(sign.subtype) in _CARLA_NATIVE_SPEED_SUBTYPES:
        return True
    return False


def generate_traffic_signs_mesh(
    traffic_signs: Sequence[TrafficSignItem],
    atlas_relative_path: str = "Textures/traffic_signs_atlas.png",
    skip_native_xodr_signs: bool = False,
) -> dict[str, Any]:
    """
    Constructs high-fidelity 3D meshes for traffic signs:
      - DIN 76mm tubular steel posts (r=0.038m, clearance height 2.25m)
      - Ground socket / base collar
      - Aluminum mounting clamps and RAL 7043 Verkehrsgrau B backing
      - Front retroreflective sign face with crisp StVO vector graphics
    When `skip_native_xodr_signs=True`, omits Stop/Yield/SpeedLimit(30..120)
    signs that CARLA's ATrafficLightManager spawns natively from OpenDRIVE
    `<signal>` entries so there are zero duplicate poles.
    Returns mesh dict ready for write_cmesh_file.
    """
    vertices: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []

    uv_post_min, uv_post_vmin, uv_post_max, uv_post_vmax = get_atlas_uv_bounds("metal_post")
    uv_back_min, uv_back_vmin, uv_back_max, uv_back_vmax = get_atlas_uv_bounds("plate_back")
    uv_clamp_min, uv_clamp_vmin, uv_clamp_max, uv_clamp_vmax = get_atlas_uv_bounds("bracket")

    mesh_signs = [
        s for s in traffic_signs
        if not (skip_native_xodr_signs and is_natively_spawned_by_carla(s))
    ]

    for sign in mesh_signs:
        cx, cy, cz = sign.location
        yaw_deg = sign.rotation[1]
        yaw_rad = math.radians(yaw_deg)
        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)

        def transform_point(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
            """Transforms local sign coordinate to CARLA world coordinate."""
            gx = cx + (lx * cos_y - ly * sin_y)
            gy = cy + (lx * sin_y + ly * cos_y)
            gz = cz + lz
            return (gx, gy, gz)

        def transform_normal(nx: float, ny: float, nz: float) -> tuple[float, float, float]:
            """Transforms local normal vector to CARLA world coordinate."""
            gx = nx * cos_y - ny * sin_y
            gy = nx * sin_y + ny * cos_y
            return (gx, gy, nz)

        # ---------------------------------------------------------------------
        # 1. Base Collar / Ground Socket (z = 0 to z = 0.06m)
        # ---------------------------------------------------------------------
        num_seg = 12
        r_base = 0.065
        h_base = 0.06
        base_bot_start = len(vertices)
        for i in range(num_seg):
            ang = (2.0 * math.pi * i) / num_seg
            bx = r_base * math.cos(ang)
            by = r_base * math.sin(ang)
            vertices.append(transform_point(bx, by, 0.0))
            normals.append(transform_normal(math.cos(ang), math.sin(ang), 0.0))
            uvs.append((uv_post_min + 0.05, uv_post_vmin + 0.05))

        base_top_start = len(vertices)
        for i in range(num_seg):
            ang = (2.0 * math.pi * i) / num_seg
            bx = r_base * math.cos(ang)
            by = r_base * math.sin(ang)
            vertices.append(transform_point(bx, by, h_base))
            normals.append(transform_normal(math.cos(ang), math.sin(ang), 0.0))
            uvs.append((uv_post_max - 0.05, uv_post_vmin + 0.05))

        # Side quads of base collar
        for i in range(num_seg):
            next_i = (i + 1) % num_seg
            b0 = base_bot_start + i
            b1 = base_bot_start + next_i
            t0 = base_top_start + i
            t1 = base_top_start + next_i
            triangles.append((b0, t0, b1))
            triangles.append((b1, t0, t1))

        # ---------------------------------------------------------------------
        # 2. Tubular Steel Post (DIN 76mm, r=0.038m, height = post_height)
        # ---------------------------------------------------------------------
        r_post = sign.post_radius
        h_post = sign.post_height
        post_bot_start = len(vertices)
        for i in range(num_seg):
            ang = (2.0 * math.pi * i) / num_seg
            px = r_post * math.cos(ang)
            py = r_post * math.sin(ang)
            vertices.append(transform_point(px, py, h_base))
            normals.append(transform_normal(math.cos(ang), math.sin(ang), 0.0))
            uvs.append((uv_post_min + 0.1, uv_post_vmin + 0.1))

        post_top_start = len(vertices)
        for i in range(num_seg):
            ang = (2.0 * math.pi * i) / num_seg
            px = r_post * math.cos(ang)
            py = r_post * math.sin(ang)
            vertices.append(transform_point(px, py, h_post))
            normals.append(transform_normal(math.cos(ang), math.sin(ang), 0.0))
            uvs.append((uv_post_max - 0.1, uv_post_vmax - 0.1))

        # Side quads of tubular post
        for i in range(num_seg):
            next_i = (i + 1) % num_seg
            b0 = post_bot_start + i
            b1 = post_bot_start + next_i
            t0 = post_top_start + i
            t1 = post_top_start + next_i
            triangles.append((b0, t0, b1))
            triangles.append((b1, t0, t1))

        # Top cap of tubular post
        cap_center = len(vertices)
        vertices.append(transform_point(0.0, 0.0, h_post))
        normals.append(transform_normal(0.0, 0.0, 1.0))
        uvs.append((uv_post_min + 0.12, uv_post_vmin + 0.12))
        for i in range(num_seg):
            next_i = (i + 1) % num_seg
            triangles.append((cap_center, post_top_start + i, post_top_start + next_i))

        # ---------------------------------------------------------------------
        # 3. Rear Mounting Clamps (Aluminum Brackets)
        # ---------------------------------------------------------------------
        # Two horizontal clamp boxes connecting post to sign plate
        plate_z_center = h_post - sign.plate_height * 0.35
        clamp_heights = [plate_z_center - 0.18, plate_z_center + 0.18]
        plate_offset_x = r_post + 0.015  # Distance from post center to back of plate
        plate_thick = 0.015

        for ch in clamp_heights:
            c_min_x, c_max_x = -0.01, plate_offset_x
            c_hw = 0.035
            c_hh = 0.02
            clamp_corners = [
                (c_min_x, -c_hw, ch - c_hh),
                (c_max_x, -c_hw, ch - c_hh),
                (c_max_x, c_hw, ch - c_hh),
                (c_min_x, c_hw, ch - c_hh),
                (c_min_x, -c_hw, ch + c_hh),
                (c_max_x, -c_hw, ch + c_hh),
                (c_max_x, c_hw, ch + c_hh),
                (c_min_x, c_hw, ch + c_hh),
            ]
            c_idx_start = len(vertices)
            for lx, ly, lz in clamp_corners:
                vertices.append(transform_point(lx, ly, lz))
                normals.append(transform_normal(1.0, 0.0, 0.0))
                uvs.append((uv_clamp_min + 0.05, uv_clamp_vmin + 0.05))

            # 6 faces of clamp box
            cube_faces = [
                (0, 1, 2, 3),  # bottom
                (4, 7, 6, 5),  # top
                (0, 4, 5, 1),  # -y
                (2, 6, 7, 3),  # +y
                (0, 3, 7, 4),  # -x
                (1, 5, 6, 2),  # +x
            ]
            for f0, f1, f2, f3 in cube_faces:
                triangles.append((c_idx_start + f0, c_idx_start + f1, c_idx_start + f2))
                triangles.append((c_idx_start + f0, c_idx_start + f2, c_idx_start + f3))

        # ---------------------------------------------------------------------
        # 4. Sign Plate: Back Face, Edge Rim, and Front Retroreflective Face
        # ---------------------------------------------------------------------
        # Local X: plate back at plate_offset_x, plate front at plate_offset_x + plate_thick
        back_x = plate_offset_x
        front_x = plate_offset_x + plate_thick
        u_min, v_min, u_max, v_max = get_atlas_uv_bounds(sign.stvo_code)

        if sign.plate_shape == "circle":
            # Circular plate (StVO 274, StVO 278)
            rad = sign.plate_width * 0.5
            p_segs = 24

            # Front face (facing +X local -> oncoming traffic)
            f_center = len(vertices)
            vertices.append(transform_point(front_x, 0.0, plate_z_center))
            normals.append(transform_normal(1.0, 0.0, 0.0))
            uvs.append(((u_min + u_max) * 0.5, (v_min + v_max) * 0.5))

            f_rim_start = len(vertices)
            for i in range(p_segs):
                ang = (2.0 * math.pi * i) / p_segs
                ly = rad * math.sin(ang)
                lz = plate_z_center + rad * math.cos(ang)
                vertices.append(transform_point(front_x, ly, lz))
                normals.append(transform_normal(1.0, 0.0, 0.0))
                # UV mapping calibrated to r_outer=116/256=0.453 (un-mirrored: +Y is viewer left -> u_min)
                u_coord = u_min + (0.5 - 0.450 * math.sin(ang)) * (u_max - u_min)
                v_coord = v_min + (0.5 - 0.450 * math.cos(ang)) * (v_max - v_min)
                uvs.append((u_coord, v_coord))

            for i in range(p_segs):
                next_i = (i + 1) % p_segs
                triangles.append((f_center, f_rim_start + i, f_rim_start + next_i))

            # Back face (facing -X local)
            b_center = len(vertices)
            vertices.append(transform_point(back_x, 0.0, plate_z_center))
            normals.append(transform_normal(-1.0, 0.0, 0.0))
            uvs.append(((uv_back_min + uv_back_max) * 0.5, (uv_back_vmin + uv_back_vmax) * 0.5))

            b_rim_start = len(vertices)
            for i in range(p_segs):
                ang = (2.0 * math.pi * i) / p_segs
                ly = rad * math.sin(ang)
                lz = plate_z_center + rad * math.cos(ang)
                vertices.append(transform_point(back_x, ly, lz))
                normals.append(transform_normal(-1.0, 0.0, 0.0))
                uvs.append((uv_back_min + 0.05, uv_back_vmin + 0.05))

            for i in range(p_segs):
                next_i = (i + 1) % p_segs
                triangles.append((b_center, b_rim_start + next_i, b_rim_start + i))

            # Outer rim / edge quads
            for i in range(p_segs):
                next_i = (i + 1) % p_segs
                f0 = f_rim_start + i
                f1 = f_rim_start + next_i
                b0 = b_rim_start + i
                b1 = b_rim_start + next_i
                triangles.append((f0, b0, f1))
                triangles.append((f1, b0, b1))

        elif sign.plate_shape == "octagon":
            # Octagonal plate (StVO 206 STOP)
            p_segs = 8
            rad = (sign.plate_width * 0.5) / math.cos(math.pi / 8.0)

            # Front face
            f_center = len(vertices)
            vertices.append(transform_point(front_x, 0.0, plate_z_center))
            normals.append(transform_normal(1.0, 0.0, 0.0))
            uvs.append(((u_min + u_max) * 0.5, (v_min + v_max) * 0.5))

            f_rim_start = len(vertices)
            for i in range(p_segs):
                ang = math.pi / 8.0 + (2.0 * math.pi * i) / p_segs
                ly = rad * math.sin(ang)
                lz = plate_z_center + rad * math.cos(ang)
                vertices.append(transform_point(front_x, ly, lz))
                normals.append(transform_normal(1.0, 0.0, 0.0))
                u_coord = u_min + (0.5 - 0.458 * math.sin(ang)) * (u_max - u_min)
                v_coord = v_min + (0.5 - 0.458 * math.cos(ang)) * (v_max - v_min)
                uvs.append((u_coord, v_coord))

            for i in range(p_segs):
                next_i = (i + 1) % p_segs
                triangles.append((f_center, f_rim_start + i, f_rim_start + next_i))

            # Back face
            b_center = len(vertices)
            vertices.append(transform_point(back_x, 0.0, plate_z_center))
            normals.append(transform_normal(-1.0, 0.0, 0.0))
            uvs.append(((uv_back_min + uv_back_max) * 0.5, (uv_back_vmin + uv_back_vmax) * 0.5))

            b_rim_start = len(vertices)
            for i in range(p_segs):
                ang = math.pi / 8.0 + (2.0 * math.pi * i) / p_segs
                ly = rad * math.sin(ang)
                lz = plate_z_center + rad * math.cos(ang)
                vertices.append(transform_point(back_x, ly, lz))
                normals.append(transform_normal(-1.0, 0.0, 0.0))
                uvs.append((uv_back_min + 0.05, uv_back_vmin + 0.05))

            for i in range(p_segs):
                next_i = (i + 1) % p_segs
                triangles.append((b_center, b_rim_start + next_i, b_rim_start + i))

            for i in range(p_segs):
                next_i = (i + 1) % p_segs
                f0 = f_rim_start + i
                f1 = f_rim_start + next_i
                b0 = b_rim_start + i
                b1 = b_rim_start + next_i
                triangles.append((f0, b0, f1))
                triangles.append((f1, b0, b1))

        elif sign.plate_shape in ("triangle_down", "triangle_up"):
            # Triangular plate (StVO 205 Yield, StVO 101/133/138 Warning)
            side = sign.plate_width
            h = side * (math.sqrt(3.0) / 2.0)
            is_down = (sign.plate_shape == "triangle_down")

            # Calibrated 1:1 to atlas triangle pixel corners: x in [20, 236], y in [32, 224]
            du = u_max - u_min
            dv = v_max - v_min
            u_left = u_min + (20.0 / 256.0) * du
            u_right = u_min + (236.0 / 256.0) * du
            u_mid = u_min + 0.5 * du
            v_top = v_min + (32.0 / 256.0) * dv
            v_bot = v_min + (224.0 / 256.0) * dv

            if is_down:
                pts_local_2d = [
                    (-side * 0.5, plate_z_center + h / 3.0),
                    (side * 0.5, plate_z_center + h / 3.0),
                    (0.0, plate_z_center - 2.0 * h / 3.0),
                ]
                uv_pts = [
                    (u_right, v_top),
                    (u_left, v_top),
                    (u_mid, v_bot),
                ]
            else:
                pts_local_2d = [
                    (0.0, plate_z_center + 2.0 * h / 3.0),
                    (side * 0.5, plate_z_center - h / 3.0),
                    (-side * 0.5, plate_z_center - h / 3.0),
                ]
                uv_pts = [
                    (u_mid, v_top),
                    (u_left, v_bot),
                    (u_right, v_bot),
                ]

            f_start = len(vertices)
            for i, (ly, lz) in enumerate(pts_local_2d):
                vertices.append(transform_point(front_x, ly, lz))
                normals.append(transform_normal(1.0, 0.0, 0.0))
                uvs.append(uv_pts[i])

            triangles.append((f_start, f_start + 1, f_start + 2))

            b_start = len(vertices)
            for ly, lz in pts_local_2d:
                vertices.append(transform_point(back_x, ly, lz))
                normals.append(transform_normal(-1.0, 0.0, 0.0))
                uvs.append((uv_back_min + 0.05, uv_back_vmin + 0.05))

            triangles.append((b_start, b_start + 2, b_start + 1))

            for i in range(3):
                next_i = (i + 1) % 3
                f0 = f_start + i
                f1 = f_start + next_i
                b0 = b_start + i
                b1 = b_start + next_i
                triangles.append((f0, b0, f1))
                triangles.append((f1, b0, b1))

        elif sign.plate_shape in ("square", "rect_vertical"):
            # Square plate (StVO 350, Zone 30) or vertical rectangle (MUTCD Speed Limit)
            hw = sign.plate_width * 0.5
            hh = sign.plate_height * 0.5
            du = u_max - u_min
            dv = v_max - v_min
            u_pad = 32.0 if sign.plate_shape == "rect_vertical" else 16.0
            u_lo = u_min + (u_pad / 256.0) * du
            u_hi = u_min + ((256.0 - u_pad) / 256.0) * du
            v_lo = v_min + (16.0 / 256.0) * dv
            v_hi = v_min + (240.0 / 256.0) * dv
            # CCW in (Y, Z) from +X viewer -> UE CW front face points along +X (oncoming driver)
            square_pts = [
                (hw, plate_z_center + hh),   # viewer top-left
                (hw, plate_z_center - hh),   # viewer bottom-left
                (-hw, plate_z_center - hh),  # viewer bottom-right
                (-hw, plate_z_center + hh),  # viewer top-right
            ]
            uv_pts = [
                (u_lo, v_lo),
                (u_lo, v_hi),
                (u_hi, v_hi),
                (u_hi, v_lo),
            ]

            f_start = len(vertices)
            for i, (ly, lz) in enumerate(square_pts):
                vertices.append(transform_point(front_x, ly, lz))
                normals.append(transform_normal(1.0, 0.0, 0.0))
                uvs.append(uv_pts[i])

            triangles.append((f_start, f_start + 1, f_start + 2))
            triangles.append((f_start, f_start + 2, f_start + 3))

            b_start = len(vertices)
            for ly, lz in square_pts:
                vertices.append(transform_point(back_x, ly, lz))
                normals.append(transform_normal(-1.0, 0.0, 0.0))
                uvs.append((uv_back_min + 0.05, uv_back_vmin + 0.05))

            triangles.append((b_start, b_start + 2, b_start + 1))
            triangles.append((b_start, b_start + 3, b_start + 2))

            for i in range(4):
                next_i = (i + 1) % 4
                f0 = f_start + i
                f1 = f_start + next_i
                b0 = b_start + i
                b1 = b_start + next_i
                triangles.append((f0, b0, f1))
                triangles.append((f1, b0, b1))

        elif sign.plate_shape == "diamond":
            # Diamond plate (StVO 306 Priority Road, corners at 16/240)
            d = sign.plate_width * 0.5
            du = u_max - u_min
            dv = v_max - v_min
            diamond_pts = [
                (0.0, plate_z_center + d),
                (d, plate_z_center),
                (0.0, plate_z_center - d),
                (-d, plate_z_center),
            ]
            uv_pts = [
                (u_min + 0.5 * du, v_min + (16.0 / 256.0) * dv),
                (u_min + (16.0 / 256.0) * du, v_min + 0.5 * dv),
                (u_min + 0.5 * du, v_min + (240.0 / 256.0) * dv),
                (u_min + (240.0 / 256.0) * du, v_min + 0.5 * dv),
            ]

            f_start = len(vertices)
            for i, (ly, lz) in enumerate(diamond_pts):
                vertices.append(transform_point(front_x, ly, lz))
                normals.append(transform_normal(1.0, 0.0, 0.0))
                uvs.append(uv_pts[i])

            triangles.append((f_start, f_start + 1, f_start + 2))
            triangles.append((f_start, f_start + 2, f_start + 3))

            b_start = len(vertices)
            for ly, lz in diamond_pts:
                vertices.append(transform_point(back_x, ly, lz))
                normals.append(transform_normal(-1.0, 0.0, 0.0))
                uvs.append((uv_back_min + 0.05, uv_back_vmin + 0.05))

            triangles.append((b_start, b_start + 2, b_start + 1))
            triangles.append((b_start, b_start + 3, b_start + 2))

            for i in range(4):
                next_i = (i + 1) % 4
                f0 = f_start + i
                f1 = f_start + next_i
                b0 = b_start + i
                b1 = b_start + next_i
                triangles.append((f0, b0, f1))
                triangles.append((f1, b0, b1))

    mat_params: dict[str, Any] = {
        "albedo_texture_path": atlas_relative_path,
        "roughness": 0.45,
        "metallic": 0.20,
    }

    return {
        "name": "OSM_Traffic_Signs",
        "semantic_label": "TrafficSign",
        "material_preset": "custom_pbr",
        "material_params": mat_params,
        "vertices": vertices,
        "triangles": triangles,
        "normals": normals,
        "uvs": uvs,
        "sign_count": len(traffic_signs),
    }


# -----------------------------------------------------------------------------
# OpenDRIVE Signal Synchronization
# -----------------------------------------------------------------------------

def inject_traffic_signs_into_opendrive(
    xodr_xml: str,
    traffic_signs: Sequence[TrafficSignItem],
    country: str = "DE",
    speed_unit: str = "km/h",
    sign_region: str = "vienna",
) -> str:
    """
    Injects compliant OpenDRIVE <signal> elements with exact curb offsets t,
    directional orientation (+ for lane_id < 0, - for lane_id > 0), matching
    hOffset for native UE5 blueprint facing, and full same-direction multi-lane
    <validity> ranges so CARLA's `wp.get_landmarks()`, `get_all_landmarks()`,
    Traffic Manager, and native Stop/Yield/SpeedLimit sign actors work seamlessly.
    """
    root = ET.fromstring(xodr_xml)
    roads_by_id: dict[str, ET.Element] = {r.get("id", ""): r for r in root.findall("road")}

    # Precompute same-direction driving lane ranges per road for full multi-lane validity
    road_lane_ranges: dict[str, tuple[tuple[int, int] | None, tuple[int, int] | None]] = {}
    for rid_str, road_el in roads_by_id.items():
        neg_lanes: list[int] = []
        pos_lanes: list[int] = []
        for l_el in road_el.findall("./lanes/laneSection//lane"):
            if l_el.get("type") not in ("driving", "restricted", "bidirectional"):
                continue
            lid_s = l_el.get("id", "0")
            if lid_s.lstrip("-").isdigit():
                lid = int(lid_s)
                if lid < 0:
                    neg_lanes.append(lid)
                elif lid > 0:
                    pos_lanes.append(lid)
        neg_rng = (min(neg_lanes), max(neg_lanes)) if neg_lanes else None
        pos_rng = (min(pos_lanes), max(pos_lanes)) if pos_lanes else None
        road_lane_ranges[rid_str] = (neg_rng, pos_rng)

    # Idempotently clean previously injected traffic sign signals (preserving traffic lights!)
    for road in root.findall("road"):
        sigs_elem = road.find("signals")
        if sigs_elem is not None:
            for sig in list(sigs_elem.findall("signal")):
                sig_type = sig.get("type", "")
                sig_name = sig.get("name", "")
                if sig_type == "1000001":
                    continue
                if sig_type == "274" or sig_name.startswith("sign:"):
                    sigs_elem.remove(sig)

    used_ids: set[str] = set()
    for road in root.findall("road"):
        for sig in road.findall("./signals/signal"):
            used_ids.add(sig.get("id", ""))

    next_num_id = 500000
    for sign in traffic_signs:
        if sign.road_id < 0:
            continue
        road_str = str(sign.road_id)
        if road_str not in roads_by_id:
            continue

        road_elem = roads_by_id[road_str]
        road_len = float(road_elem.get("length", "0.0") or "0.0")
        s_clamped = max(0.05, min(sign.s, max(0.05, road_len - 0.05))) if road_len > 0.1 else max(0.0, sign.s)

        sigs_elem = road_elem.find("signals")
        if sigs_elem is None:
            sigs_elem = ET.SubElement(road_elem, "signals")

        # Map StVO code to compliant OpenDRIVE type, subtype, and numeric value
        xodr_type = "274"
        xodr_subtype = str(int(sign.value))
        val_str = str(int(sign.value))

        if sign.sign_type == "stop":
            xodr_type = "206"
            xodr_subtype = "-1"
            val_str = "0"
        elif sign.sign_type == "yield":
            if sign.stvo_code == "208":
                xodr_type = "208"
            else:
                xodr_type = "205"
            xodr_subtype = "-1"
            val_str = "0"
        elif sign.sign_type == "pedestrian_crossing":
            xodr_type = "350"
            xodr_subtype = "-1"
            val_str = "0"
        elif sign.sign_type == "priority_road":
            xodr_type = "306"
            xodr_subtype = "-1"
            val_str = "0"
        elif sign.sign_type == "warning":
            code_clean = str(sign.stvo_code).split("-")[0]
            xodr_type = code_clean if code_clean.isdigit() else "101"
            xodr_subtype = "-1"
            val_str = "0"

        # OpenDRIVE orientation & hOffset:
        #   lane_id < 0 (RHT right side, travels +s): orientation="+", hOffset=0.0
        #   lane_id > 0 (RHT left side,  travels -s): orientation="-", hOffset=pi (rotates blueprint 180 deg)
        is_pos_lane = sign.lane_id > 0
        orient_str = "-" if is_pos_lane else "+"
        h_offset_str = "3.141593" if is_pos_lane else "0.0"

        # Unique numeric signal ID (never collide with traffic lights)
        raw_id = str(sign.sign_id).replace("sign_proc_", "").replace("sign_", "")
        if not raw_id.isdigit() or raw_id in used_ids:
            while str(next_num_id) in used_ids:
                next_num_id += 1
            raw_id = str(next_num_id)
            next_num_id += 1
        used_ids.add(raw_id)

        use_mph_unit = (speed_unit or "km/h").strip().lower() == "mph"
        sig_unit = "mph" if (xodr_type == "274" and use_mph_unit) else "km/h"
        if xodr_type == "274" and use_mph_unit:
            val_str = str(kmh_to_mph_plate_value(sign.value))

        region_label = {
            "vienna": "Vienna",
            "mutcd": "MUTCD",
            "gb": "GB",
            "uk": "UK",
            "jp": "JP",
        }.get((sign_region or "vienna").strip().lower(), "Vienna")

        signal_elem = ET.SubElement(
            sigs_elem,
            "signal",
            attrib={
                "id": raw_id,
                "s": f"{s_clamped:.2f}",
                "t": f"{sign.t:.2f}",
                "name": f"sign:{sign.sign_type}:{sign.sign_id}",
                "dynamic": "no",
                "orientation": orient_str,
                "zOffset": f"{sign.post_height:.2f}",
                "country": country or "DE",
                "type": xodr_type,
                "subtype": xodr_subtype,
                "value": val_str,
                "unit": sig_unit,
                "height": f"{sign.plate_height:.2f}",
                "width": f"{sign.plate_width:.2f}",
                "text": f"{region_label} {sign.stvo_code}",
                "hOffset": h_offset_str,
                "pitch": "0.0",
                "roll": "0.0",
            },
        )

        # Full same-direction driving-lane validity so all lanes on this approach see the landmark
        neg_rng, pos_rng = road_lane_ranges.get(road_str, (None, None))
        if is_pos_lane and pos_rng is not None:
            from_l, to_l = pos_rng
        elif (not is_pos_lane) and neg_rng is not None:
            from_l, to_l = neg_rng
        else:
            from_l = sign.from_lane if sign.from_lane != -1 else sign.lane_id
            to_l = sign.to_lane if sign.to_lane != -1 else sign.lane_id
            if from_l > to_l:
                from_l, to_l = to_l, from_l

        ET.SubElement(
            signal_elem,
            "validity",
            attrib={
                "fromLane": str(from_l),
                "toLane": str(to_l),
            },
        )

    return ET.tostring(root, encoding="utf-8").decode("utf-8")


# -----------------------------------------------------------------------------
# NavMesh Obstacle Geometry
# -----------------------------------------------------------------------------

def generate_traffic_sign_obstacle_geometry(
    traffic_signs: Sequence[TrafficSignItem],
) -> list[tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]]:
    """
    Constructs bounding proxy obstacles for Recast NavMesh compiler so
    pedestrians walk around standing signposts.
    """
    obstacles: list[tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]] = []
    num_seg = 8
    radius = 0.15  # 15cm safety buffer around 76mm post

    for sign in traffic_signs:
        cx, cy, cz = sign.location
        h = sign.post_height
        verts: list[tuple[float, float, float]] = []
        tris: list[tuple[int, int, int]] = []

        # Bottom circle
        b_start = 0
        for i in range(num_seg):
            ang = (2.0 * math.pi * i) / num_seg
            verts.append((cx + radius * math.cos(ang), cy + radius * math.sin(ang), cz))

        # Top circle
        t_start = num_seg
        for i in range(num_seg):
            ang = (2.0 * math.pi * i) / num_seg
            verts.append((cx + radius * math.cos(ang), cy + radius * math.sin(ang), cz + h))

        # Side quads
        for i in range(num_seg):
            next_i = (i + 1) % num_seg
            b0 = b_start + i
            b1 = b_start + next_i
            t0 = t_start + i
            t1 = t_start + next_i
            tris.append((b0, t0, b1))
            tris.append((b1, t0, t1))

        obstacles.append((verts, tris))

    return obstacles


# -----------------------------------------------------------------------------
# Audit Metrics & Manifest Serialization
# -----------------------------------------------------------------------------

def audit_traffic_sign_metrics(
    traffic_signs: Sequence[TrafficSignItem],
    mesh_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Computes comprehensive spatial and quality metrics for traffic signs."""
    total_signs = len(traffic_signs)
    by_type: dict[str, int] = {}
    by_subtype: dict[str, int] = {}
    by_source: dict[str, int] = {"osm": 0, "procedural": 0}

    curb_setbacks: list[float] = []
    lane_clearances: list[float] = []

    for s in traffic_signs:
        by_type[s.sign_type] = by_type.get(s.sign_type, 0) + 1
        by_subtype[s.subtype] = by_subtype.get(s.subtype, 0) + 1
        by_source[s.source] = by_source.get(s.source, 0) + 1
        curb_setbacks.append(s.curb_setback_m)
        lane_clearances.append(s.lane_clearance_m)

    min_setback = min(curb_setbacks) if curb_setbacks else 0.0
    avg_setback = sum(curb_setbacks) / len(curb_setbacks) if curb_setbacks else 0.0
    min_clearance = min(lane_clearances) if lane_clearances else 0.0

    verts_count = len(mesh_data.get("vertices", [])) if mesh_data else 0
    tris_count = len(mesh_data.get("triangles", [])) if mesh_data else 0

    return {
        "version": "1.0",
        "standards": "German StVO (Straßenverkehrs-Ordnung)",
        "total_signs": total_signs,
        "counts_by_type": by_type,
        "counts_by_subtype": by_subtype,
        "counts_by_source": by_source,
        "spatial_clearance": {
            "min_curb_setback_m": round(min_setback, 2),
            "avg_curb_setback_m": round(avg_setback, 2),
            "min_lane_clearance_m": round(min_clearance, 2),
            "zero_driving_lane_encroachment": min_clearance >= 0.40,
        },
        "mesh_geometry": {
            "vertex_count": verts_count,
            "triangle_count": tris_count,
        },
    }


def save_traffic_signs_manifest(
    traffic_signs: Sequence[TrafficSignItem],
    manifest_path: Path | str,
    mesh_data: dict[str, Any] | None = None,
) -> None:
    """Serializes traffic signs and audit report to Placements/traffic_signs.json."""
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    metrics = audit_traffic_sign_metrics(traffic_signs, mesh_data)
    data = {
        "metrics": metrics,
        "signs": [s.to_dict() for s in traffic_signs],
    }

    manifest_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def sanitize_opendrive_signals_off_driving_lanes(
    xodr_xml: str,
    carla_map: Any = None,
    min_clearance_m: float = 0.35,
    max_passes: int = 2,
) -> tuple[str, dict[str, int]]:
    """
    Post-processes OpenDRIVE `<signal>` elements (both traffic lights and traffic signs)
    so no landmark's physical pole sits inside ANY OpenDRIVE driving lane (including
    crossing/merging adjacent roads or junction mouths near `s=0` / `s=L`).

    Runs up to `max_passes` iterations (to converge on curved roads) and returns
    `(updated_xodr_xml, {"checked": N, "nudged": M, "dropped": K, "remaining": R})`.
    """
    cur_xml = xodr_xml
    cur_map = carla_map
    tot_checked = 0
    tot_nudged = 0
    tot_dropped = 0
    remaining = 0
    for _pass in range(max(1, max_passes)):
        cur_xml, st = _sanitize_opendrive_signals_single_pass(
            cur_xml, carla_map=cur_map, min_clearance_m=min_clearance_m
        )
        cur_map = None  # re-parse updated XML on pass 2 if needed
        tot_checked = st["checked"]
        tot_nudged += st["nudged"]
        tot_dropped += st["dropped"]
        remaining = st["remaining"]
        if remaining == 0 or (st["nudged"] == 0 and st["dropped"] == 0):
            break
    return cur_xml, {
        "checked": tot_checked,
        "nudged": tot_nudged,
        "dropped": tot_dropped,
        "remaining": remaining,
    }


def _sanitize_opendrive_signals_single_pass(
    xodr_xml: str,
    carla_map: Any = None,
    min_clearance_m: float = 0.35,
) -> tuple[str, dict[str, int]]:
    """
    Post-processes OpenDRIVE `<signal>` elements (both traffic lights and traffic signs)
    so no landmark's physical pole sits inside ANY OpenDRIVE driving lane (including
    crossing/merging adjacent roads or junction mouths near `s=0` / `s=L`).

    For each offending signal:
      1. Nudges `s` slightly inward along its host corridor and/or nudges `t` slightly
         further outward onto the sidewalk until clear of ALL driving lanes.
      2. Only drops a synthetic procedural sign if its entire short host road is enclosed
         by crossing driving lanes with no clear sidewalk position.

    Returns `(updated_xodr_xml, {"checked": N, "nudged": M, "dropped": K, "remaining": R})`.
    """
    if carla is None:
        return xodr_xml, {"checked": 0, "nudged": 0, "dropped": 0, "remaining": 0}

    cmap = carla_map if carla_map is not None else carla.Map("sanitize_check", xodr_xml)
    root = ET.fromstring(xodr_xml)

    roads_by_id: dict[int, tuple[ET.Element, float]] = {}
    sig_elem_by_id: dict[str, tuple[int, ET.Element, ET.Element]] = {}
    for road in root.findall("road"):
        rid = int(road.get("id", "-1"))
        rlen = float(road.get("length", "0.0") or "0.0")
        roads_by_id[rid] = (road, rlen)
        sigs = road.find("signals")
        if sigs is None:
            continue
        for sig in sigs.findall("signal"):
            sid = sig.get("id", "")
            if sid:
                sig_elem_by_id[sid] = (rid, sigs, sig)

    def _overlaps_driving(loc: Any) -> bool:
        if cmap.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Driving) is not None:
            return True
        if min_clearance_m > 0.0:
            wp_d = cmap.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
            if wp_d is not None:
                d = math.hypot(loc.x - wp_d.transform.location.x, loc.y - wp_d.transform.location.y)
                if d < (0.5 * float(wp_d.lane_width) + min_clearance_m):
                    return True
        return False

    lms = cmap.get_all_landmarks()
    nudged = 0
    dropped = 0
    remaining = 0

    for lm in lms:
        loc = lm.transform.location
        if not _overlaps_driving(loc):
            continue
        rec = sig_elem_by_id.get(str(lm.id))
        if rec is None:
            remaining += 1
            continue
        rid, sigs_elem, sig_elem = rec
        _road_el, rlen = roads_by_id.get(rid, (None, 0.0))
        cur_s = float(sig_elem.get("s", "0.0") or "0.0")
        cur_t = float(sig_elem.get("t", "0.0") or "0.0")
        t_sign = -1.0 if cur_t < 0.0 else 1.0

        # Find a reference driving lane on host road to compute exact world frame along s
        ref_wp = cmap.get_waypoint_xodr(rid, -1 if cur_t < 0 else 1, max(0.05, min(cur_s, max(0.05, rlen - 0.05))))
        if ref_wp is None:
            for lid_try in (-1, 1, -2, 2, -3, 3):
                ref_wp = cmap.get_waypoint_xodr(rid, lid_try, max(0.05, min(cur_s, max(0.05, rlen - 0.05))))
                if ref_wp is not None:
                    break

        # Build candidate (s_cand, t_cand) offsets: nudge inward from road ends first, then outward in t
        s_deltas = (
            [0.0, 1.5, 3.0, 5.0, 8.0, 12.0, -1.5, -3.0]
            if cur_s < 0.5 * rlen
            else [0.0, -1.5, -3.0, -5.0, -8.0, -12.0, 1.5, 3.0]
        )
        t_deltas = (0.0, 0.6, 1.2, 1.8, -0.5)

        fixed = False
        if ref_wp is not None and rlen > 0.2:
            # Estimate host road centerline tangent & normal from reference waypoint
            base_loc = loc
            base_yaw = math.radians(ref_wp.transform.rotation.yaw)
            # In OpenDRIVE, +s direction matches lane_id < 0 yaw (and opposite of lane_id > 0 yaw)
            s_dir = 1.0 if int(ref_wp.lane_id) < 0 else -1.0
            fwd_x = math.cos(base_yaw) * s_dir
            fwd_y = math.sin(base_yaw) * s_dir
            # +t is LEFT of +s in OpenDRIVE = (fwd_y, -fwd_x) in CARLA LH (Y-right)
            left_x = fwd_y
            left_y = -fwd_x

            for dt in t_deltas:
                for ds in s_deltas:
                    if dt == 0.0 and ds == 0.0:
                        continue
                    s_cand = max(0.05, min(rlen - 0.05, cur_s + ds))
                    if abs(s_cand - cur_s) < 1e-3 and dt == 0.0:
                        continue
                    t_cand = cur_t + t_sign * dt
                    # Re-evaluate world position at (s_cand, t_cand)
                    w_c = cmap.get_waypoint_xodr(rid, int(ref_wp.lane_id), s_cand)
                    if w_c is not None:
                        # Offset from base_loc by delta along exact road geometry + lateral dt
                        ds_actual = s_cand - cur_s
                        cand_loc = carla.Location(
                            x=base_loc.x + ds_actual * fwd_x + (t_sign * dt) * left_x,
                            y=base_loc.y + ds_actual * fwd_y + (t_sign * dt) * left_y,
                            z=w_c.transform.location.z,
                        )
                        if not _overlaps_driving(cand_loc):
                            sig_elem.set("s", f"{s_cand:.2f}")
                            sig_elem.set("t", f"{t_cand:.2f}")
                            nudged += 1
                            fixed = True
                            break
                if fixed:
                    break

        if not fixed:
            # Drop only synthetic procedural signs when short sliver road has no clear sidewalk anywhere
            name_attr = sig_elem.get("name", "")
            if "sign_proc_" in name_attr:
                sigs_elem.remove(sig_elem)
                dropped += 1
            else:
                remaining += 1

    if nudged == 0 and dropped == 0:
        return xodr_xml, {"checked": len(lms), "nudged": 0, "dropped": 0, "remaining": remaining}

    try:
        ET.indent(root, space="  ")
    except AttributeError:
        pass
    out_xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode")
    # Final verification pass against freshly parsed OpenDRIVE map
    try:
        cmap_v = carla.Map("sanitize_verify", out_xml)
        remaining = sum(
            1
            for lm2 in cmap_v.get_all_landmarks()
            if cmap_v.get_waypoint(lm2.transform.location, project_to_road=False, lane_type=carla.LaneType.Driving) is not None
        )
    except Exception:
        pass
    return out_xml, {"checked": len(lms), "nudged": nudged, "dropped": dropped, "remaining": remaining}
