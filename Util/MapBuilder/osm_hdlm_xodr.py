#!/usr/bin/env python3
"""
HERE HDLM (highway=lane / highway=lane_group) -> OpenDRIVE 1.4 Compiler
with Clipped SD-Road Fallback and HD Stop-Line Extraction for CARLA Map Maker.

Converts OSM files enriched with HERE HD Live Map (HDLM) lane-level geometry:
  - highway=lane_group    (lane group centerlines, maxspeed)
  - highway=lane          (per-lane polylines, lane:index, lane:type, here:direction,
                           boundary:left/right, lane:successor, turn:direction, maxspeed)
  - barrier=lane_divider  (exact lane boundary polylines & solid/dashed markings)
  - road_marking=stop_line (exact HD stop-line segments)

into a valid CARLA OpenDRIVE 1.4 (.xodr) network with:
  - Zero <laneOffset> artifacts (reference line placed directly on the directional
    divider boundary for bidirectional groups, or on the left outer boundary for
    one-way groups)
  - G1-continuous <paramPoly3> cubic splines for curved intersection connectors
  - Exact per-lane widths and solid/dashed <roadMark> attributes from lane dividers
  - Explicit <junction> clusters and lane-level <link> topology from lane:successor
  - Automatic spatial + heading deduplication and clipped SD fallback (via osm2odr)
    for vehicular roads outside HD coverage.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Callable, Sequence
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_escape

try:
    import carla  # type: ignore
except ImportError:
    carla = None  # type: ignore

try:
    from Util.MapBuilder.osm_elevation import ElevationModel, fit_elevation_profile_xml
except ImportError:
    from osm_elevation import ElevationModel, fit_elevation_profile_xml


VEHICULAR_SD_HIGHWAYS = frozenset({
    "motorway",
    "trunk",
    "primary",
    "secondary",
    "tertiary",
    "unclassified",
    "residential",
    "service",
    "living_street",
    "motorway_link",
    "trunk_link",
    "primary_link",
    "secondary_link",
    "tertiary_link",
})

DRIVABLE_HD_LANE_TYPES = frozenset({"driving", "bus", "lane"})

# 4-point Gauss-Legendre quadrature on [0, 1] for accurate paramPoly3 arc length
_GL4_X = (0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970263)
_GL4_W = (0.17392742256872693, 0.3260725774312731, 0.3260725774312731, 0.17392742256872693)


# =============================================================================
# Fast Detection & Exact Transverse Mercator Projection
# =============================================================================

def has_hdlm_lanes(osm_xml_or_path: str | Path) -> bool:
    """Returns True if the OSM XML contains HERE HDLM highway=lane_group and highway=lane ways."""
    if isinstance(osm_xml_or_path, Path) or (
        isinstance(osm_xml_or_path, str) and not osm_xml_or_path.strip().startswith("<")
    ):
        root = ET.parse(str(osm_xml_or_path)).getroot()
    else:
        root = ET.fromstring(osm_xml_or_path)

    has_lg = False
    has_lane = False
    for way in root.findall("way"):
        for tag in way.findall("tag"):
            if tag.get("k") == "highway":
                v = tag.get("v", "")
                if v == "lane_group":
                    has_lg = True
                elif v == "lane":
                    has_lane = True
                break
        if has_lg and has_lane:
            return True
    return False


def _tmerc_wgs84_enu(lat_deg: float, lon_deg: float, lat0_deg: float, lon0_deg: float) -> tuple[float, float]:
    """Pure-Python WGS84 Transverse Mercator (+proj=tmerc +k=1 +datum=WGS84) -> (east_m, north_m)."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)

    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    lat0 = math.radians(lat0_deg)
    lon0 = math.radians(lon0_deg)

    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    tan_lat = math.tan(lat)

    N = a / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    T = tan_lat * tan_lat
    C = ep2 * cos_lat * cos_lat
    A = cos_lat * (lon - lon0)

    def _meridional_arc(phi: float) -> float:
        e4 = e2 * e2
        e6 = e4 * e2
        return a * (
            (1.0 - e2 / 4.0 - 3.0 * e4 / 64.0 - 5.0 * e6 / 256.0) * phi
            - (3.0 * e2 / 8.0 + 3.0 * e4 / 32.0 + 45.0 * e6 / 1024.0) * math.sin(2.0 * phi)
            + (15.0 * e4 / 256.0 + 45.0 * e6 / 1024.0) * math.sin(4.0 * phi)
            - (35.0 * e6 / 3072.0) * math.sin(6.0 * phi)
        )

    M = _meridional_arc(lat)
    M0 = _meridional_arc(lat0)

    A2 = A * A
    A3 = A2 * A
    A4 = A2 * A2
    A5 = A4 * A
    A6 = A4 * A2

    east = N * (
        A
        + (1.0 - T + C) * A3 / 6.0
        + (5.0 - 18.0 * T + T * T + 72.0 * C - 58.0 * ep2) * A5 / 120.0
    )
    north = (M - M0) + N * tan_lat * (
        A2 / 2.0
        + (5.0 - T + 9.0 * C + 4.0 * C * C) * A4 / 24.0
        + (61.0 - 58.0 * T + T * T + 600.0 * C - 330.0 * ep2) * A6 / 720.0
    )
    return east, north


def make_odr_enu_projector(lat0: float, lon0: float) -> tuple[str, Callable[[float, float], tuple[float, float]]]:
    """
    Returns (geo_reference_str, project_latlon_to_odr_xy).
    Uses CARLA's own C++ GeoProjection when available so road geometry matches
    carla.Map.geolocation_to_transform() to sub-millimeter accuracy, with an
    exact WGS84 Transverse Mercator fallback in pure Python.
    """
    georef = f"+proj=tmerc +lat_0={lat0:.8f} +lon_0={lon0:.8f} +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

    if carla is not None:
        try:
            tiny_xodr = (
                f'<?xml version="1.0" encoding="UTF-8"?>\n'
                f'<OpenDRIVE>\n'
                f'  <header revMajor="1" revMinor="4" name="geo_ref" version="1.0">\n'
                f'    <geoReference><![CDATA[{georef}]]></geoReference>\n'
                f'  </header>\n'
                f'  <road name="r" length="10.0" id="1" junction="-1">\n'
                f'    <planView><geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="10.0"><line/></geometry></planView>\n'
                f'    <lanes><laneSection s="0.0"><center><lane id="0" type="none"/></center>'
                f'<right><lane id="-1" type="driving"><width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/></lane></right>'
                f'</laneSection></lanes>\n'
                f'  </road>\n'
                f'</OpenDRIVE>'
            )
            geo_map = carla.Map("geo_ref", tiny_xodr)
            # Sanity check once
            _ = geo_map.geolocation_to_transform(carla.GeoLocation(lat0, lon0, 0.0))

            def _carla_proj(lat: float, lon: float) -> tuple[float, float]:
                tf = geo_map.geolocation_to_transform(carla.GeoLocation(lat, lon, 0.0))
                loc = tf.location if hasattr(tf, "location") else tf
                # CARLA swaps OpenDRIVE +Y_north -> Y_carla = -Y_north
                return (float(loc.x), float(-loc.y))

            return georef, _carla_proj
        except Exception:
            pass

    def _py_proj(lat: float, lon: float) -> tuple[float, float]:
        return _tmerc_wgs84_enu(lat, lon, lat0, lon0)

    return georef, _py_proj


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class _HdLaneSpec:
    osm_way_id: str
    lane_index: int
    lane_type: str  # raw HERE: driving, bus, cycling, non_driving, lane
    odr_type: str  # OpenDRIVE: driving, biking, shoulder, sidewalk
    direction: str  # forward, backward, none
    boundary_left: str
    boundary_right: str
    successors: list[str]
    maxspeed_kph: float | None
    turn_direction: str
    pts_enu: list[tuple[float, float]]
    width_start: float = 3.5
    width_end: float = 3.5
    outer_marking: str = "solid"
    outer_color: str = "white"
    outer_marking_source: str = "assumed"
    outer_mark_segments: list[tuple[float, float, str, str]] = field(default_factory=list)
    odr_lane_id: int = 0  # +1, +2... left; -1, -2... right
    taper_start_len: float = 0.0  # >0: smooth cubic S-curve 0.02m -> w over [0, taper_start_len]
    taper_end_len: float = 0.0    # >0: smooth cubic S-curve w -> 0.02m over [L - taper_end_len, L]


@dataclass
class _HdRoadSpec:
    road_id: int
    lane_group_id: str
    name: str
    ref_pts: list[tuple[float, float]]
    length: float
    planview_xml: list[str]
    left_lanes: list[_HdLaneSpec]   # ordered inner -> outer (+1, +2, ...)
    right_lanes: list[_HdLaneSpec]  # ordered inner -> outer (-1, -2, ...)
    center_marking: str = "solid"
    center_color: str = "white"
    center_marking_source: str = "assumed"
    center_mark_segments: list[tuple[float, float, str, str]] = field(default_factory=list)
    reversed_from_lg: bool = False
    maxspeed_kph: float | None = None
    junction_id: int = -1
    pred_element: tuple[str, int, str | None] | None = None  # (road|junction, id, contactPoint)
    succ_element: tuple[str, int, str | None] | None = None
    lane_pred_links: dict[int, int] = field(default_factory=dict)  # local odr_lane_id -> target odr_lane_id
    lane_succ_links: dict[int, int] = field(default_factory=dict)
    add_left_sidewalk: bool = False
    add_right_sidewalk: bool = False
    left_gutter_start: float | None = None   # Optional tapered outer shoulder width at s=0
    left_gutter_end: float | None = None     # Optional tapered outer shoulder width at s=L
    right_gutter_start: float | None = None
    right_gutter_end: float | None = None
    ref_zs: list[float] = field(default_factory=list)
    elevation_xml: list[str] = field(default_factory=list)


# =============================================================================
# Geometry Utilities: Clean Polylines, Widths, & G1 paramPoly3 PlanView Fitting
# =============================================================================

def _dedupe_polyline_with_z(
    pts: Sequence[tuple[float, float]],
    zs: Sequence[float],
    eps: float = 0.05,
) -> tuple[list[tuple[float, float]], list[float]]:
    out_p: list[tuple[float, float]] = []
    out_z: list[float] = []
    for p, z in zip(pts, zs):
        if not out_p or math.hypot(p[0] - out_p[-1][0], p[1] - out_p[-1][1]) >= eps:
            out_p.append((float(p[0]), float(p[1])))
            out_z.append(float(z))
    if len(out_p) == 1 and len(pts) >= 2:
        if math.hypot(pts[-1][0] - out_p[0][0], pts[-1][1] - out_p[0][1]) > 1e-4:
            out_p.append((float(pts[-1][0]), float(pts[-1][1])))
            out_z.append(float(zs[-1]))
    return out_p, out_z


def _inject_elevation_into_sd_road_xml(
    road_xml: str,
    elev_model: ElevationModel,
) -> str:
    """Replaces flat `<elevationProfile>` in an SD fallback `<road>` XML using `elev_model`."""
    try:
        r_elem = ET.fromstring(road_xml)
    except Exception:
        return road_xml
    total_len = float(r_elem.get("length", "0.0"))
    if total_len < 0.2:
        return road_xml
    pv = r_elem.find("planView")
    if pv is None:
        return road_xml

    s_vals: list[float] = []
    z_vals: list[float] = []
    geoms = pv.findall("geometry")
    for gi, g in enumerate(geoms):
        s0 = float(g.get("s", "0.0"))
        x0 = float(g.get("x", "0.0"))
        y0 = float(g.get("y", "0.0"))
        hdg = float(g.get("hdg", "0.0"))
        glen = float(g.get("length", "0.0"))
        # Sample along geometry (works for line & gentle arc)
        n_sub = max(1, int(math.ceil(glen / 12.0)))
        for k in range(n_sub):
            ds = glen * (k / n_sub)
            px = x0 + ds * math.cos(hdg)
            py = y0 + ds * math.sin(hdg)
            s_vals.append(s0 + ds)
            z_vals.append(elev_model.sample_ground_z(px, py))
        if gi == len(geoms) - 1:
            px = x0 + glen * math.cos(hdg)
            py = y0 + glen * math.sin(hdg)
            s_vals.append(total_len)
            z_vals.append(elev_model.sample_ground_z(px, py))

    if len(s_vals) < 2:
        return road_xml

    ep = r_elem.find("elevationProfile")
    if ep is None:
        ep = ET.Element("elevationProfile")
        # Insert right after planView
        children = list(r_elem)
        pv_idx = children.index(pv)
        r_elem.insert(pv_idx + 1, ep)
    else:
        for child in list(ep):
            ep.remove(child)

    elev_lines = fit_elevation_profile_xml(s_vals, z_vals, total_len, tol_z=0.03)
    for line in elev_lines:
        ep.append(ET.fromstring(line))
    return ET.tostring(r_elem, encoding="unicode")

def _dedupe_polyline(pts: Sequence[tuple[float, float]], eps: float = 0.05) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for p in pts:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= eps:
            out.append((float(p[0]), float(p[1])))
    if len(out) == 1 and len(pts) >= 2:
        if math.hypot(pts[-1][0] - out[0][0], pts[-1][1] - out[0][1]) > 1e-4:
            out.append((float(pts[-1][0]), float(pts[-1][1])))
    return out


def _polyline_length(pts: Sequence[tuple[float, float]]) -> float:
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))


def _ensure_same_direction(
    poly: list[tuple[float, float]],
    ref_start: tuple[float, float],
    ref_end: tuple[float, float],
) -> list[tuple[float, float]]:
    if len(poly) < 2:
        return poly
    d_same = math.hypot(poly[0][0] - ref_start[0], poly[0][1] - ref_start[1]) + math.hypot(
        poly[-1][0] - ref_end[0], poly[-1][1] - ref_end[1]
    )
    d_rev = math.hypot(poly[-1][0] - ref_start[0], poly[-1][1] - ref_start[1]) + math.hypot(
        poly[0][0] - ref_end[0], poly[0][1] - ref_end[1]
    )
    if d_rev + 1e-3 < d_same:
        return list(reversed(poly))
    return poly


def _offset_polyline_left(pts: Sequence[tuple[float, float]], offset_m: float) -> list[tuple[float, float]]:
    """Offsets an ENU polyline to its left (+offset_m) or right (-offset_m)."""
    n = len(pts)
    if n < 2 or abs(offset_m) < 1e-6:
        return list(pts)
    out: list[tuple[float, float]] = []
    for i in range(n):
        if i == 0:
            dx, dy = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
        elif i == n - 1:
            dx, dy = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
        else:
            dx1, dy1 = pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]
            dx2, dy2 = pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]
            l1 = math.hypot(dx1, dy1) or 1.0
            l2 = math.hypot(dx2, dy2) or 1.0
            dx, dy = dx1 / l1 + dx2 / l2, dy1 / l1 + dy2 / l2
        L = math.hypot(dx, dy)
        if L < 1e-6:
            nx, ny = 0.0, 1.0
        else:
            nx, ny = -dy / L, dx / L  # left normal in ENU (+X East, +Y North)
        out.append((pts[i][0] + nx * offset_m, pts[i][1] + ny * offset_m))
    return out


def _offset_polyline_left_varying(
    pts: Sequence[tuple[float, float]],
    offset_start_m: float,
    offset_end_m: float,
) -> list[tuple[float, float]]:
    """Offsets an ENU polyline to its left with a linearly varying offset along arc length."""
    n = len(pts)
    if n < 2 or (abs(offset_start_m) < 1e-6 and abs(offset_end_m) < 1e-6):
        return list(pts)
    cum = [0.0]
    for i in range(1, n):
        cum.append(cum[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    tot = cum[-1]
    if tot < 1e-6:
        return list(pts)
    out: list[tuple[float, float]] = []
    for i in range(n):
        if i == 0:
            dx, dy = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
        elif i == n - 1:
            dx, dy = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
        else:
            dx1, dy1 = pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]
            dx2, dy2 = pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]
            l1 = math.hypot(dx1, dy1) or 1.0
            l2 = math.hypot(dx2, dy2) or 1.0
            dx, dy = dx1 / l1 + dx2 / l2, dy1 / l1 + dy2 / l2
        L = math.hypot(dx, dy)
        if L < 1e-6:
            nx, ny = 0.0, 1.0
        else:
            nx, ny = -dy / L, dx / L
        frac = cum[i] / tot
        off = offset_start_m + (offset_end_m - offset_start_m) * frac
        out.append((pts[i][0] + nx * off, pts[i][1] + ny * off))
    return out


def _point_to_polyline_dist(pt: tuple[float, float], poly: Sequence[tuple[float, float]]) -> float:
    px, py = pt
    best = float("inf")
    for i in range(len(poly) - 1):
        ax, ay = poly[i]
        bx, by = poly[i + 1]
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-10:
            d = math.hypot(px - ax, py - ay)
        else:
            t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
            d = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
        if d < best:
            best = d
    return best


def _clamp_lane_width(raw_w: float | None, lane_type: str) -> float:
    if lane_type in DRIVABLE_HD_LANE_TYPES:
        default_w, lo, hi = 3.5, 1.8, 5.2
    elif lane_type == "cycling":
        default_w, lo, hi = 1.8, 1.0, 3.0
    else:
        default_w, lo, hi = 2.0, 1.0, 4.0
    if raw_w is None or not math.isfinite(raw_w) or raw_w < 0.4 or raw_w > 9.0:
        return default_w
    return max(lo, min(hi, raw_w))


def _polyline_arc_midpoint(pts: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Returns the geometric midpoint at 50% arc length along a polyline (handles 2-node lines accurately)."""
    if len(pts) == 1:
        return pts[0]
    if len(pts) == 2:
        return (0.5 * (pts[0][0] + pts[1][0]), 0.5 * (pts[0][1] + pts[1][1]))
    total = sum(
        math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        for i in range(len(pts) - 1)
    )
    if total < 1e-6:
        return pts[0]
    half = 0.5 * total
    acc = 0.0
    for i in range(len(pts) - 1):
        seg = math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        if acc + seg >= half:
            t = (half - acc) / max(seg, 1e-8)
            return (
                pts[i][0] + t * (pts[i + 1][0] - pts[i][0]),
                pts[i][1] + t * (pts[i + 1][1] - pts[i][1]),
            )
        acc += seg
    return pts[-1]


def _measure_lane_widths(
    bnd_left: Sequence[tuple[float, float]] | None,
    bnd_right: Sequence[tuple[float, float]] | None,
    lane_type: str,
) -> tuple[float, float]:
    """Computes (width_start, width_end) between left and right boundary polylines,
    preserving genuine monotonic HERE merge/diverge tapers and exact non-skewed seam
    widths on curved turns while clamping noisy spikes."""
    if not bnd_left or not bnd_right or len(bnd_left) < 2 or len(bnd_right) < 2:
        w = _clamp_lane_width(None, lane_type)
        return w, w

    def _seam_width(
        p_l: tuple[float, float],
        p_r: tuple[float, float],
        dir_l: tuple[float, float],
        poly_r: Sequence[tuple[float, float]],
    ) -> float:
        w_proj = _point_to_polyline_dist(p_l, poly_r)
        dx, dy = p_r[0] - p_l[0], p_r[1] - p_l[1]
        d_ep = math.hypot(dx, dy)
        if d_ep < 1e-4:
            return w_proj
        ld = math.hypot(dir_l[0], dir_l[1])
        if ld > 1e-6:
            # On curved junction turns whose boundary curves inward, projecting p_l onto
            # poly_r's first chord foreshortens the seam width by cos(deflection). When
            # the shared seam endpoints are nearly orthogonal to the boundary (not a
            # heavily skewed diagonal stop bar), the direct endpoint distance is exact.
            cos_skew = abs((dx * dir_l[0] + dy * dir_l[1]) / (d_ep * ld))
            if cos_skew <= 0.35 and d_ep <= w_proj * 1.15:
                return d_ep
        return w_proj

    d0_l = (bnd_left[1][0] - bnd_left[0][0], bnd_left[1][1] - bnd_left[0][1])
    d1_l = (bnd_left[-1][0] - bnd_left[-2][0], bnd_left[-1][1] - bnd_left[-2][1])
    w0 = _seam_width(bnd_left[0], bnd_right[0], d0_l, bnd_right)
    w1 = _seam_width(bnd_left[-1], bnd_right[-1], d1_l, bnd_right)
    wm_raw = _point_to_polyline_dist(_polyline_arc_midpoint(bnd_left), bnd_right)

    is_monotonic = (
        math.isfinite(w0)
        and math.isfinite(w1)
        and math.isfinite(wm_raw)
        and (min(w0, w1) - 0.40) <= wm_raw <= (max(w0, w1) + 0.45)
    )

    # Preserve genuine monotonic tapers in HERE HDLM — including multi-segment split tapers
    # (e.g., 0.0m -> 1.46m in LG A followed by 1.46m -> 3.01m in LG B, as on Karl-Liebknecht-Straße),
    # 0.02m -> 1.5m tapered bike-lane approach pockets, and tapered shoulder/gore wedges.
    if is_monotonic:
        if (
            lane_type in DRIVABLE_HD_LANE_TYPES
            and min(w0, w1) < 2.2
            and abs(w1 - w0) >= 0.40
            and 0.50 <= max(w0, w1) <= 8.0
        ):
            return (max(0.05, min(5.2, w0)), max(0.05, min(5.2, w1)))
        if (
            lane_type == "cycling"
            and min(w0, w1) < 1.0
            and abs(w1 - w0) >= 0.30
            and 0.40 <= max(w0, w1) <= 3.5
        ):
            return (max(0.02, min(3.0, w0)), max(0.02, min(3.0, w1)))
        if (
            lane_type not in DRIVABLE_HD_LANE_TYPES
            and lane_type != "cycling"
            and min(w0, w1) < 1.0
            and abs(w1 - w0) >= 0.30
            and 0.40 <= max(w0, w1) <= 4.5
        ):
            return (max(0.02, min(4.0, w0)), max(0.02, min(4.0, w1)))

    # Guard against wild non-monotonic end glitches while preserving smooth monotonic widenings
    w0_c = _clamp_lane_width(w0, lane_type)
    w1_c = _clamp_lane_width(w1, lane_type)
    if abs(w1_c - w0_c) > 2.0 and (not is_monotonic or abs(w1_c - w0_c) > 3.5):
        wm = _clamp_lane_width(wm_raw, lane_type)
        return wm, wm
    return w0_c, w1_c


def _split_polyline_at_dist(
    pts: Sequence[tuple[float, float]],
    split_dist: float,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Splits a polyline at arc-length `split_dist` from its start, returning (first_part, rest_part)."""
    if len(pts) < 2 or split_dist <= 0.0:
        return list(pts), list(pts)
    cum = 0.0
    first: list[tuple[float, float]] = [pts[0]]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        seg_l = math.hypot(x1 - x0, y1 - y0)
        if cum + seg_l >= split_dist - 1e-6:
            t = max(0.0, min(1.0, (split_dist - cum) / max(seg_l, 1e-8)))
            sp = (x0 + t * (x1 - x0), y0 + t * (y1 - y0))
            if math.hypot(sp[0] - first[-1][0], sp[1] - first[-1][1]) > 1e-4:
                first.append(sp)
            rest: list[tuple[float, float]] = [sp]
            for p in pts[i + 1 :]:
                if math.hypot(p[0] - rest[-1][0], p[1] - rest[-1][1]) > 1e-4:
                    rest.append(p)
            return first, rest
        cum += seg_l
        first.append(pts[i + 1])
    return list(pts), [pts[-2], pts[-1]]


def _wrap_angle(a: float) -> float:
    """Wraps an angle in radians to [-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _planview_end_tangents(
    pv_xml: Sequence[str],
    ref_pts: Sequence[tuple[float, float]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Extracts exact (start_unit_tangent, end_unit_tangent) from fitted <planView> geometry XML."""
    def _fallback_ends() -> tuple[tuple[float, float], tuple[float, float]]:
        if len(ref_pts) < 2:
            return ((1.0, 0.0), (1.0, 0.0))
        dx0, dy0 = ref_pts[1][0] - ref_pts[0][0], ref_pts[1][1] - ref_pts[0][1]
        l0 = math.hypot(dx0, dy0)
        t0 = (dx0 / l0, dy0 / l0) if l0 > 1e-6 else (1.0, 0.0)
        dx1, dy1 = ref_pts[-1][0] - ref_pts[-2][0], ref_pts[-1][1] - ref_pts[-2][1]
        l1 = math.hypot(dx1, dy1)
        t1 = (dx1 / l1, dy1 / l1) if l1 > 1e-6 else t0
        return (t0, t1)

    if not pv_xml:
        return _fallback_ends()

    try:
        g_first = ET.fromstring(pv_xml[0])
        g_last = ET.fromstring(pv_xml[-1])
    except Exception:
        return _fallback_ends()

    def _geom_tangent(g_el: ET.Element, at_end: bool) -> tuple[float, float]:
        hdg0 = float(g_el.get("hdg", "0.0"))
        glen = float(g_el.get("length", "0.0"))
        children = list(g_el)
        if not children or not at_end:
            if children and children[0].tag == "paramPoly3" and not at_end:
                ch = children[0]
                du = float(ch.get("bU", "1.0"))
                dv = float(ch.get("bV", "0.0"))
                h = hdg0 + math.atan2(dv, du)
                return (math.cos(h), math.sin(h))
            return (math.cos(hdg0), math.sin(hdg0))
        ch = children[0]
        if ch.tag == "line":
            return (math.cos(hdg0), math.sin(hdg0))
        if ch.tag == "arc":
            curv = float(ch.get("curvature", "0.0"))
            h = hdg0 + curv * glen
            return (math.cos(h), math.sin(h))
        if ch.tag == "paramPoly3":
            bU = float(ch.get("bU", "1.0"))
            cU = float(ch.get("cU", "0.0"))
            dU = float(ch.get("dU", "0.0"))
            bV = float(ch.get("bV", "0.0"))
            cV = float(ch.get("cV", "0.0"))
            dV = float(ch.get("dV", "0.0"))
            pr = ch.get("pRange", "normalized")
            p = 1.0 if pr == "normalized" else glen
            du = bU + 2.0 * cU * p + 3.0 * dU * p * p
            dv = bV + 2.0 * cV * p + 3.0 * dV * p * p
            h = hdg0 + math.atan2(dv, du)
            return (math.cos(h), math.sin(h))
        return (math.cos(hdg0), math.sin(hdg0))

    return (_geom_tangent(g_first, False), _geom_tangent(g_last, True))


def _solve_minimax_biarc(
    x0: float,
    y0: float,
    hdg0: float,
    x1: float,
    y1: float,
    hdg1: float,
    max_t_left: float = 0.0,
    max_t_right: float = 0.0,
    req_r_pos: float = 0.0,
    req_r_neg: float = 0.0,
) -> tuple[float, float, list[tuple[float, float, float, float, float | None]]] | None:
    """
    Computes an exact G1 circular biarc (or single arc/line) from (x0, y0, hdg0) to
    (x1, y1, hdg1) that maximizes offset-curve non-folding margin and (when req_r_pos/neg
    are given) driving-lane-centre turning radius margin across both arcs, while
    symmetrically penalizing opposite-sign curvature spikes and rejecting degenerate
    high-curvature micro-arcs.

    Returns (min_fold_factor, min_drivability_factor, [(sx, sy, shdg, length, curv_or_None), ...])
    or None.
    """
    dx, dy = x1 - x0, y1 - y0
    chord = math.hypot(dx, dy)
    if chord < 0.02:
        return None
    ch_hdg = math.atan2(dy, dx)
    alpha = _wrap_angle(ch_hdg - hdg0)
    beta = _wrap_angle(hdg1 - ch_hdg)
    theta = alpha + beta

    check_drv = (req_r_pos > 0.0) or (req_r_neg > 0.0)
    # Symmetric curvature-floor radii for scoring so an unloaded side (e.g. one-way road
    # with max_t_left == 0) never grants zero penalty to a sharp opposite-sign micro-arc.
    sym_pos = max(max_t_left, req_r_pos, 3.0, 0.6 * max(max_t_right, req_r_neg))
    sym_neg = max(max_t_right, req_r_neg, 3.0, 0.6 * max(max_t_left, req_r_pos))

    def _fold_factor(k: float) -> float:
        f = 1.0
        if max_t_left > 0.0:
            f = min(f, 1.0 - max_t_left * k)
        if max_t_right > 0.0:
            f = min(f, 1.0 + max_t_right * k)
        return f

    def _drv_factor(k: float) -> float:
        if not check_drv:
            return 1.0
        f = 1.0
        if req_r_pos > 0.0 and k > 0.0:
            f = min(f, 1.0 - req_r_pos * k)
        if req_r_neg > 0.0 and k < 0.0:
            f = min(f, 1.0 + req_r_neg * k)
        return f

    def _score_pair(min_ff: float, min_df: float, max_sym_pen: float) -> float:
        # Prioritize non-folding first, then drivability / symmetric curvature smoothness.
        if min_ff < 0.12:
            return -20.0 + min_ff - 0.35 * max_sym_pen
        if check_drv:
            return min_df - 0.35 * max_sym_pen
        return min_ff - 0.35 * max_sym_pen

    def _sym_penalty(k: float) -> float:
        return max(0.0, sym_pos * k - 1.0) if k > 0.0 else max(0.0, -sym_neg * k - 1.0)

    min_sharp_len = min(0.25, 0.25 * chord)

    if abs(alpha - beta) < 1e-4:
        if abs(theta) < 1e-5:
            return (1.0, 1.0, [(x0, y0, ch_hdg, chord, None)])
        k_a = 2.0 * math.sin(0.5 * theta) / chord
        alen = theta / k_a
        if alen < 0.01 or (alen < 0.25 and abs(k_a) > 0.5):
            return None
        return (_fold_factor(k_a), _drv_factor(k_a), [(x0, y0, hdg0, alen, k_a)])

    half_th = 0.5 * theta
    sin_sum = math.sin(half_th)

    def _eval_omega(
        omega: float,
    ) -> tuple[float, float, float, list[tuple[float, float, float, float, float | None]]] | None:
        if abs(sin_sum) < 1e-5:
            L1 = L2 = 0.5 * chord
            ang1 = ch_hdg
            jx, jy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        else:
            psi = omega + half_th
            L1 = chord * math.sin(psi) / sin_sum
            L2 = -chord * math.sin(omega) / sin_sum
            if L1 < 0.02 or L2 < 0.02:
                return None
            ang1 = ch_hdg + omega
            jx = x0 + L1 * math.cos(ang1)
            jy = y0 + L1 * math.sin(ang1)
        hdg_j = _wrap_angle(2.0 * ang1 - hdg0)
        dth1 = _wrap_angle(hdg_j - hdg0)
        dth2 = _wrap_angle(hdg1 - hdg_j)
        if abs(dth1) > 2.9 or abs(dth2) > 2.9:
            return None
        elems: list[tuple[float, float, float, float, float | None]] = []
        mf = 1.0
        md = 1.0
        max_pen = 0.0
        for sx, sy, sh, dth, ch_l in ((x0, y0, hdg0, dth1, L1), (jx, jy, hdg_j, dth2, L2)):
            if abs(dth) < 1e-5:
                elems.append((sx, sy, sh, ch_l, None))
            else:
                k_a = 2.0 * math.sin(0.5 * dth) / ch_l
                alen = dth / k_a
                if alen < 0.01:
                    return None
                # Reject degenerate sharp micro-arcs (e.g. <25 cm high-curvature spikes)
                if (alen < min_sharp_len and abs(k_a) > 0.35) or (alen < 0.25 and abs(k_a) > 0.5):
                    return None
                elems.append((sx, sy, sh, alen, k_a))
                mf = min(mf, _fold_factor(k_a))
                md = min(md, _drv_factor(k_a))
                max_pen = max(max_pen, _sym_penalty(k_a))
        sc = _score_pair(mf, md, max_pen)
        return (sc, mf, md, elems)

    if abs(half_th) <= 1e-3:
        res0 = _eval_omega(0.0)
        return (res0[1], res0[2], res0[3]) if res0 is not None else None

    lo, hi = (min(-half_th, 0.0), max(-half_th, 0.0))
    span = hi - lo
    best: tuple[float, float, float, list[tuple[float, float, float, float, float | None]]] | None = None
    best_omega = 0.5 * (lo + hi)
    n_grid = 25
    for k_i in range(1, n_grid):
        om = lo + (k_i / n_grid) * span
        res = _eval_omega(om)
        if res is not None and (best is None or res[0] > best[0]):
            best = res
            best_omega = om

    # Local ternary refinement around best_omega for near-exact minimax curvature balance
    if best is not None:
        r_lo = max(lo + 1e-5 * span, best_omega - span / n_grid)
        r_hi = min(hi - 1e-5 * span, best_omega + span / n_grid)
        for _ in range(8):
            m1 = r_lo + (r_hi - r_lo) / 3.0
            m2 = r_hi - (r_hi - r_lo) / 3.0
            v1 = _eval_omega(m1)
            v2 = _eval_omega(m2)
            f1 = v1[0] if v1 is not None else -1e9
            f2 = v2[0] if v2 is not None else -1e9
            if v1 is not None and f1 > best[0]:
                best = v1
            if v2 is not None and f2 > best[0]:
                best = v2
            if f1 < f2:
                r_lo = m1
            else:
                r_hi = m2
    return (best[1], best[2], best[3]) if best is not None else None


def _sample_biarc_points(
    elems: Sequence[tuple[float, float, float, float, float | None]],
    fracs: Sequence[float],
) -> list[tuple[float, float]]:
    """Samples 2D points along a sequence of line/arc elements at normalized arc-length fractions."""
    tot = sum(e[3] for e in elems)
    out: list[tuple[float, float]] = []
    for fr in fracs:
        s = fr * tot
        acc = 0.0
        for idx_e, (sx, sy, sh, elen, curv) in enumerate(elems):
            if s <= acc + elen + 1e-9 or idx_e == len(elems) - 1:
                ds = max(0.0, min(elen, s - acc))
                if curv is None or abs(curv) < 1e-12:
                    out.append((sx + ds * math.cos(sh), sy + ds * math.sin(sh)))
                else:
                    h1 = sh + curv * ds
                    out.append((
                        sx + (math.sin(h1) - math.sin(sh)) / curv,
                        sy - (math.cos(h1) - math.cos(sh)) / curv,
                    ))
                break
            acc += elen
    return out


def _fit_planview_core(
    clean: list[tuple[float, float]],
    start_tangent: tuple[float, float] | None = None,
    end_tangent: tuple[float, float] | None = None,
    max_t_left: float = 0.0,
    max_t_right: float = 0.0,
    req_r_pos: float = 0.0,
    req_r_neg: float = 0.0,
) -> tuple[float, list[str], float, float]:
    """Core G1 planView fitter on a deduplicated polyline; returns (arc_len, geom_xml, min_fold_factor, min_drv_factor)."""
    n = len(clean)
    if n < 2:
        return 0.0, [], 1.0, 1.0

    if n == 2 and start_tangent is None and end_tangent is None:
        dx = clean[1][0] - clean[0][0]
        dy = clean[1][1] - clean[0][1]
        L = math.hypot(dx, dy)
        if L < 0.05:
            return 0.0, [], 1.0, 1.0
        hdg = math.atan2(dy, dx)
        xml = (
            f'            <geometry s="0.000000" x="{clean[0][0]:.6f}" y="{clean[0][1]:.6f}" '
            f'hdg="{hdg:.8f}" length="{L:.6f}"><line /></geometry>'
        )
        return L, [xml], 1.0, 1.0

    # Compute smooth G1 unit tangents at every vertex
    seg_dirs: list[tuple[float, float, float]] = []
    for i in range(n - 1):
        dx = clean[i + 1][0] - clean[i][0]
        dy = clean[i + 1][1] - clean[i][1]
        L = math.hypot(dx, dy)
        if L < 1e-6:
            seg_dirs.append((1.0, 0.0, 0.0))
        else:
            seg_dirs.append((dx / L, dy / L, L))

    tangents: list[tuple[float, float]] = [(1.0, 0.0)] * n
    for i in range(1, n - 1):
        tx = seg_dirs[i - 1][0] + seg_dirs[i][0]
        ty = seg_dirs[i - 1][1] + seg_dirs[i][1]
        tlen = math.hypot(tx, ty)
        if tlen < 1e-5:
            tangents[i] = (seg_dirs[i][0], seg_dirs[i][1])
        else:
            tangents[i] = (tx / tlen, ty / tlen)

    # Endpoints: use pinned seam tangent if provided; otherwise for curved polylines (n >= 3),
    # reflect the adjacent interior tangent across the end chord (exact circular-arc natural
    # tangent) instead of using the raw chord direction, which forces a wrong-sign inflection.
    if start_tangent is not None:
        tangents[0] = start_tangent
    elif n >= 3:
        ch0 = math.atan2(seg_dirs[0][1], seg_dirs[0][0])
        h1 = math.atan2(tangents[1][1], tangents[1][0])
        d1 = _wrap_angle(h1 - ch0)
        if abs(d1) <= math.radians(65.0):
            h0 = ch0 - d1
            tangents[0] = (math.cos(h0), math.sin(h0))
        else:
            tangents[0] = (seg_dirs[0][0], seg_dirs[0][1])
    else:
        tangents[0] = (seg_dirs[0][0], seg_dirs[0][1])

    if end_tangent is not None:
        tangents[n - 1] = end_tangent
    elif n >= 3:
        ch_last = math.atan2(seg_dirs[-1][1], seg_dirs[-1][0])
        h_prev = math.atan2(tangents[n - 2][1], tangents[n - 2][0])
        dp = _wrap_angle(ch_last - h_prev)
        if abs(dp) <= math.radians(65.0):
            h_end = ch_last + dp
            tangents[n - 1] = (math.cos(h_end), math.sin(h_end))
        else:
            tangents[n - 1] = (seg_dirs[-1][0], seg_dirs[-1][1])
    else:
        tangents[n - 1] = (seg_dirs[-1][0], seg_dirs[-1][1])

    check_folds = (max_t_left > 0.0) or (max_t_right > 0.0)
    check_drv = (req_r_pos > 0.0) or (req_r_neg > 0.0)

    def _min_offset_factor_for_kappa(kappa: float) -> float:
        f = 1.0
        if max_t_left > 0.0:
            f = min(f, 1.0 - max_t_left * kappa)
        if max_t_right > 0.0:
            f = min(f, 1.0 + max_t_right * kappa)
        return f

    def _min_drv_factor_for_kappa(kappa: float) -> float:
        if not check_drv:
            return 1.0
        f = 1.0
        if req_r_pos > 0.0 and kappa > 0.0:
            f = min(f, 1.0 - req_r_pos * kappa)
        if req_r_neg > 0.0 and kappa < 0.0:
            f = min(f, 1.0 + req_r_neg * kappa)
        return f

    geom_xml: list[str] = []
    s_cum = 0.0
    road_min_factor = 1.0
    road_min_drv = 1.0

    for i in range(n - 1):
        x0, y0 = clean[i]
        x1, y1 = clean[i + 1]
        dx = x1 - x0
        dy = y1 - y0
        chord = math.hypot(dx, dy)
        if chord < 0.02:
            continue

        tx0, ty0 = tangents[i]
        tx1, ty1 = tangents[i + 1]
        hdg0 = math.atan2(ty0, tx0)
        hdg1 = math.atan2(ty1, tx1)
        chord_hdg = math.atan2(dy, dx)

        d_start = abs(_wrap_angle(hdg0 - chord_hdg))
        d_end = abs(_wrap_angle(hdg1 - chord_hdg))

        # Truly collinear (< 0.03 deg = < 5 mm at 10 m offset) or extreme corner (> 72 deg kink):
        # emit <line/>. Keeping the straightness threshold tight (0.0005 rad instead of 0.015 rad)
        # prevents discarding pinned G1 seam tangents and eliminates wedge cracks across lanes/sidewalks.
        if (d_start < 0.0005 and d_end < 0.0005) or d_start > 1.25 or d_end > 1.25:
            geom_xml.append(
                f'            <geometry s="{s_cum:.6f}" x="{x0:.6f}" y="{y0:.6f}" '
                f'hdg="{chord_hdg:.8f}" length="{chord:.6f}"><line /></geometry>'
            )
            s_cum += chord
            continue

        # Local frame at (x0, y0) aligned with hdg0
        cos0 = math.cos(hdg0)
        sin0 = math.sin(hdg0)
        u1 = dx * cos0 + dy * sin0
        v1 = -dx * sin0 + dy * cos0

        d_hdg = _wrap_angle(hdg1 - hdg0)
        # Circular-arc optimal Hermite speed matches exact circular curvature to < 0.5% up to 60 deg
        t_scale = (2.0 * chord) / max(1.0 + math.cos(0.5 * d_hdg), 0.5)
        tu1 = t_scale * math.cos(d_hdg)
        tv1 = t_scale * math.sin(d_hdg)

        # Cubic Hermite on p in [0, 1]
        bU = t_scale
        cU = 3.0 * u1 - 2.0 * t_scale - tu1
        dU = -2.0 * u1 + t_scale + tu1
        bV = 0.0
        cV = 3.0 * v1 - tv1
        dV = -2.0 * v1 + tv1

        # Check whether cubic Hermite curvature would fold an active lane offset curve
        # or exceed driving-lane turning-radius bounds. If so, solve an exact minimax G1 biarc
        # (<arc>) preserving identical endpoints & tangents with constant curvature per half-segment.
        use_biarc = False
        biarc_elems: list[tuple[float, float, float, float, float | None]] = []
        seg_min_f = 1.0
        seg_min_d = 1.0
        if check_folds or check_drv:
            min_f_hermite = 1.0
            min_d_hermite = 1.0
            for p_chk in (0.0, 0.25, 0.5, 0.75, 1.0):
                du = bU + 2.0 * cU * p_chk + 3.0 * dU * p_chk * p_chk
                dv = 2.0 * cV * p_chk + 3.0 * dV * p_chk * p_chk
                ddu = 2.0 * cU + 6.0 * dU * p_chk
                ddv = 2.0 * cV + 6.0 * dV * p_chk
                spd = math.hypot(du, dv)
                k_chk = (du * ddv - dv * ddu) / (spd * spd * spd) if spd > 1e-9 else 0.0
                if check_folds:
                    min_f_hermite = min(min_f_hermite, _min_offset_factor_for_kappa(k_chk))
                if check_drv:
                    min_d_hermite = min(min_d_hermite, _min_drv_factor_for_kappa(k_chk))
            seg_min_f = min_f_hermite
            seg_min_d = min_d_hermite

            if (check_folds and min_f_hermite <= 0.10) or (check_drv and min_d_hermite < 0.0):
                biarc_res = _solve_minimax_biarc(
                    x0,
                    y0,
                    hdg0,
                    x1,
                    y1,
                    hdg1,
                    max_t_left=max_t_left,
                    max_t_right=max_t_right,
                    req_r_pos=req_r_pos,
                    req_r_neg=req_r_neg,
                )
                if biarc_res is not None:
                    b_ff, b_df, b_el = biarc_res
                    accept_biarc = False
                    if check_folds and min_f_hermite <= 0.10:
                        accept_biarc = b_ff > min_f_hermite + 0.02
                    elif check_drv and min_d_hermite < 0.0:
                        accept_biarc = (not check_folds or b_ff >= 0.12) and (b_df > min_d_hermite + 0.03)
                    if accept_biarc:
                        use_biarc = True
                        seg_min_f = b_ff
                        seg_min_d = b_df
                        biarc_elems = b_el

        road_min_factor = min(road_min_factor, seg_min_f)
        road_min_drv = min(road_min_drv, seg_min_d)

        if use_biarc:
            for sx, sy, sh, elen, curv in biarc_elems:
                if curv is None:
                    geom_xml.append(
                        f'            <geometry s="{s_cum:.6f}" x="{sx:.6f}" y="{sy:.6f}" '
                        f'hdg="{sh:.8f}" length="{elen:.6f}"><line /></geometry>'
                    )
                else:
                    geom_xml.append(
                        f'            <geometry s="{s_cum:.6f}" x="{sx:.6f}" y="{sy:.6f}" '
                        f'hdg="{sh:.8f}" length="{elen:.6f}">'
                        f'<arc curvature="{curv:.10f}" /></geometry>'
                    )
                s_cum += elen
            continue

        # Accurate arc length via 4-point Gauss-Legendre quadrature
        arc_len = 0.0
        for p, w in zip(_GL4_X, _GL4_W):
            du = bU + 2.0 * cU * p + 3.0 * dU * p * p
            dv = bV + 2.0 * cV * p + 3.0 * dV * p * p
            arc_len += w * math.hypot(du, dv)
        arc_len = max(chord, arc_len)

        geom_xml.append(
            f'            <geometry s="{s_cum:.6f}" x="{x0:.6f}" y="{y0:.6f}" '
            f'hdg="{hdg0:.8f}" length="{arc_len:.6f}">'
            f'<paramPoly3 aU="0" bU="{bU:.8f}" cU="{cU:.8f}" dU="{dU:.8f}" '
            f'aV="0" bV="0" cV="{cV:.8f}" dV="{dV:.8f}" pRange="normalized" />'
            f'</geometry>'
        )
        s_cum += arc_len

    return s_cum, geom_xml, road_min_factor, road_min_drv


def _fit_planview_xml(
    pts: Sequence[tuple[float, float]],
    start_tangent: tuple[float, float] | None = None,
    end_tangent: tuple[float, float] | None = None,
    max_t_left: float = 0.0,
    max_t_right: float = 0.0,
    req_r_pos: float = 0.0,
    req_r_neg: float = 0.0,
    max_drivability_dev: float = 0.60,
) -> tuple[float, list[str]]:
    """
    Converts an ENU polyline into G1-continuous OpenDRIVE <planView> <geometry> XML strings.
    Uses <line/> for straight segments, normalized cubic Hermite <paramPoly3> for smooth curves,
    and two-tier curvature relaxation keeping endpoints and seam tangents exact:
      1. Anti-fold safeguard whenever any active lane offset curve would fold (1 - t*kappa <= 0).
      2. Drivability safeguard (within `max_drivability_dev`) whenever a driving lane centre
         would turn tighter than its target minimum vehicle turning radius (`req_r_pos`/`req_r_neg`).
    Returns (total_arc_length, list_of_geometry_xml_strings).
    """
    clean = _dedupe_polyline(pts, eps=0.05)
    if len(clean) < 2:
        return 0.0, []

    # Relax a single short noisy interior vertex right next to a pinned seam endpoint
    # if it introduces a sharp wrong-sign S-jog (e.g. ~10-20 cm lateral jitter 1 m from a
    # junction seam that would otherwise force an offset-curve fold), while preserving endpoints.
    def _relax_pinned_end_sjog(
        poly: list[tuple[float, float]],
        pinned_t: tuple[float, float],
        at_start: bool,
    ) -> list[tuple[float, float]]:
        if len(poly) < 3:
            return poly
        p0, p1, p2 = (poly[0], poly[1], poly[2]) if at_start else (poly[-1], poly[-2], poly[-3])
        c1_dx, c1_dy = p1[0] - p0[0], p1[1] - p0[1]
        c2_dx, c2_dy = p2[0] - p1[0], p2[1] - p1[1]
        l1 = math.hypot(c1_dx, c1_dy)
        l2 = math.hypot(c2_dx, c2_dy)
        if l1 >= 2.5 or l1 < 1e-4 or l2 < 1e-4:
            return poly
        tx, ty = (pinned_t[0], pinned_t[1]) if at_start else (-pinned_t[0], -pinned_t[1])
        h_pin = math.atan2(ty, tx)
        h_c1 = math.atan2(c1_dy, c1_dx)
        h_c2 = math.atan2(c2_dy, c2_dx)
        d1 = _wrap_angle(h_c1 - h_pin)
        d2 = _wrap_angle(h_c2 - h_c1)
        if d1 * d2 >= 0.0 or abs(d1) < math.radians(2.5):
            return poly
        tangent_overshoot = abs(-c1_dx * ty + c1_dy * tx)
        if tangent_overshoot > 0.25:
            return poly
        mdx, mdy = p2[0] - p0[0], p2[1] - p0[1]
        ml = math.hypot(mdx, mdy)
        if ml < 1e-4:
            return poly
        perp_dev = abs(c1_dx * mdy - c1_dy * mdx) / ml
        if perp_dev > 0.40:
            return poly
        return ([poly[0]] + poly[2:]) if at_start else (poly[:-2] + [poly[-1]])

    if start_tangent is not None and len(clean) >= 3:
        clean = _relax_pinned_end_sjog(clean, start_tangent, at_start=True)
    if end_tangent is not None and len(clean) >= 3:
        clean = _relax_pinned_end_sjog(clean, end_tangent, at_start=False)

    # Stage 1: Fit exact OSM vertices untouched
    check_folds = (max_t_left > 0.0) or (max_t_right > 0.0)
    check_drv = (req_r_pos > 0.0) or (req_r_neg > 0.0)

    best_len, best_pv, best_mf, best_md = _fit_planview_core(
        clean,
        start_tangent=start_tangent,
        end_tangent=end_tangent,
        max_t_left=max_t_left,
        max_t_right=max_t_right,
        req_r_pos=req_r_pos,
        req_r_neg=req_r_neg,
    )
    if not best_pv or (not check_folds and not check_drv) or len(clean) < 3:
        return best_len, best_pv

    fold_ok = (not check_folds) or (best_mf >= 0.12)
    drv_ok = (not check_drv) or (best_md >= 0.0)
    if fold_ok and drv_ok:
        return best_len, best_pv

    def _emit_biarc_xml(
        b_elems: Sequence[tuple[float, float, float, float, float | None]]
    ) -> tuple[float, list[str]]:
        s_cum = 0.0
        b_xml: list[str] = []
        for sx, sy, sh, elen, curv in b_elems:
            if curv is None:
                b_xml.append(
                    f'            <geometry s="{s_cum:.6f}" x="{sx:.6f}" y="{sy:.6f}" '
                    f'hdg="{sh:.8f}" length="{elen:.6f}"><line /></geometry>'
                )
            else:
                b_xml.append(
                    f'            <geometry s="{s_cum:.6f}" x="{sx:.6f}" y="{sy:.6f}" '
                    f'hdg="{sh:.8f}" length="{elen:.6f}">'
                    f'<arc curvature="{curv:.10f}" /></geometry>'
                )
            s_cum += elen
        return s_cum, b_xml

    def _laplacian_smooth_pass(
        start_poly: list[tuple[float, float]],
        max_local_dev: float,
        max_iters: int,
        optimize_drv: bool,
    ) -> tuple[float, list[str], float, float, list[tuple[float, float]]]:
        nonlocal best_len, best_pv, best_mf, best_md
        n_p = len(start_poly)
        cur = list(start_poly)
        best_poly = list(start_poly)
        for _ in range(max_iters):
            nxt = [cur[0]]
            for i in range(1, n_p - 1):
                p_prev, p_i, p_next = cur[i - 1], cur[i], cur[i + 1]
                l1 = math.hypot(p_i[0] - p_prev[0], p_i[1] - p_prev[1])
                l2 = math.hypot(p_next[0] - p_i[0], p_next[1] - p_i[1])
                if l1 + l2 < 1e-4:
                    nxt.append(p_i)
                    continue
                tx = (l2 * p_prev[0] + l1 * p_next[0]) / (l1 + l2)
                ty = (l2 * p_prev[1] + l1 * p_next[1]) / (l1 + l2)
                nx = p_i[0] + 0.30 * (tx - p_i[0])
                ny = p_i[1] + 0.30 * (ty - p_i[1])
                ox, oy = clean[i]
                dev = math.hypot(nx - ox, ny - oy)
                if dev > max_local_dev:
                    sc = max_local_dev / dev
                    nx = ox + (nx - ox) * sc
                    ny = oy + (ny - oy) * sc
                nxt.append((nx, ny))
            nxt.append(cur[-1])
            cur = nxt
            c_len, c_pv, c_mf, c_md = _fit_planview_core(
                cur,
                start_tangent=start_tangent,
                end_tangent=end_tangent,
                max_t_left=max_t_left,
                max_t_right=max_t_right,
                req_r_pos=req_r_pos,
                req_r_neg=req_r_neg,
            )
            if not c_pv:
                continue
            if not optimize_drv:
                if c_mf > best_mf:
                    best_len, best_pv, best_mf, best_md = c_len, c_pv, c_mf, c_md
                    best_poly = list(cur)
                    if best_mf >= 0.12:
                        break
            else:
                if (not check_folds or c_mf >= 0.12) and c_md > best_md:
                    best_len, best_pv, best_mf, best_md = c_len, c_pv, c_mf, c_md
                    best_poly = list(cur)
                    if best_md >= 0.0:
                        break
        return best_len, best_pv, best_mf, best_md, best_poly

    n = len(clean)
    best_poly = list(clean)

    # Pass A: Anti-fold safeguard (when any lane offset curve folds: best_mf < 0.12)
    if check_folds and best_mf < 0.12:
        _, _, _, _, best_poly = _laplacian_smooth_pass(
            clean, max_local_dev=0.65, max_iters=28, optimize_drv=False
        )
        if best_mf < 0.12:
            t_st_eff, t_en_eff = _planview_end_tangents(best_pv, clean)
            h0 = (
                math.atan2(start_tangent[1], start_tangent[0])
                if start_tangent is not None
                else math.atan2(t_st_eff[1], t_st_eff[0])
            )
            h1 = (
                math.atan2(end_tangent[1], end_tangent[0])
                if end_tangent is not None
                else math.atan2(t_en_eff[1], t_en_eff[0])
            )
            biarc_res = _solve_minimax_biarc(
                clean[0][0],
                clean[0][1],
                h0,
                clean[-1][0],
                clean[-1][1],
                h1,
                max_t_left=max_t_left,
                max_t_right=max_t_right,
                req_r_pos=req_r_pos,
                req_r_neg=req_r_neg,
            )
            if biarc_res is not None and biarc_res[0] > best_mf + 0.02:
                b_mf, b_md, b_elems = biarc_res
                cum = [0.0]
                for i in range(1, n):
                    cum.append(cum[-1] + math.hypot(clean[i][0] - clean[i - 1][0], clean[i][1] - clean[i - 1][1]))
                tot_c = max(cum[-1], 1e-6)
                b_pts = _sample_biarc_points(b_elems, [c / tot_c for c in cum])
                max_dev = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(clean, b_pts))
                if max_dev <= 2.2:
                    for lam in (0.25, 0.50, 0.75):
                        blended = [
                            ((1.0 - lam) * a[0] + lam * b[0], (1.0 - lam) * a[1] + lam * b[1])
                            for a, b in zip(clean, b_pts)
                        ]
                        blended[0], blended[-1] = clean[0], clean[-1]
                        c_len, c_pv, c_mf, c_md = _fit_planview_core(
                            blended,
                            start_tangent=start_tangent,
                            end_tangent=end_tangent,
                            max_t_left=max_t_left,
                            max_t_right=max_t_right,
                            req_r_pos=req_r_pos,
                            req_r_neg=req_r_neg,
                        )
                        if c_pv and c_mf > best_mf:
                            best_len, best_pv, best_mf, best_md = c_len, c_pv, c_mf, c_md
                            best_poly = blended
                            if best_mf >= 0.12:
                                break
                    if best_mf < 0.12 and b_mf > best_mf + 0.02:
                        return _emit_biarc_xml(b_elems)

    # Pass B: Drivability safeguard (when lane polygons are non-folding, but a driving lane
    # centre turns tighter than the target minimum vehicle turning radius: best_md < 0.0).
    # Strictly bounded within `max_drivability_dev` so roads stay inside their intersection footprint.
    if check_drv and (not check_folds or best_mf >= 0.12) and best_md < 0.0 and max_drivability_dev > 0.01:
        local_drv_cap = min(0.50, max_drivability_dev)
        _, _, _, _, best_poly = _laplacian_smooth_pass(
            best_poly, max_local_dev=local_drv_cap, max_iters=20, optimize_drv=True
        )
        if best_md < 0.0:
            t_st_eff, t_en_eff = _planview_end_tangents(best_pv, clean)
            h0 = (
                math.atan2(start_tangent[1], start_tangent[0])
                if start_tangent is not None
                else math.atan2(t_st_eff[1], t_st_eff[0])
            )
            h1 = (
                math.atan2(end_tangent[1], end_tangent[0])
                if end_tangent is not None
                else math.atan2(t_en_eff[1], t_en_eff[0])
            )
            biarc_res = _solve_minimax_biarc(
                clean[0][0],
                clean[0][1],
                h0,
                clean[-1][0],
                clean[-1][1],
                h1,
                max_t_left=max_t_left,
                max_t_right=max_t_right,
                req_r_pos=req_r_pos,
                req_r_neg=req_r_neg,
            )
            if biarc_res is not None:
                b_mf, b_md, b_elems = biarc_res
                if (not check_folds or b_mf >= 0.12) and b_md > best_md + 0.02:
                    cum = [0.0]
                    for i in range(1, n):
                        cum.append(cum[-1] + math.hypot(clean[i][0] - clean[i - 1][0], clean[i][1] - clean[i - 1][1]))
                    tot_c = max(cum[-1], 1e-6)
                    b_pts = _sample_biarc_points(b_elems, [c / tot_c for c in cum])
                    max_dev = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(clean, b_pts))
                    for lam in (0.25, 0.50, 0.75):
                        if lam * max_dev > max_drivability_dev + 1e-6:
                            continue
                        blended = [
                            ((1.0 - lam) * a[0] + lam * b[0], (1.0 - lam) * a[1] + lam * b[1])
                            for a, b in zip(clean, b_pts)
                        ]
                        blended[0], blended[-1] = clean[0], clean[-1]
                        c_len, c_pv, c_mf, c_md = _fit_planview_core(
                            blended,
                            start_tangent=start_tangent,
                            end_tangent=end_tangent,
                            max_t_left=max_t_left,
                            max_t_right=max_t_right,
                            req_r_pos=req_r_pos,
                            req_r_neg=req_r_neg,
                        )
                        if c_pv and (not check_folds or c_mf >= 0.12) and c_md > best_md:
                            best_len, best_pv, best_mf, best_md = c_len, c_pv, c_mf, c_md
                            if best_md >= 0.0:
                                return best_len, best_pv
                    if max_dev <= max_drivability_dev + 1e-6 and b_md > best_md + 0.02:
                        return _emit_biarc_xml(b_elems)

    return best_len, best_pv


def _project_point_to_polyline_s(
    pt: tuple[float, float],
    poly: Sequence[tuple[float, float]],
) -> float:
    """Projects a 2D point onto a polyline and returns arc-length distance `s` from poly[0]."""
    if len(poly) < 2:
        return 0.0
    px, py = pt
    cum_s = 0.0
    best_d2 = float("inf")
    best_s = 0.0
    for i in range(len(poly) - 1):
        ax, ay = poly[i]
        bx, by = poly[i + 1]
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        seg_l = math.sqrt(l2)
        if l2 < 1e-12:
            continue
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
        qx, qy = ax + t * dx, ay + t * dy
        d2 = (px - qx) * (px - qx) + (py - qy) * (py - qy)
        if d2 < best_d2:
            best_d2 = d2
            best_s = cum_s + t * seg_l
        cum_s += seg_l
    return best_s


def _build_partial_roadmark_segments(
    partial_segs_enu: Sequence[tuple[list[tuple[float, float]], dict[str, str]]],
    ref_pts: Sequence[tuple[float, float]],
    road_len: float,
) -> list[tuple[float, float, str, str]]:
    """
    Converts HERE partial boundary marking segment ways (`here:boundary` children of a
    `marking:source=partial` divider) into a sorted, non-overlapping list of
    `(s_start, s_end, odr_type, odr_color)` intervals covering `[0.0, road_len]`.
    Unpainted gaps between painted sub-segments receive explicit `type="none"` entries.
    """
    raw_spans: list[tuple[float, float, str, str]] = []
    for seg_pts, seg_tags in partial_segs_enu:
        if len(seg_pts) < 2:
            continue
        mk, col = _map_road_marking(seg_tags.get("road_marking", ""), seg_tags.get("marking:colour", ""))
        if mk == "none":
            continue
        sa = _project_point_to_polyline_s(seg_pts[0], ref_pts)
        sb = _project_point_to_polyline_s(seg_pts[-1], ref_pts)
        s0 = max(0.0, min(road_len, min(sa, sb)))
        s1 = max(0.0, min(road_len, max(sa, sb)))
        if s1 - s0 >= 0.15:
            raw_spans.append((s0, s1, mk, col))

    if not raw_spans:
        return []

    raw_spans.sort(key=lambda item: (item[0], -item[1]))
    # Merge/trim overlapping spans and fill gaps with explicit "none"
    out: list[tuple[float, float, str, str]] = []
    cur = 0.0
    for s0, s1, mk, col in raw_spans:
        if s1 <= cur + 0.05:
            continue
        if s0 > cur + 0.15:
            out.append((cur, s0, "none", "white"))
            cur = s0
        else:
            s0 = cur
        if out and out[-1][2] == mk and out[-1][3] == col and abs(out[-1][1] - s0) <= 0.15:
            prev = out[-1]
            out[-1] = (prev[0], max(prev[1], s1), mk, col)
        else:
            out.append((s0, s1, mk, col))
        cur = max(cur, s1)
    if cur < road_len - 0.15:
        out.append((cur, road_len, "none", "white"))
    return out


def _map_road_marking(raw_marking: str, raw_color: str) -> tuple[str, str]:
    m = raw_marking.strip().lower()
    if "double" in m and "solid" in m:
        odr_type = "solid solid"
    elif "dashed" in m or "broken" in m:
        odr_type = "broken"
    elif "solid" in m:
        odr_type = "solid"
    elif "none" in m or not m:
        odr_type = "none"
    else:
        odr_type = "solid"

    c = raw_color.strip().lower()
    odr_color = "yellow" if "yellow" in c else "white"
    return odr_type, odr_color


def _parse_maxspeed_kph(tags: dict[str, str]) -> float | None:
    raw = tags.get("maxspeed") or tags.get("here:maxspeed:posted") or ""
    raw = raw.strip().lower().replace("km/h", "").replace("kph", "").strip()
    if not raw:
        return None
    try:
        val = float(raw.split(";")[0].strip())
        if 5.0 <= val <= 200.0:
            return val
    except ValueError:
        pass
    return None


def _segments_intersect_2d(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    def _ccw(p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]) -> float:
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

    d1 = _ccw(a, c, d)
    d2 = _ccw(b, c, d)
    d3 = _ccw(a, b, c)
    d4 = _ccw(a, b, d)
    return ((d1 > 1e-6 and d2 < -1e-6) or (d1 < -1e-6 and d2 > 1e-6)) and (
        (d3 > 1e-6 and d4 < -1e-6) or (d3 < -1e-6 and d4 > 1e-6)
    )


def _polylines_cross_at_angle(
    p1: Sequence[tuple[float, float]],
    p2: Sequence[tuple[float, float]],
    min_angle_rad: float = math.radians(20.0),
) -> bool:
    for i in range(len(p1) - 1):
        a, b = p1[i], p1[i + 1]
        ang1 = math.atan2(b[1] - a[1], b[0] - a[0])
        for j in range(len(p2) - 1):
            c, d = p2[j], p2[j + 1]
            if _segments_intersect_2d(a, b, c, d):
                ang2 = math.atan2(d[1] - c[1], d[0] - c[0])
                diff = abs(ang1 - ang2) % math.pi
                diff = min(diff, math.pi - diff)
                if diff >= min_angle_rad:
                    return True
    return False


# =============================================================================
# Clipped SD Fallback Helpers
# =============================================================================

def _build_hd_segment_grid(
    hd_driving_polylines: Sequence[Sequence[tuple[float, float]]],
    cell_size: float = 25.0,
) -> dict[tuple[int, int], list[tuple[float, float, float, float, float, float, float, float, float]]]:
    grid: dict[tuple[int, int], list[tuple[float, float, float, float, float, float, float, float, float]]] = defaultdict(list)
    for pts in hd_driving_polylines:
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            dx, dy = x1 - x0, y1 - y0
            L = math.hypot(dx, dy)
            if L < 1e-4:
                continue
            ang = math.atan2(dy, dx)
            seg = (x0, y0, x1, y1, dx, dy, L, L * L, ang)
            cx0 = int(math.floor(min(x0, x1) / cell_size))
            cx1 = int(math.floor(max(x0, x1) / cell_size))
            cy0 = int(math.floor(min(y0, y1) / cell_size))
            cy1 = int(math.floor(max(y0, y1) / cell_size))
            for cx in range(cx0, cx1 + 1):
                for cy in range(cy0, cy1 + 1):
                    grid[(cx, cy)].append(seg)
    return grid


def _point_covered_by_hd(
    px: float,
    py: float,
    heading: float,
    hd_grid: dict[tuple[int, int], list[tuple[float, float, float, float, float, float, float, float, float]]],
    cell_size: float = 25.0,
    max_dist: float = 18.0,
    max_angle_rad: float = math.radians(35.0),
    hard_asphalt_dist: float = 9.0,
    max_long_overshoot: float = 0.35,
    crossing_only: bool = False,
) -> bool:
    cx = int(math.floor(px / cell_size))
    cy = int(math.floor(py / cell_size))
    wide_angle_rad = math.radians(20.0)
    for gx in (cx - 1, cx, cx + 1):
        for gy in (cy - 1, cy, cy + 1):
            for x0, y0, x1, y1, dx, dy, L, l2, sang in hd_grid.get((gx, gy), ()):
                s_proj = ((px - x0) * dx + (py - y0) * dy) / L
                if s_proj < 0.0:
                    d_long = -s_proj
                elif s_proj > L:
                    d_long = s_proj - L
                else:
                    d_long = 0.0
                d_perp = abs((px - x0) * (-dy) + (py - y0) * dx) / L
                d_euclid = math.hypot(d_long, d_perp)

                ad = abs(heading - sang) % math.pi
                ad = min(ad, math.pi - ad)
                is_parallel = ad <= max_angle_rad

                if is_parallel:
                    if crossing_only:
                        # Still prevent direct asphalt overlap right on top of HD segment
                        if d_long <= 0.0 and d_perp <= hard_asphalt_dist:
                            return True
                    else:
                        # Parallel SD duplicate:
                        # - Same carriageway (d_perp <= 8 m): suppress alongside HD + 0.35 m
                        # - Wide dual-carriageway (8..18 m): require strict alignment (<= 20 deg)
                        #   and d_long == 0 so oblique curved junction turns across the road
                        #   never cast a shadow past the HD tile boundary.
                        if d_perp <= 8.0 and d_long <= max_long_overshoot:
                            return True
                        if d_perp <= max_dist and d_long <= 0.0 and ad <= wide_angle_rad:
                            return True
                else:
                    # Crossing/perpendicular SD road: hard HD-priority guard keeps it clear of
                    # HD driving asphalt from any approach angle, without projecting a 9 m
                    # longitudinal bubble past the open end of a curved junction turn.
                    if d_euclid <= hard_asphalt_dist and d_long <= 4.5:
                        return True
    return False


def _extract_uncovered_sd_subways(
    sd_ways: Sequence[tuple[str, list[str], list[tuple[float, float]], dict[str, str]]],
    nodes_latlon: dict[str, tuple[float, float]],
    hd_grid: dict[tuple[int, int], list[tuple[float, float, float, float, float, float, float, float, float]]],
    min_subway_len: float = 15.0,
    subdivide_step: float = 2.0,
) -> tuple[list[tuple[str, list[str], dict[str, str]]], dict[str, int]]:
    """
    Filters and clips vehicular SD ways against HD coverage with 2 m sub-segment
    precision. Drops fully covered SD ways and splits partially covered ways cleanly
    at the HD boundary (synthesizing interpolated boundary nodes into `nodes_latlon`)
    so ZERO SD fallback segments encroach on HD road asphalt while collinear SD
    continuations abut HD coverage boundaries without large gaps.
    """
    kept_subways: list[tuple[str, list[str], dict[str, str]]] = []
    stats = {"sd_total": len(sd_ways), "sd_dropped_covered": 0, "sd_partial_clipped": 0, "sd_kept_full": 0, "sd_subways_emitted": 0}
    next_synth_nid = 900_000_000

    for wid, nd_refs, pts, tags in sd_ways:
        n_segs = len(pts) - 1
        if n_segs < 1:
            continue

        # Subdivide polyline into <= subdivide_step sub-segments while preserving original OSM node IDs
        dense_nids: list[str] = [nd_refs[0]]
        dense_pts: list[tuple[float, float]] = [pts[0]]
        for i in range(n_segs):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            L = math.hypot(x1 - x0, y1 - y0)
            if L <= subdivide_step:
                dense_nids.append(nd_refs[i + 1])
                dense_pts.append(pts[i + 1])
            else:
                la0, lo0 = nodes_latlon[nd_refs[i]]
                la1, lo1 = nodes_latlon[nd_refs[i + 1]]
                n_sub = int(math.ceil(L / subdivide_step))
                for k in range(1, n_sub):
                    t = k / n_sub
                    snid = str(next_synth_nid)
                    next_synth_nid += 1
                    nodes_latlon[snid] = (la0 + t * (la1 - la0), lo0 + t * (lo1 - lo0))
                    dense_nids.append(snid)
                    dense_pts.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
                dense_nids.append(nd_refs[i + 1])
                dense_pts.append(pts[i + 1])

        dn_segs = len(dense_pts) - 1
        seg_covered: list[bool] = []
        for i in range(dn_segs):
            x0, y0 = dense_pts[i]
            x1, y1 = dense_pts[i + 1]
            L = math.hypot(x1 - x0, y1 - y0)
            if L < 1e-3:
                seg_covered.append(True)
                continue
            ang = math.atan2(y1 - y0, x1 - x0)
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            # Midpoint checks both parallel + crossing coverage; endpoints enforce the crossing
            # & direct-overlap guard so crossing side-streets stop cleanly outside HD curbs while
            # collinear continuations meet HD tile boundaries within ~1-2 m.
            cov = (
                _point_covered_by_hd(mx, my, ang, hd_grid)
                or _point_covered_by_hd(x0, y0, ang, hd_grid, crossing_only=True)
                or _point_covered_by_hd(x1, y1, ang, hd_grid, crossing_only=True)
            )
            seg_covered.append(cov)

        cov_count = sum(1 for c in seg_covered if c)
        if cov_count == dn_segs:
            stats["sd_dropped_covered"] += 1
            continue
        if cov_count == 0:
            if _polyline_length(pts) >= min_subway_len:
                kept_subways.append((wid, list(nd_refs), dict(tags)))
                stats["sd_kept_full"] += 1
                stats["sd_subways_emitted"] += 1
            else:
                stats["sd_dropped_covered"] += 1
            continue

        # Partially covered: extract contiguous uncovered runs of length >= min_subway_len
        emitted_here = 0
        run_start: int | None = None
        for i in range(dn_segs + 1):
            is_uncov = (i < dn_segs) and (not seg_covered[i])
            if is_uncov and run_start is None:
                run_start = i
            elif (not is_uncov) and run_start is not None:
                run_pts = dense_pts[run_start : i + 1]
                if _polyline_length(run_pts) >= min_subway_len:
                    sub_id = f"{wid}0{emitted_here}" if emitted_here > 0 else wid
                    kept_subways.append((sub_id, list(dense_nids[run_start : i + 1]), dict(tags)))
                    emitted_here += 1
                    stats["sd_subways_emitted"] += 1
                run_start = None
        if emitted_here > 0:
            stats["sd_partial_clipped"] += 1
        else:
            stats["sd_dropped_covered"] += 1

    return kept_subways, stats


def _compile_sd_fallback_fragments(
    kept_subways: Sequence[tuple[str, list[str], dict[str, str]]],
    nodes_latlon: dict[str, tuple[float, float]],
    hd_georef: str,
    hd_project_fn: Callable[[float, float], tuple[float, float]],
    id_offset_roads: int,
    id_offset_junctions: int,
) -> tuple[list[str], list[str], int]:
    """
    Compiles uncovered SD sub-ways via carla.Osm2Odr.convert() and re-projects their
    <road> and <junction> XML elements into the HD OpenDRIVE coordinate frame and ID space.
    """
    if not kept_subways or carla is None:
        return [], [], 0

    used_nids: set[str] = set()
    for _, nds, _ in kept_subways:
        used_nids.update(nds)

    lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<osm version="0.6">']
    for nid in used_nids:
        lat, lon = nodes_latlon[nid]
        lines.append(f'  <node id="{nid}" lat="{lat:.8f}" lon="{lon:.8f}" />')
    for idx, (wid, nds, tags) in enumerate(kept_subways, start=1):
        lines.append(f'  <way id="{idx}">')
        for nid in nds:
            lines.append(f'    <nd ref="{nid}" />')
        for k, v in tags.items():
            lines.append(f'    <tag k="{xml_escape(k)}" v="{xml_escape(v)}" />')
        lines.append("  </way>")
    lines.append("</osm>")
    filtered_osm = "\n".join(lines)

    try:
        settings = carla.Osm2OdrSettings()
        settings.center_map = True
        settings.generate_traffic_lights = False
        settings.all_junctions_with_traffic_lights = False
        settings.default_lane_width = 3.5
        settings.default_sidewalk_width = 2.0
        sd_xodr = carla.Osm2Odr.convert(filtered_osm, settings)
        sd_root = ET.fromstring(sd_xodr)
    except Exception:
        return [], [], 0

    # Compute exact translation from SD osm2odr origin -> HD ENU origin using geoReference
    sd_header = sd_root.find("header")
    sd_georef = sd_header.findtext("geoReference") if sd_header is not None else ""
    dx_shift, dy_shift = 0.0, 0.0
    if sd_georef:
        import re
        m_lat = re.search(r"\+lat_0=([-\d.]+)", sd_georef)
        m_lon = re.search(r"\+lon_0=([-\d.]+)", sd_georef)
        if m_lat and m_lon:
            sd_lat0 = float(m_lat.group(1))
            sd_lon0 = float(m_lon.group(1))
            dx_shift, dy_shift = hd_project_fn(sd_lat0, sd_lon0)

    road_id_map: dict[str, str] = {}
    junc_id_map: dict[str, str] = {}
    next_r = id_offset_roads
    next_j = id_offset_junctions

    for r in sd_root.findall("road"):
        old_id = r.get("id", "")
        if old_id and old_id not in road_id_map:
            road_id_map[old_id] = str(next_r)
            next_r += 1
    for j in sd_root.findall("junction"):
        old_id = j.get("id", "")
        if old_id and old_id not in junc_id_map:
            junc_id_map[old_id] = str(next_j)
            next_j += 1

    road_xmls: list[str] = []
    junc_xmls: list[str] = []

    for r in sd_root.findall("road"):
        old_rid = r.get("id", "")
        r.set("id", road_id_map.get(old_rid, old_rid))
        old_jid = r.get("junction", "-1")
        if old_jid != "-1" and old_jid in junc_id_map:
            r.set("junction", junc_id_map[old_jid])

        link = r.find("link")
        if link is not None:
            for tag_name in ("predecessor", "successor"):
                el = link.find(tag_name)
                if el is not None:
                    et = el.get("elementType", "")
                    eid = el.get("elementId", "")
                    if et == "road" and eid in road_id_map:
                        el.set("elementId", road_id_map[eid])
                    elif et == "junction" and eid in junc_id_map:
                        el.set("elementId", junc_id_map[eid])

        pv = r.find("planView")
        if pv is not None:
            for g in pv.findall("geometry"):
                gx = float(g.get("x", "0")) + dx_shift
                gy = float(g.get("y", "0")) + dy_shift
                g.set("x", f"{gx:.6f}")
                g.set("y", f"{gy:.6f}")

            # Center standalone one-way SD corridor roads around their OSM centerline.
            # carla.Osm2Odr hangs all right-hand driving lanes (-1..-K) strictly to the
            # right of the OSM way with zero laneOffset, shifting one-way carriageways
            # outward by half their total driving width (~3.5 m for 2 lanes).
            has_link = link is not None and (
                link.find("predecessor") is not None or link.find("successor") is not None
            )
            if r.get("junction", "-1") == "-1" and not has_link:
                lanes_el = r.find("lanes")
                ls0 = lanes_el.find("laneSection") if lanes_el is not None else None
                if ls0 is not None:
                    left_el = ls0.find("left")
                    right_el = ls0.find("right")
                    l_drv = (
                        [ln for ln in left_el.findall("lane") if ln.get("type") == "driving"]
                        if left_el is not None
                        else []
                    )
                    r_drv = (
                        [ln for ln in right_el.findall("lane") if ln.get("type") == "driving"]
                        if right_el is not None
                        else []
                    )
                    if r_drv and not l_drv:
                        tot_drv_w = 0.0
                        for ln in r_drv:
                            w_el = ln.find("width")
                            tot_drv_w += float(w_el.get("a", "3.5")) if w_el is not None else 3.5
                        geoms = pv.findall("geometry")
                        if tot_drv_w > 0.5 and geoms:
                            raw_pts: list[tuple[float, float]] = [
                                (float(g.get("x", "0")), float(g.get("y", "0"))) for g in geoms
                            ]
                            lg = geoms[-1]
                            lx = float(lg.get("x", "0"))
                            ly = float(lg.get("y", "0"))
                            lhdg = float(lg.get("hdg", "0"))
                            llen = float(lg.get("length", "0"))
                            pp3 = lg.find("paramPoly3")
                            if pp3 is not None and pp3.get("pRange", "normalized") == "normalized":
                                u1 = (
                                    float(pp3.get("aU", "0"))
                                    + float(pp3.get("bU", "0"))
                                    + float(pp3.get("cU", "0"))
                                    + float(pp3.get("dU", "0"))
                                )
                                v1 = (
                                    float(pp3.get("aV", "0"))
                                    + float(pp3.get("bV", "0"))
                                    + float(pp3.get("cV", "0"))
                                    + float(pp3.get("dV", "0"))
                                )
                                ex = lx + u1 * math.cos(lhdg) - v1 * math.sin(lhdg)
                                ey = ly + u1 * math.sin(lhdg) + v1 * math.cos(lhdg)
                            else:
                                ex = lx + llen * math.cos(lhdg)
                                ey = ly + llen * math.sin(lhdg)
                            raw_pts.append((ex, ey))
                            shifted_pts = _offset_polyline_left(raw_pts, +0.5 * tot_drv_w)
                            new_len, new_pv_xml = _fit_planview_xml(shifted_pts)
                            if new_len >= 0.30 and new_pv_xml:
                                pv.clear()
                                for g_xml in new_pv_xml:
                                    pv.append(ET.fromstring(g_xml.strip()))
                                r.set("length", f"{new_len:.6f}")

        # Strip sidewalks inside SD junctions
        if r.get("junction", "-1") != "-1":
            lanes_el = r.find("lanes")
            if lanes_el is not None:
                for ls in lanes_el.findall("laneSection"):
                    for side in ("left", "right"):
                        side_el = ls.find(side)
                        if side_el is not None:
                            for ln in list(side_el.findall("lane")):
                                if ln.get("type") == "sidewalk":
                                    side_el.remove(ln)

        road_xmls.append("    " + ET.tostring(r, encoding="unicode"))

    for j in sd_root.findall("junction"):
        old_jid = j.get("id", "")
        j.set("id", junc_id_map.get(old_jid, old_jid))
        for conn in j.findall("connection"):
            ir = conn.get("incomingRoad", "")
            cr = conn.get("connectingRoad", "")
            if ir in road_id_map:
                conn.set("incomingRoad", road_id_map[ir])
            if cr in road_id_map:
                conn.set("connectingRoad", road_id_map[cr])
        junc_xmls.append("    " + ET.tostring(j, encoding="unicode"))

    return road_xmls, junc_xmls, len(road_xmls)


# =============================================================================
# Main HD-First + Clipped-SD OpenDRIVE Compiler
# =============================================================================

def _lanes_curvature_bounds(
    left_lanes: Sequence[_HdLaneSpec],
    right_lanes: Sequence[_HdLaneSpec],
    min_turn_radius: float = 4.5,
) -> tuple[float, float, float, float]:
    """
    Computes (max_t_left, max_t_right, req_r_pos, req_r_neg) from ordered inner-to-outer
    left/right lane lists.
      - max_t_left / max_t_right: full active non-sidewalk lateral extent (including
        `type="none"` spacer lanes) used by the anti-fold guard (1 - t*kappa >= 0.12).
      - req_r_pos / req_r_neg: minimum reference-line turning radius for positive (left)
        and negative (right) curvature so every driving-lane centreline achieves
        R_lc >= min_turn_radius (when min_turn_radius > 0).
    """
    max_t_left = sum(max(ln.width_start, ln.width_end) for ln in left_lanes if ln.odr_type != "sidewalk")
    max_t_right = sum(max(ln.width_start, ln.width_end) for ln in right_lanes if ln.odr_type != "sidewalk")
    if min_turn_radius <= 0.0:
        return (max_t_left, max_t_right, 0.0, 0.0)

    req_r_pos = (max_t_left / 0.88) if max_t_left > 0.0 else 0.0
    req_r_neg = (max_t_right / 0.88) if max_t_right > 0.0 else 0.0

    t_acc = 0.0
    for ln in left_lanes:
        if ln.odr_type == "sidewalk":
            continue
        w = max(ln.width_start, ln.width_end)
        if ln.odr_type == "driving":
            t_c = t_acc + 0.5 * w
            req_r_pos = max(req_r_pos, t_c + min_turn_radius)
            req_r_neg = max(req_r_neg, max(min_turn_radius - t_c, 1.5))
        t_acc += w

    t_acc = 0.0
    for ln in right_lanes:
        if ln.odr_type == "sidewalk":
            continue
        w = max(ln.width_start, ln.width_end)
        if ln.odr_type == "driving":
            t_c = t_acc + 0.5 * w
            req_r_neg = max(req_r_neg, t_c + min_turn_radius)
            req_r_pos = max(req_r_pos, max(min_turn_radius - t_c, 1.5))
        t_acc += w

    return (max_t_left, max_t_right, req_r_pos, req_r_neg)


def convert_hdlm_osm_to_xodr(
    osm_xml_or_path: str | Path,
    include_sd_fallback: bool = True,
    add_corridor_sidewalks: bool = True,
    default_sidewalk_width: float = 2.0,
    curb_gutter_buffer_width: float = 0.38,
    synthesize_unmarked_dividers: bool = True,
    min_turn_radius: float = 4.5,
    max_drivability_dev: float = 0.60,
) -> tuple[str, dict[str, Any]]:
    """
    Compiles a HERE HDLM-enriched OSM file into an OpenDRIVE 1.4 XML string.
    Returns (xodr_xml, stats_dict).
    """
    if isinstance(osm_xml_or_path, Path) or (
        isinstance(osm_xml_or_path, str) and not osm_xml_or_path.strip().startswith("<")
    ):
        root = ET.parse(str(osm_xml_or_path)).getroot()
    else:
        root = ET.fromstring(osm_xml_or_path)

    # 1. Collect all nodes (including real `ele` elevation tags when present)
    nodes_latlon: dict[str, tuple[float, float]] = {}
    nodes_ele: dict[str, float] = {}
    for n in root.findall("node"):
        nid = n.get("id")
        lat = n.get("lat")
        lon = n.get("lon")
        if nid and lat and lon:
            nodes_latlon[nid] = (float(lat), float(lon))
            for t in n.findall("tag"):
                if t.get("k") == "ele":
                    try:
                        nodes_ele[nid] = float(t.get("v", ""))
                    except ValueError:
                        pass
                    break

    has_real_ele = False
    z_ref = 0.0
    if len(nodes_ele) >= 10:
        sorted_eles = sorted(nodes_ele.values())
        if (sorted_eles[-1] - sorted_eles[0]) >= 0.15:
            has_real_ele = True
            z_ref = round(sorted_eles[len(sorted_eles) // 2], 3)

    def _node_zs(nd_refs: Sequence[str]) -> list[float]:
        if not has_real_ele:
            return [0.0] * len(nd_refs)
        raw: list[float | None] = [
            (nodes_ele[r] - z_ref) if r in nodes_ele else None for r in nd_refs
        ]
        # Fill any missing interior/end nodes by nearest valid neighbor
        valid_idx = [i for i, v in enumerate(raw) if v is not None]
        if not valid_idx:
            return [0.0] * len(nd_refs)
        out = [0.0] * len(nd_refs)
        for i, v in enumerate(raw):
            if v is not None:
                out[i] = v
            else:
                nearest = min(valid_idx, key=lambda j: abs(j - i))
                out[i] = float(raw[nearest])  # type: ignore[arg-type]
        return out

    # 2. First pass over ways: collect HD lane_groups, lanes, boundaries, partial markings, and vehicular SD ways
    raw_lgs: dict[str, tuple[str, list[str], dict[str, str]]] = {}
    raw_lanes_by_lg: dict[str, list[tuple[str, list[str], dict[str, str]]]] = defaultdict(list)
    raw_bnds_by_lg: dict[str, dict[str, tuple[str, list[str], dict[str, str]]]] = defaultdict(dict)
    raw_partial_marks_by_bnd: dict[str, list[tuple[list[str], dict[str, str]]]] = defaultdict(list)
    raw_sd_ways: list[tuple[str, list[str], dict[str, str]]] = []

    hd_lats: list[float] = []
    hd_lons: list[float] = []

    for w in root.findall("way"):
        wid = w.get("id", "")
        tags = {t.get("k", ""): t.get("v", "") for t in w.findall("tag")}
        nds = [nd.get("ref", "") for nd in w.findall("nd") if nd.get("ref", "") in nodes_latlon]
        if len(nds) < 2:
            continue
        hw = tags.get("highway", "")
        if hw == "lane_group":
            lgid = tags.get("lane_group_id", wid)
            raw_lgs[lgid] = (wid, nds, tags)
            for r in nds:
                hd_lats.append(nodes_latlon[r][0])
                hd_lons.append(nodes_latlon[r][1])
        elif hw == "lane":
            lgid = tags.get("lane_group_id", "")
            if lgid:
                raw_lanes_by_lg[lgid].append((wid, nds, tags))
        elif tags.get("barrier") == "lane_divider":
            lgid = tags.get("lane_group_id", "")
            bidx = tags.get("boundary:index", "")
            if lgid and bidx:
                raw_bnds_by_lg[lgid][bidx] = (wid, nds, tags)
        elif "here:boundary" in tags and "road_marking" in tags:
            bnd_hid = tags.get("here:boundary", "").strip()
            if bnd_hid:
                raw_partial_marks_by_bnd[bnd_hid].append((nds, tags))
        elif hw in VEHICULAR_SD_HIGHWAYS:
            raw_sd_ways.append((wid, nds, tags))

    if not raw_lgs or not hd_lats:
        raise ValueError("No HERE HDLM highway=lane_group ways found in OSM input.")

    # Compute geographic projection origin (center of HD road bbox)
    lat0 = 0.5 * (min(hd_lats) + max(hd_lats))
    lon0 = 0.5 * (min(hd_lons) + max(hd_lons))
    georef, proj_enu = make_odr_enu_projector(lat0, lon0)

    # Project vehicular SD ways once (for both street-name lookup and fallback clipping)
    sd_projected: list[tuple[str, list[str], list[tuple[float, float]], dict[str, str]]] = []
    named_sd_grid: dict[tuple[int, int], list[tuple[float, float, float, float, float, float, float, float, str]]] = defaultdict(list)
    for wid, nds, tags in raw_sd_ways:
        pts = [proj_enu(*nodes_latlon[r]) for r in nds]
        sd_projected.append((wid, nds, pts, tags))
        nm = tags.get("name", "").strip()
        if nm:
            for i in range(len(pts) - 1):
                x0, y0 = pts[i]
                x1, y1 = pts[i + 1]
                dx, dy = x1 - x0, y1 - y0
                L = math.hypot(dx, dy)
                if L < 1e-4:
                    continue
                ang = math.atan2(dy, dx)
                seg = (x0, y0, x1, y1, dx, dy, L * L, ang, nm)
                for cx in range(int(math.floor(min(x0, x1) / 30.0)), int(math.floor(max(x0, x1) / 30.0)) + 1):
                    for cy in range(int(math.floor(min(y0, y1) / 30.0)), int(math.floor(max(y0, y1) / 30.0)) + 1):
                        named_sd_grid[(cx, cy)].append(seg)

    def _lookup_street_name(pts: Sequence[tuple[float, float]]) -> str:
        if len(pts) < 2:
            return ""
        mid = pts[len(pts) // 2]
        ang = math.atan2(pts[-1][1] - pts[0][1], pts[-1][0] - pts[0][0])
        cx, cy = int(math.floor(mid[0] / 30.0)), int(math.floor(mid[1] / 30.0))
        best_d = 22.0
        best_name = ""
        for gx in (cx - 1, cx, cx + 1):
            for gy in (cy - 1, cy, cy + 1):
                for x0, y0, x1, y1, dx, dy, l2, sang, nm in named_sd_grid.get((gx, gy), ()):
                    t = max(0.0, min(1.0, ((mid[0] - x0) * dx + (mid[1] - y0) * dy) / l2))
                    d = math.hypot(mid[0] - (x0 + t * dx), mid[1] - (y0 + t * dy))
                    if d < best_d:
                        ad = abs(ang - sang) % math.pi
                        ad = min(ad, math.pi - ad)
                        if ad <= math.radians(35.0):
                            best_d = d
                            best_name = nm
        return best_name

    # 2b. Recover bare `highway=lane_group` connectors that HERE HDLM exports with 0 child
    # `highway=lane` ways but whose start/end nodes snap directly onto driving-lane endpoints
    # on both sides (e.g. Niederwallstraße <-> Leipziger Straße / Spittelmarkt connectors
    # 49044714997 and 49062217097). Without this recovery, such branching streets terminate in
    # mid-air with a visible hole and missing topology link.
    drv_ends_at_node: dict[str, list[tuple[str, list[str], dict[str, str], str]]] = defaultdict(list)
    drv_starts_at_node: dict[str, list[tuple[str, list[str], dict[str, str], str]]] = defaultdict(list)
    for lgid_k, l_list in raw_lanes_by_lg.items():
        for lwid, lnds, ltags in l_list:
            lt = ltags.get("lane:type", "driving").strip().lower()
            mv = ltags.get("motor_vehicle", "").strip().lower()
            bus_acc = ltags.get("bus", "").strip().lower()
            if lt in DRIVABLE_HD_LANE_TYPES and not (mv == "no" and bus_acc != "yes") and len(lnds) >= 2:
                drv_starts_at_node[lnds[0]].append((lwid, lnds, ltags, lgid_k))
                drv_ends_at_node[lnds[-1]].append((lwid, lnds, ltags, lgid_k))

    synthesized_bare_connectors = 0
    for lgid_b, (lg_wid_b, lg_nds_b, lg_tags_b) in raw_lgs.items():
        if raw_lanes_by_lg.get(lgid_b) or len(lg_nds_b) < 2:
            continue
        pts_b = [proj_enu(*nodes_latlon[r]) for r in lg_nds_b]
        if _polyline_length(pts_b) < 0.5:
            continue
        n0, n1 = lg_nds_b[0], lg_nds_b[-1]

        def _udir(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
            dx, dy = b[0] - a[0], b[1] - a[1]
            L = math.hypot(dx, dy)
            return (dx / L, dy / L) if L > 1e-9 else (1.0, 0.0)

        def _score_bare_dir(
            in_node: str,
            out_node: str,
            dir_pts: list[tuple[float, float]],
        ) -> tuple[float, list[tuple[str, dict[str, str]]], list[str]] | None:
            in_cands = [x for x in drv_ends_at_node.get(in_node, ()) if x[3] != lgid_b]
            out_cands = [x for x in drv_starts_at_node.get(out_node, ()) if x[3] != lgid_b]
            if not in_cands or not out_cands:
                return None
            # Find first/last non-degenerate segment directions of bare connector
            st_dir = _udir(dir_pts[0], dir_pts[1])
            for k_i in range(1, len(dir_pts)):
                if math.hypot(dir_pts[k_i][0] - dir_pts[0][0], dir_pts[k_i][1] - dir_pts[0][1]) >= 0.25:
                    st_dir = _udir(dir_pts[0], dir_pts[k_i])
                    break
            en_dir = _udir(dir_pts[-2], dir_pts[-1])
            for k_i in range(len(dir_pts) - 2, -1, -1):
                if math.hypot(dir_pts[-1][0] - dir_pts[k_i][0], dir_pts[-1][1] - dir_pts[k_i][1]) >= 0.25:
                    en_dir = _udir(dir_pts[k_i], dir_pts[-1])
                    break

            best_in_dot = -2.0
            aligned_in: list[tuple[str, dict[str, str]]] = []
            for lwid_i, lnds_i, ltags_i, _ in in_cands:
                p_prev = proj_enu(*nodes_latlon[lnds_i[-2]])
                p_end = proj_enu(*nodes_latlon[lnds_i[-1]])
                d_in = _udir(p_prev, p_end)
                dot_i = d_in[0] * st_dir[0] + d_in[1] * st_dir[1]
                if dot_i > best_in_dot:
                    best_in_dot = dot_i
                if dot_i > -0.25:
                    aligned_in.append((lwid_i, ltags_i))

            best_out_dot = -2.0
            aligned_out: list[str] = []
            for lwid_o, lnds_o, _ltags_o, _ in out_cands:
                p_st = proj_enu(*nodes_latlon[lnds_o[0]])
                p_nxt = proj_enu(*nodes_latlon[lnds_o[1]])
                d_out = _udir(p_st, p_nxt)
                dot_o = en_dir[0] * d_out[0] + en_dir[1] * d_out[1]
                if dot_o > best_out_dot:
                    best_out_dot = dot_o
                if dot_o > -0.25:
                    aligned_out.append(lwid_o)

            if not aligned_in or not aligned_out or best_in_dot <= -0.25 or best_out_dot <= -0.25:
                return None
            return (best_in_dot + best_out_dot, aligned_in, aligned_out)

        cand_fwd = _score_bare_dir(n0, n1, pts_b)
        cand_bwd = _score_bare_dir(n1, n0, list(reversed(pts_b)))
        chosen_dir: str | None = None
        chosen_in: list[tuple[str, dict[str, str]]] = []
        chosen_out: list[str] = []
        if cand_fwd is not None and (cand_bwd is None or cand_fwd[0] >= cand_bwd[0]):
            chosen_dir = "forward"
            chosen_in, chosen_out = cand_fwd[1], cand_fwd[2]
        elif cand_bwd is not None:
            chosen_dir = "backward"
            chosen_in, chosen_out = cand_bwd[1], cand_bwd[2]

        if chosen_dir is None:
            continue

        synth_lwid = f"{lg_wid_b}_synth_lane_1"
        synth_nds = list(lg_nds_b) if chosen_dir == "forward" else list(reversed(lg_nds_b))
        inh_speed = lg_tags_b.get("maxspeed", "")
        if not inh_speed:
            for _iw, itags in chosen_in:
                if itags.get("maxspeed"):
                    inh_speed = itags["maxspeed"]
                    break
        synth_tags: dict[str, str] = {
            "highway": "lane",
            "lane:type": "driving",
            "lane:index": "1",
            "lane_group_id": lgid_b,
            "here:direction": chosen_dir,
            "oneway": "yes",
            "lane:successor": ";".join(chosen_out),
            "here:synthesized_bare_connector": "yes",
        }
        if inh_speed:
            synth_tags["maxspeed"] = inh_speed
        raw_lanes_by_lg[lgid_b].append((synth_lwid, synth_nds, synth_tags))
        # Wire incoming driving lanes' lane:successor to include this recovered connector
        for _iw, itags in chosen_in:
            prev_succ = [s.strip() for s in itags.get("lane:successor", "").split(";") if s.strip()]
            if synth_lwid not in prev_succ:
                prev_succ.append(synth_lwid)
                itags["lane:successor"] = ";".join(prev_succ)
        synthesized_bare_connectors += 1

    # 3. Build _HdRoadSpec for each drivable or car-restricted lane_group
    ODR_CARRIAGEWAY_TYPES = ("driving", "restricted")
    RESTRICTED_MV_VALUES = ("no", "delivery")
    roads: dict[int, _HdRoadSpec] = {}
    road_by_lgid: dict[str, int] = {}
    lane_way_to_odr: dict[str, tuple[int, int]] = {}  # osm_lane_way_id -> (road_id, odr_lane_id)
    hd_driving_polylines: list[list[tuple[float, float]]] = []
    skipped_stub_lane_ways: set[str] = set()
    skipped_stub_succ_ways: set[str] = set()
    next_road_id = 1
    skipped_nondriving = 0
    skipped_degenerate = 0
    skipped_restricted_stubs = 0
    skipped_orphan_stub_connectors = 0
    partial_boundaries_compiled = 0
    restricted_lanes_count = 0

    for lgid, (lg_wid, lg_nds, lg_tags) in raw_lgs.items():
        raw_lanes = raw_lanes_by_lg.get(lgid, [])
        if not raw_lanes:
            skipped_nondriving += 1
            continue

        # Sort lanes strictly left-to-right by lane:index
        raw_lanes_sorted = sorted(raw_lanes, key=lambda x: int(x[2].get("lane:index", "0") or 0))
        lg_pts_orig, lg_zs_orig = _dedupe_polyline_with_z(
            [proj_enu(*nodes_latlon[r]) for r in lg_nds],
            _node_zs(lg_nds),
            eps=0.05,
        )
        lg_len_orig = _polyline_length(lg_pts_orig)
        if len(lg_pts_orig) < 2 or lg_len_orig < 0.30:
            skipped_degenerate += 1
            continue

        # Project boundaries and orient them along lg_pts_orig (preserving per-vertex Z)
        bnds_enu: dict[str, tuple[list[tuple[float, float]], dict[str, str]]] = {}
        bnds_zs: dict[str, list[float]] = {}
        for bidx, (bwid, bnds, btags) in raw_bnds_by_lg.get(lgid, {}).items():
            bpts, bzs = _dedupe_polyline_with_z(
                [proj_enu(*nodes_latlon[r]) for r in bnds],
                _node_zs(bnds),
                eps=0.05,
            )
            if len(bpts) >= 2:
                bpts_aligned = _ensure_same_direction(bpts, lg_pts_orig[0], lg_pts_orig[-1])
                if bpts_aligned is not bpts and bpts_aligned[0] == bpts[-1]:
                    bzs = list(reversed(bzs))
                bnds_enu[bidx] = (bpts_aligned, btags)
                bnds_zs[bidx] = bzs

        # Build _HdLaneSpec list (in left-to-right order)
        lane_specs: list[_HdLaneSpec] = []
        has_carriageway = False
        all_cw_car_restricted = True
        bwd_indices: list[int] = []
        fwd_indices: list[int] = []

        for pos_i, (lwid, lnds, ltags) in enumerate(raw_lanes_sorted):
            ltype = ltags.get("lane:type", "driving").strip().lower()
            ldir = ltags.get("here:direction", "").strip().lower()
            mv_access = ltags.get("motor_vehicle", "").strip().lower()
            bus_access = ltags.get("bus", "").strip().lower()
            if ltype in DRIVABLE_HD_LANE_TYPES:
                if mv_access not in RESTRICTED_MV_VALUES:
                    all_cw_car_restricted = False
                # Keep delivery/bus-accessible paved streets as OpenDRIVE `driving` so CARLA's
                # MeshFactory uses smooth road asphalt (`GenerateTesselated`) and plaza/elevation
                # clippers cover them; reserve `restricted` strictly for non-motorized lanes
                # (`motor_vehicle=no` without `bus=yes`).
                odr_type = "restricted" if (mv_access == "no" and bus_access != "yes") else "driving"
                has_carriageway = True
                if ldir == "backward":
                    bwd_indices.append(pos_i)
                else:
                    # Default unlabelled driving lanes to forward
                    ldir = "forward"
                    fwd_indices.append(pos_i)
            elif ltype == "cycling":
                odr_type = "biking"
            else:
                odr_type = "shoulder"

            bl_id = ltags.get("boundary:left", "")
            br_id = ltags.get("boundary:right", "")
            bl_pts = bnds_enu[bl_id][0] if bl_id in bnds_enu else None
            br_pts = bnds_enu[br_id][0] if br_id in bnds_enu else None
            w0, w1 = _measure_lane_widths(bl_pts, br_pts, ltype)

            lpts = _dedupe_polyline([proj_enu(*nodes_latlon[r]) for r in lnds], eps=0.05)
            if ltype in DRIVABLE_HD_LANE_TYPES and len(lpts) >= 2:
                hd_driving_polylines.append(lpts)

            succs = [s.strip() for s in ltags.get("lane:successor", "").split(";") if s.strip()]
            lane_specs.append(_HdLaneSpec(
                osm_way_id=lwid,
                lane_index=int(ltags.get("lane:index", pos_i + 1) or (pos_i + 1)),
                lane_type=ltype,
                odr_type=odr_type,
                direction=ldir or "none",
                boundary_left=bl_id,
                boundary_right=br_id,
                successors=succs,
                maxspeed_kph=_parse_maxspeed_kph(ltags),
                turn_direction=ltags.get("turn:direction", ""),
                pts_enu=lpts,
                width_start=w0,
                width_end=w1,
            ))

        if not has_carriageway:
            skipped_nondriving += 1
            continue

        # Drop short dead-end car-restricted apron stubs (< 8 m where all carriageway lanes are
        # closed to general passenger cars and at least one lane terminates at a dead end with no
        # successor, e.g., 2-3 m pedestrian promenade aprons protruding toward embankments/rivers).
        cw_lanes = [ln for ln in lane_specs if ln.odr_type in ODR_CARRIAGEWAY_TYPES]
        if (
            lg_len_orig < 8.0
            and cw_lanes
            and all_cw_car_restricted
            and any(not ln.successors for ln in cw_lanes)
        ):
            skipped_restricted_stubs += 1
            for ln in cw_lanes:
                skipped_stub_lane_ways.add(ln.osm_way_id)
                skipped_stub_succ_ways.update(ln.successors)
            continue

        restricted_lanes_count += sum(1 for ln in cw_lanes if ln.odr_type == "restricted")

        # Preserve physical lateral offsets when HERE HDLM skips an unlisted boundary
        # between adjacent lanes (e.g., lane_2 ends at bnd_3 and lane_3 starts at bnd_4,
        # leaving a 2-4m median/gore/turn-pocket gap). Without an explicit spacer lane,
        # all outer driving and cycling lanes shift inward by the missing gap width.
        if len(lane_specs) >= 2:
            expanded_specs: list[_HdLaneSpec] = []
            for idx_s, spec in enumerate(lane_specs):
                expanded_specs.append(spec)
                if idx_s + 1 < len(lane_specs):
                    nxt = lane_specs[idx_s + 1]
                    br_id = spec.boundary_right
                    bl_id = nxt.boundary_left
                    if br_id and bl_id and br_id != bl_id and br_id in bnds_enu and bl_id in bnds_enu:
                        p_br = bnds_enu[br_id][0]
                        p_bl = bnds_enu[bl_id][0]
                        if len(p_br) >= 2 and len(p_bl) >= 2:
                            gw0 = _point_to_polyline_dist(p_br[0], p_bl)
                            gw1 = _point_to_polyline_dist(p_br[-1], p_bl)
                            if math.isfinite(gw0) and math.isfinite(gw1) and 0.25 < max(gw0, gw1) <= 8.0:
                                expanded_specs.append(_HdLaneSpec(
                                    osm_way_id=f"{lgid}_gap_{br_id}_{bl_id}",
                                    lane_index=spec.lane_index,
                                    lane_type="boundary_gap",
                                    odr_type="shoulder",
                                    direction="none",
                                    boundary_left=br_id,
                                    boundary_right=bl_id,
                                    successors=[],
                                    maxspeed_kph=None,
                                    turn_direction="",
                                    pts_enu=[],
                                    width_start=max(0.02, min(8.0, gw0)),
                                    width_end=max(0.02, min(8.0, gw1)),
                                ))
            if len(expanded_specs) != len(lane_specs):
                lane_specs = expanded_specs
                bwd_indices = [
                    idx_s for idx_s, s in enumerate(lane_specs)
                    if s.odr_type in ODR_CARRIAGEWAY_TYPES and s.direction == "backward"
                ]
                fwd_indices = [
                    idx_s for idx_s, s in enumerate(lane_specs)
                    if s.odr_type in ODR_CARRIAGEWAY_TYPES and s.direction == "forward"
                ]

        # Determine reference line & left/right lane split (ZERO <laneOffset> needed!)
        left_lanes: list[_HdLaneSpec] = []
        right_lanes: list[_HdLaneSpec] = []
        reversed_from_lg = False
        center_bnd_id = ""
        ref_pts: list[tuple[float, float]] = list(lg_pts_orig)
        ref_zs: list[float] = list(lg_zs_orig)

        if bwd_indices and fwd_indices:
            # Bidirectional: divider sits between last backward lane and first forward lane
            split_idx = max(bwd_indices)
            # Guard rare out-of-order anomaly
            if split_idx >= len(lane_specs) - 1:
                split_idx = min(fwd_indices) - 1
            split_idx = max(0, min(len(lane_specs) - 2, split_idx))
            center_bnd_id = lane_specs[split_idx].boundary_right or lane_specs[split_idx + 1].boundary_left
            if center_bnd_id in bnds_enu and _polyline_length(bnds_enu[center_bnd_id][0]) >= 0.30:
                ref_pts = list(bnds_enu[center_bnd_id][0])
                ref_zs = list(bnds_zs[center_bnd_id])
            else:
                ref_pts = list(lg_pts_orig)
                ref_zs = list(lg_zs_orig)

            # Left lanes (+1, +2, ...): from divider outward to left (split_idx down to 0)
            left_lanes = list(reversed(lane_specs[: split_idx + 1]))
            # Right lanes (-1, -2, ...): from divider outward to right (split_idx+1 to end)
            right_lanes = list(lane_specs[split_idx + 1 :])

        elif fwd_indices:
            # Forward-only one-way: reference line = leftmost boundary of lane 0; all lanes are RIGHT (-1..-K)
            center_bnd_id = lane_specs[0].boundary_left
            if center_bnd_id in bnds_enu and _polyline_length(bnds_enu[center_bnd_id][0]) >= 0.30:
                ref_pts = list(bnds_enu[center_bnd_id][0])
                ref_zs = list(bnds_zs[center_bnd_id])
            else:
                half_tot = 0.5 * sum(0.5 * (ln.width_start + ln.width_end) for ln in lane_specs)
                ref_pts = _offset_polyline_left(lg_pts_orig, +half_tot)
                ref_zs = list(lg_zs_orig)
            left_lanes = []
            right_lanes = list(lane_specs)

        else:
            # Backward-only one-way: reverse direction so driving flows along +s on RIGHT lanes (-1..-K)!
            reversed_from_lg = True
            center_bnd_id = lane_specs[-1].boundary_right
            if center_bnd_id in bnds_enu and _polyline_length(bnds_enu[center_bnd_id][0]) >= 0.30:
                ref_pts = list(reversed(bnds_enu[center_bnd_id][0]))
                ref_zs = list(reversed(bnds_zs[center_bnd_id]))
            else:
                half_tot = 0.5 * sum(0.5 * (ln.width_start + ln.width_end) for ln in lane_specs)
                ref_pts = list(reversed(_offset_polyline_left(lg_pts_orig, -half_tot)))
                ref_zs = list(reversed(lg_zs_orig))
            left_lanes = []
            # Looking in reversed direction, rightmost original lane is now innermost right lane (-1)
            right_lanes = list(reversed(lane_specs))
            # Swap start/end widths because s=0 and s=L swapped!
            for ln in right_lanes:
                ln.width_start, ln.width_end = ln.width_end, ln.width_start

        # Fit planView XML (passing active lateral lane extents + driving-lane turning-radius
        # bounds so fold-prone or overly tight segments automatically smooth within deviation caps)
        init_ml, init_mr, init_r_pos, init_r_neg = _lanes_curvature_bounds(
            left_lanes, right_lanes, min_turn_radius=min_turn_radius
        )
        road_len, pv_xml = _fit_planview_xml(
            ref_pts,
            max_t_left=init_ml,
            max_t_right=init_mr,
            req_r_pos=init_r_pos,
            req_r_neg=init_r_neg,
            max_drivability_dev=max_drivability_dev,
        )
        if road_len < 0.30 or not pv_xml:
            skipped_degenerate += 1
            continue

        # Helper to extract marking type, color, source, and piecewise partial segments for a boundary
        def _resolve_bnd_marking(b_id: str) -> tuple[str, str, str, list[tuple[float, float, str, str]]]:
            nonlocal partial_boundaries_compiled
            if b_id not in bnds_enu:
                return ("none", "white", "none", [])
            bt = bnds_enu[b_id][1]
            src = bt.get("marking:source", "assumed").strip().lower()
            if src == "partial":
                bnd_hid = bt.get("here:id", "").strip()
                p_raw = raw_partial_marks_by_bnd.get(bnd_hid, [])
                if p_raw:
                    p_enu = [
                        ([proj_enu(*nodes_latlon[r]) for r in seg_nds], seg_tags)
                        for seg_nds, seg_tags in p_raw
                    ]
                    segs = _build_partial_roadmark_segments(p_enu, ref_pts, road_len)
                    if segs:
                        partial_boundaries_compiled += 1
                        return ("none", "white", "partial", segs)
                return ("none", "white", "none", [])
            if src == "none":
                return ("none", "white", "none", [])
            mk, col = _map_road_marking(bt.get("road_marking", ""), bt.get("marking:colour", ""))
            return (mk, col, src, [])

        # Assign OpenDRIVE lane IDs & outer markings
        c_mark, c_col, c_src, c_segs = ("none", "white", "none", [])
        if center_bnd_id in bnds_enu:
            c_mark, c_col, c_src, c_segs = _resolve_bnd_marking(center_bnd_id)
        elif not left_lanes:
            c_mark, c_col, c_src, c_segs = ("solid", "white", "assumed", [])

        rid = next_road_id
        next_road_id += 1

        for idx_l, ln in enumerate(left_lanes, start=1):
            ln.odr_lane_id = idx_l
            outer_b = ln.boundary_left
            if outer_b in bnds_enu:
                ln.outer_marking, ln.outer_color, ln.outer_marking_source, ln.outer_mark_segments = _resolve_bnd_marking(outer_b)
            lane_way_to_odr[ln.osm_way_id] = (rid, ln.odr_lane_id)

        for idx_r, ln in enumerate(right_lanes, start=1):
            ln.odr_lane_id = -idx_r
            outer_b = ln.boundary_left if reversed_from_lg else ln.boundary_right
            if outer_b in bnds_enu:
                ln.outer_marking, ln.outer_color, ln.outer_marking_source, ln.outer_mark_segments = _resolve_bnd_marking(outer_b)
            lane_way_to_odr[ln.osm_way_id] = (rid, ln.odr_lane_id)

        lg_speed = _parse_maxspeed_kph(lg_tags)
        r_name = _lookup_street_name(ref_pts) or f"HD_{lgid}"

        roads[rid] = _HdRoadSpec(
            road_id=rid,
            lane_group_id=lgid,
            name=r_name,
            ref_pts=ref_pts,
            length=road_len,
            planview_xml=pv_xml,
            left_lanes=left_lanes,
            right_lanes=right_lanes,
            center_marking=c_mark,
            center_color=c_col,
            center_marking_source=c_src,
            center_mark_segments=c_segs,
            reversed_from_lg=reversed_from_lg,
            maxspeed_kph=lg_speed,
            ref_zs=ref_zs,
        )
        road_by_lgid[lgid] = rid

    # 3b. Prune orphan short junction-connector roads whose sole destination/origin was a
    #     skipped dead-end restricted stub, so no dangling turn connectors point into embankments.
    if skipped_stub_lane_ways:
        orphan_rids: list[int] = []
        for rid, rspec in roads.items():
            if rspec.length > 35.0:
                continue
            cw = [ln for ln in (rspec.left_lanes + rspec.right_lanes) if ln.odr_type in ODR_CARRIAGEWAY_TYPES]
            if not cw:
                continue
            # Every lane of this connector either leads exclusively into a skipped stub OR
            # is an exit lane reachable solely from a skipped stub.
            has_into_stub = False
            all_stub_bound = True
            for ln in cw:
                if ln.successors and all(s in skipped_stub_lane_ways for s in ln.successors):
                    has_into_stub = True
                elif ln.osm_way_id in skipped_stub_succ_ways:
                    continue
                else:
                    all_stub_bound = False
                    break
            if has_into_stub and all_stub_bound:
                orphan_rids.append(rid)
        for rid in orphan_rids:
            rspec = roads.pop(rid)
            road_by_lgid.pop(rspec.lane_group_id, None)
            for ln in rspec.left_lanes + rspec.right_lanes:
                lane_way_to_odr.pop(ln.osm_way_id, None)
            skipped_orphan_stub_connectors += 1

    # 4. Build road-end connectivity graph from lane:successor
    # Contact convention in OpenDRIVE RHT:
    #   Right lane (lid < 0): enters at "start", exits at "end"
    #   Left  lane (lid > 0): enters at "end",   exits at "start"
    # Key: (road_id, "start"|"end") -> set of (target_road_id, target_contact)
    # Also store lane links: (src_rid, src_contact, dst_rid, dst_contact) -> list[(src_lid, dst_lid)]
    end_outgoing: dict[tuple[int, str], set[tuple[int, str]]] = defaultdict(set)
    end_incoming: dict[tuple[int, str], set[tuple[int, str]]] = defaultdict(set)
    lane_links_dir: dict[tuple[int, str, int, str], list[tuple[int, int]]] = defaultdict(list)

    for rid, rspec in roads.items():
        for ln in rspec.left_lanes + rspec.right_lanes:
            if ln.odr_type not in ODR_CARRIAGEWAY_TYPES or not ln.successors:
                continue
            src_contact = "end" if ln.odr_lane_id < 0 else "start"
            for swid in ln.successors:
                if swid not in lane_way_to_odr:
                    continue
                dst_rid, dst_lid = lane_way_to_odr[swid]
                if dst_rid == rid:
                    continue
                dst_contact = "start" if dst_lid < 0 else "end"
                end_outgoing[(rid, src_contact)].add((dst_rid, dst_contact))
                end_incoming[(dst_rid, dst_contact)].add((rid, src_contact))
                pair = (ln.odr_lane_id, dst_lid)
                if pair not in lane_links_dir[(rid, src_contact, dst_rid, dst_contact)]:
                    lane_links_dir[(rid, src_contact, dst_rid, dst_contact)].append(pair)

    # Undirected adjacency per road-end: all neighbors touching (rid, contact)
    end_neighbors: dict[tuple[int, str], set[tuple[int, str]]] = defaultdict(set)
    for k, targets in end_outgoing.items():
        for t in targets:
            end_neighbors[k].add(t)
            end_neighbors[t].add(k)

    # 5. Classify junction connecting roads & cluster them into OpenDRIVE <junction>s
    is_connecting: set[int] = set()

    # Criterion A: any road-end with >= 2 distinct neighboring roads implies a junction boundary.
    # Among short roads (<= 45m) attached to a branching/merging node, roads whose BOTH ends
    # touch branching/merging nodes OR that cross another short road are junction connectors!
    branch_ends: set[tuple[int, str]] = {k for k, nbs in end_neighbors.items() if len(nbs) >= 2}

    # Build quick spatial index of road bboxes for crossing check
    road_bboxes: dict[int, tuple[float, float, float, float]] = {}
    grid_roads: dict[tuple[int, int], list[int]] = defaultdict(list)
    for rid, rspec in roads.items():
        xs = [p[0] for p in rspec.ref_pts]
        ys = [p[1] for p in rspec.ref_pts]
        x0, x1, y0, y1 = min(xs) - 2.0, max(xs) + 2.0, min(ys) - 2.0, max(ys) + 2.0
        road_bboxes[rid] = (x0, x1, y0, y1)
        for cx in range(int(math.floor(x0 / 30.0)), int(math.floor(x1 / 30.0)) + 1):
            for cy in range(int(math.floor(y0 / 30.0)), int(math.floor(y1 / 30.0)) + 1):
                grid_roads[(cx, cy)].append(rid)

    crossing_pairs: set[tuple[int, int]] = set()
    # Collect driving-lane centerlines + ref_pts per short road so curved turn connectors
    # whose lane bodies cross another road (even if outer ref_pts narrowly miss) are caught.
    road_cross_polys: dict[int, list[list[tuple[float, float]]]] = {}
    for rid, rspec in roads.items():
        if rspec.length > 65.0:
            continue
        polys: list[list[tuple[float, float]]] = [rspec.ref_pts]
        for ln in rspec.left_lanes + rspec.right_lanes:
            if ln.odr_type in ODR_CARRIAGEWAY_TYPES and len(ln.pts_enu) >= 2:
                polys.append(ln.pts_enu)
        road_cross_polys[rid] = polys

    for rid, rspec in roads.items():
        if rid not in road_cross_polys:
            continue
        x0, x1, y0, y1 = road_bboxes[rid]
        seen: set[int] = set()
        for cx in range(int(math.floor(x0 / 30.0)), int(math.floor(x1 / 30.0)) + 1):
            for cy in range(int(math.floor(y0 / 30.0)), int(math.floor(y1 / 30.0)) + 1):
                for orid in grid_roads[(cx, cy)]:
                    if orid <= rid or orid in seen or orid not in road_cross_polys:
                        continue
                    seen.add(orid)
                    ox0, ox1, oy0, oy1 = road_bboxes[orid]
                    if ox1 < x0 or ox0 > x1 or oy1 < y0 or oy0 > y1:
                        continue
                    crossed = False
                    for p1 in road_cross_polys[rid]:
                        for p2 in road_cross_polys[orid]:
                            if _polylines_cross_at_angle(p1, p2):
                                crossed = True
                                break
                        if crossed:
                            break
                    if crossed:
                        crossing_pairs.add((rid, orid))

    for r1, r2 in crossing_pairs:
        is_connecting.add(r1)
        is_connecting.add(r2)

    # Also mark any road that is one of >=2 outgoing/incoming branches of a corridor road-end
    # (when its length <= 45m and at least one neighbor at the OTHER end also branches, or it is short)
    for (rid, contact), nbs in end_neighbors.items():
        if len(nbs) >= 2:
            for n_rid, n_contact in nbs:
                other_c = "end" if n_contact == "start" else "start"
                if roads[n_rid].length <= 45.0:
                    far_nbs = end_neighbors.get((n_rid, other_c), set())
                    far_is_branch = any(fn in branch_ends for fn in far_nbs) or (n_rid, other_c) in branch_ends
                    if far_is_branch or roads[n_rid].length <= 28.0:
                        is_connecting.add(n_rid)

    # OpenDRIVE topological closure: if a corridor road-end already attaches to >=1 connecting
    # road of a junction, EVERY other branch leaving/entering that exact road-end (len <= 70 m)
    # MUST also be a connecting road of that junction (an OpenDRIVE road-end cannot link to both
    # a <junction> and a separate corridor road simultaneously, and junction turns at HD tile
    # boundaries have no far-end successor to trigger far_is_branch).
    changed_closure = True
    while changed_closure:
        changed_closure = False
        for (rid, contact), nbs in end_neighbors.items():
            if rid in is_connecting or len(nbs) < 2:
                continue
            if any(nr in is_connecting for nr, _ in nbs):
                for nr, _ in nbs:
                    if nr not in is_connecting and roads[nr].length <= 70.0:
                        is_connecting.add(nr)
                        changed_closure = True

    # Union-Find to cluster connecting roads into OpenDRIVE <junction> IDs
    uf_parent: dict[int, int] = {rid: rid for rid in is_connecting}

    def _find(x: int) -> int:
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            uf_parent[rb] = ra

    # Union connecting roads that cross each other
    for r1, r2 in crossing_pairs:
        if r1 in uf_parent and r2 in uf_parent:
            _union(r1, r2)

    # Union connecting roads sharing a corridor road-end or connecting directly to each other
    for (rid, contact), nbs in end_neighbors.items():
        conn_nbs = [n_rid for n_rid, _ in nbs if n_rid in is_connecting]
        if rid in is_connecting:
            for c_rid in conn_nbs:
                _union(rid, c_rid)
        elif len(conn_nbs) >= 2:
            first = conn_nbs[0]
            for c_rid in conn_nbs[1:]:
                _union(first, c_rid)

    # Keep junction IDs strictly disjoint from road IDs (HD and SD fallback):
    # LibCarla's MapBuilder::GetNextRoad checks `!_map_data.ContainsRoad(id)`
    # to distinguish junctions from roads, so colliding IDs sever corridor->junction links.
    cluster_to_jid: dict[int, int] = {}
    next_junc_id = 100001
    for rid in sorted(is_connecting):
        root_c = _find(rid)
        if root_c not in cluster_to_jid:
            cluster_to_jid[root_c] = next_junc_id
            next_junc_id += 1
        roads[rid].junction_id = cluster_to_jid[root_c]

    # 5b. Category 2: Promote 2-way <-> dual-1-way corridor Y-splits into compact 4 m <junction>s
    # so both directions remain topologically routable while preserving >90% of corridor sidewalks.
    ysplit_candidates: list[tuple[int, str, list[tuple[int, str]]]] = []
    for (rid_a, end_a), nbs_set in list(end_neighbors.items()):
        if rid_a not in roads or roads[rid_a].junction_id != -1:
            continue
        if len(nbs_set) != 2:
            continue
        nbs_list = sorted(nbs_set)
        if not all(nr in roads and roads[nr].junction_id == -1 for nr, _ in nbs_list):
            continue
        # Require at least one outgoing and one incoming branch (classic 2-way <-> dual-1-way split)
        has_out = any((nr, nc) in end_outgoing.get((rid_a, end_a), set()) for nr, nc in nbs_list)
        has_in = any((nr, nc) in end_incoming.get((rid_a, end_a), set()) for nr, nc in nbs_list)
        if has_out and has_in:
            ysplit_candidates.append((rid_a, end_a, nbs_list))

    ysplit_promoted = 0
    already_split_ends: set[tuple[int, str]] = set()
    for rid_a, end_a, nbs_list in ysplit_candidates:
        if any((nr, nc) in already_split_ends for nr, nc in nbs_list):
            continue
        # Only split branches long enough to cleanly carve a 4 m junction stub
        if not all(roads[nr].length >= 9.0 for nr, _ in nbs_list):
            continue
        new_jid = next_junc_id
        next_junc_id += 1

        for nb_rid, nb_contact in nbs_list:
            nb = roads[nb_rid]
            split_len = min(4.0, 0.25 * nb.length)
            orig_len = nb.length
            if nb_contact == "start":
                stub_pts, main_pts = _split_polyline_at_dist(nb.ref_pts, split_len)
                frac = split_len / max(orig_len, 0.1)
            else:
                main_pts, stub_pts = _split_polyline_at_dist(nb.ref_pts, orig_len - split_len)
                frac = (orig_len - split_len) / max(orig_len, 0.1)

            nb_ml, nb_mr, nb_rp, nb_rn = _lanes_curvature_bounds(
                nb.left_lanes, nb.right_lanes, min_turn_radius=min_turn_radius
            )
            stub_len, stub_pv = _fit_planview_xml(
                stub_pts,
                max_t_left=nb_ml,
                max_t_right=nb_mr,
                req_r_pos=nb_rp,
                req_r_neg=nb_rn,
                max_drivability_dev=max_drivability_dev,
            )
            main_len, main_pv = _fit_planview_xml(
                main_pts,
                max_t_left=nb_ml,
                max_t_right=nb_mr,
                req_r_pos=nb_rp,
                req_r_neg=nb_rn,
                max_drivability_dev=max_drivability_dev,
            )
            if stub_len < 0.30 or main_len < 1.0 or not stub_pv or not main_pv:
                continue

            stub_rid = next_road_id
            next_road_id += 1

            def _clone_lane(ln: _HdLaneSpec, is_stub: bool) -> _HdLaneSpec:
                w_mid = ln.width_start + frac * (ln.width_end - ln.width_start)
                if nb_contact == "start":
                    ws, we = (ln.width_start, w_mid) if is_stub else (w_mid, ln.width_end)
                else:
                    ws, we = (w_mid, ln.width_end) if is_stub else (ln.width_start, w_mid)
                return _HdLaneSpec(
                    osm_way_id=ln.osm_way_id,
                    lane_index=ln.lane_index,
                    lane_type=ln.lane_type,
                    odr_type=ln.odr_type,
                    direction=ln.direction,
                    boundary_left=ln.boundary_left,
                    boundary_right=ln.boundary_right,
                    successors=[],
                    maxspeed_kph=ln.maxspeed_kph,
                    turn_direction=ln.turn_direction,
                    pts_enu=ln.pts_enu,
                    width_start=ws,
                    width_end=we,
                    outer_marking=ln.outer_marking,
                    outer_color=ln.outer_color,
                    odr_lane_id=ln.odr_lane_id,
                )

            stub_left = [_clone_lane(ln, True) for ln in nb.left_lanes]
            stub_right = [_clone_lane(ln, True) for ln in nb.right_lanes]
            nb.left_lanes = [_clone_lane(ln, False) for ln in nb.left_lanes]
            nb.right_lanes = [_clone_lane(ln, False) for ln in nb.right_lanes]
            nb.ref_pts = main_pts
            nb.length = main_len
            nb.planview_xml = main_pv

            roads[stub_rid] = _HdRoadSpec(
                road_id=stub_rid,
                lane_group_id=f"{nb.lane_group_id}_ysplit",
                name=nb.name,
                ref_pts=stub_pts,
                length=stub_len,
                planview_xml=stub_pv,
                left_lanes=stub_left,
                right_lanes=stub_right,
                center_marking=nb.center_marking,
                center_color=nb.center_color,
                reversed_from_lg=nb.reversed_from_lg,
                maxspeed_kph=nb.maxspeed_kph,
                junction_id=new_jid,
            )

            # Rewire graph edges: move all links at (nb_rid, nb_contact) onto (stub_rid, nb_contact)
            old_key = (nb_rid, nb_contact)
            stub_outer_key = (stub_rid, nb_contact)
            stub_inner_contact = "end" if nb_contact == "start" else "start"
            stub_inner_key = (stub_rid, stub_inner_contact)

            # Transfer outgoing edges from old_key
            old_outs = list(end_outgoing.pop(old_key, set()))
            for tgt in old_outs:
                end_outgoing[stub_outer_key].add(tgt)
                end_incoming[tgt].discard(old_key)
                end_incoming[tgt].add(stub_outer_key)
                end_neighbors[tgt].discard(old_key)
                end_neighbors[tgt].add(stub_outer_key)
                end_neighbors[stub_outer_key].add(tgt)
                lks = lane_links_dir.pop((nb_rid, nb_contact, tgt[0], tgt[1]), [])
                if lks:
                    lane_links_dir[(stub_rid, nb_contact, tgt[0], tgt[1])] = lks

            # Transfer incoming edges into old_key
            old_ins = list(end_incoming.pop(old_key, set()))
            for src in old_ins:
                end_incoming[stub_outer_key].add(src)
                end_outgoing[src].discard(old_key)
                end_outgoing[src].add(stub_outer_key)
                end_neighbors[src].discard(old_key)
                end_neighbors[src].add(stub_outer_key)
                end_neighbors[stub_outer_key].add(src)
                lks = lane_links_dir.pop((src[0], src[1], nb_rid, nb_contact), [])
                if lks:
                    lane_links_dir[(src[0], src[1], stub_rid, nb_contact)] = lks

            end_neighbors[old_key].clear()

            # Connect internal seam: (stub_rid, stub_inner_contact) <-> (nb_rid, nb_contact)
            end_neighbors[stub_inner_key].add(old_key)
            end_neighbors[old_key].add(stub_inner_key)
            for ln in stub_left + stub_right:
                if ln.odr_type not in ODR_CARRIAGEWAY_TYPES:
                    continue
                lid = ln.odr_lane_id
                # Right lane (lid < 0): travels start -> end; Left lane (lid > 0): travels end -> start
                if (nb_contact == "start" and lid < 0) or (nb_contact == "end" and lid > 0):
                    # Flows from stub -> main (nb)
                    end_outgoing[stub_inner_key].add(old_key)
                    end_incoming[old_key].add(stub_inner_key)
                    lane_links_dir[(stub_rid, stub_inner_contact, nb_rid, nb_contact)].append((lid, lid))
                else:
                    # Flows from main (nb) -> stub
                    end_outgoing[old_key].add(stub_inner_key)
                    end_incoming[stub_inner_key].add(old_key)
                    lane_links_dir[(nb_rid, nb_contact, stub_rid, stub_inner_contact)].append((lid, lid))

            already_split_ends.add((nb_rid, nb_contact))
        ysplit_promoted += 1

    # 5b. Decompose pinched merging/splitting driving lanes inside junctions into
    #     separate full-width overlapping connecting roads following HERE's true
    #     `highway=lane` centerlines (ASAM OpenDRIVE standard for junction merges/splits).
    #     Prevents 2-into-1 merges (e.g., 4.12 m -> 0.05 m) from squeezing driving lanes
    #     into bike lanes and eliminates 1.5-2.7 m lateral waypoint jumps at junction seams.
    def _lane_width_at_end(rid_q: int, lid_q: int, contact_q: str) -> float | None:
        rq = roads.get(rid_q)
        if rq is None:
            return None
        for ln_q in rq.left_lanes + rq.right_lanes:
            if ln_q.odr_lane_id == lid_q:
                return ln_q.width_start if contact_q == "start" else ln_q.width_end
        return None

    def _interp_zs_for_pts(
        src_pts: Sequence[tuple[float, float]],
        src_zs: Sequence[float],
        dst_pts: Sequence[tuple[float, float]],
        reverse_src: bool = False,
    ) -> list[float]:
        if not src_zs or len(src_zs) < 2 or not dst_pts:
            return []
        s_zs = list(reversed(src_zs)) if reverse_src else list(src_zs)
        s_pts = list(reversed(src_pts)) if reverse_src else list(src_pts)
        if len(s_pts) != len(s_zs):
            # Fallback: uniform index interpolation
            n_d = len(dst_pts)
            n_s = len(s_zs)
            return [
                s_zs[0] + (s_zs[-1] - s_zs[0]) * (i / max(1, n_d - 1))
                for i in range(n_d)
            ]
        cum_s = [0.0]
        for i in range(1, len(s_pts)):
            cum_s.append(cum_s[-1] + math.hypot(s_pts[i][0] - s_pts[i - 1][0], s_pts[i][1] - s_pts[i - 1][1]))
        tot_s = max(cum_s[-1], 1e-6)
        cum_d = [0.0]
        for i in range(1, len(dst_pts)):
            cum_d.append(cum_d[-1] + math.hypot(dst_pts[i][0] - dst_pts[i - 1][0], dst_pts[i][1] - dst_pts[i - 1][1]))
        tot_d = max(cum_d[-1], 1e-6)
        out_z: list[float] = []
        j = 0
        for cd in cum_d:
            target = (cd / tot_d) * tot_s
            while j + 1 < len(cum_s) - 1 and cum_s[j + 1] < target:
                j += 1
            seg = max(cum_s[j + 1] - cum_s[j], 1e-6)
            u = max(0.0, min(1.0, (target - cum_s[j]) / seg))
            out_z.append(s_zs[j] + u * (s_zs[j + 1] - s_zs[j]))
        return out_z

    junc_pinched_decomposed = 0
    for rid in list(roads.keys()):
        rspec = roads[rid]
        if rspec.junction_id == -1:
            continue
        all_cw = [ln for ln in (rspec.left_lanes + rspec.right_lanes) if ln.odr_type in ODR_CARRIAGEWAY_TYPES]
        if len(all_cw) < 2:
            continue

        for side_name, side_lanes in (("right", rspec.right_lanes), ("left", rspec.left_lanes)):
            is_right = side_name == "right"
            entry_contact = "start" if is_right else "end"
            exit_contact = "end" if is_right else "start"

            # Iterate outermost -> innermost so outermost pinched lanes can be popped cleanly
            for idx_s in range(len(side_lanes) - 1, -1, -1):
                ln = side_lanes[idx_s]
                if ln.odr_type not in ODR_CARRIAGEWAY_TYPES or len(ln.pts_enu) < 2:
                    continue
                w_entry = ln.width_start if is_right else ln.width_end
                w_exit = ln.width_end if is_right else ln.width_start
                pinched_merge = (w_exit < 0.80 and w_entry >= 1.50)
                pinched_split = (w_entry < 0.80 and w_exit >= 1.50)
                if not (pinched_merge or pinched_split):
                    continue
                # Ensure at least one other active carriageway lane remains on the parent road
                other_active_cw = [
                    ol for ol in (rspec.left_lanes + rspec.right_lanes)
                    if ol is not ln and ol.odr_type in ODR_CARRIAGEWAY_TYPES
                ]
                if not other_active_cw:
                    continue

                # Determine full-width start/end widths from linked incoming/outgoing lanes
                linked_in_lane: tuple[int, str, int] | None = None
                linked_out_lane: tuple[int, str, int] | None = None
                for src_rid, src_contact in end_incoming.get((rid, entry_contact), ()):
                    for sl, dl in lane_links_dir.get((src_rid, src_contact, rid, entry_contact), ()):
                        if dl == ln.odr_lane_id:
                            linked_in_lane = (src_rid, src_contact, sl)
                            break
                    if linked_in_lane is not None:
                        break
                for dst_rid, dst_contact in end_outgoing.get((rid, exit_contact), ()):
                    for sl, dl in lane_links_dir.get((rid, exit_contact, dst_rid, dst_contact), ()):
                        if sl == ln.odr_lane_id:
                            linked_out_lane = (dst_rid, dst_contact, dl)
                            break
                    if linked_out_lane is not None:
                        break

                if pinched_merge:
                    new_w_entry = max(1.8, min(5.2, w_entry))
                    tgt_w = (
                        _lane_width_at_end(*linked_out_lane)
                        if linked_out_lane is not None
                        else None
                    )
                    if tgt_w is not None and tgt_w < 1.80:
                        tgt_w = None
                    new_w_exit = max(1.8, min(5.2, tgt_w if tgt_w is not None else new_w_entry))
                else:
                    new_w_exit = max(1.8, min(5.2, w_exit))
                    src_w = (
                        _lane_width_at_end(*linked_in_lane)
                        if linked_in_lane is not None
                        else None
                    )
                    if src_w is not None and src_w < 1.80:
                        src_w = None
                    new_w_entry = max(1.8, min(5.2, src_w if src_w is not None else new_w_exit))

                # Orient HERE's ground-truth lane centerline in travel direction (entry -> exit)
                ref_entry = rspec.ref_pts[0] if is_right else rspec.ref_pts[-1]
                ref_exit = rspec.ref_pts[-1] if is_right else rspec.ref_pts[0]
                pts_travel = _ensure_same_direction(list(ln.pts_enu), ref_entry, ref_exit)
                new_ref_pts = _offset_polyline_left_varying(
                    pts_travel, 0.5 * new_w_entry, 0.5 * new_w_exit
                )

                # Anchor the decomposed road's reference endpoints to the exact inner boundary
                # of its linked incoming/outgoing road lane (eliminating offset drift from
                # centerline chord-normal approximation) when within 1.0 m.
                def _lane_inner_boundary_pt(q_rid: int, q_contact: str, q_lid: int) -> tuple[float, float] | None:
                    rq = roads.get(q_rid)
                    if rq is None or len(rq.ref_pts) < 2:
                        return None
                    t_st, t_en = _planview_end_tangents(rq.planview_xml, rq.ref_pts)
                    p_ref = rq.ref_pts[0] if q_contact == "start" else rq.ref_pts[-1]
                    tx, ty = t_st if q_contact == "start" else t_en
                    nx, ny = -ty, tx
                    t_in = 0.0
                    side_list = rq.left_lanes if q_lid > 0 else rq.right_lanes
                    for l_s in side_list:
                        if abs(l_s.odr_lane_id) < abs(q_lid):
                            w_s = l_s.width_start if q_contact == "start" else l_s.width_end
                            t_in += w_s if q_lid > 0 else -w_s
                    return (p_ref[0] + t_in * nx, p_ref[1] + t_in * ny)

                d0 = (0.0, 0.0)
                d1 = (0.0, 0.0)
                if linked_in_lane is not None and new_ref_pts:
                    p_in = _lane_inner_boundary_pt(*linked_in_lane)
                    if p_in is not None and math.hypot(p_in[0] - new_ref_pts[0][0], p_in[1] - new_ref_pts[0][1]) <= 1.0:
                        d0 = (p_in[0] - new_ref_pts[0][0], p_in[1] - new_ref_pts[0][1])
                if linked_out_lane is not None and new_ref_pts:
                    p_out = _lane_inner_boundary_pt(*linked_out_lane)
                    if p_out is not None and math.hypot(p_out[0] - new_ref_pts[-1][0], p_out[1] - new_ref_pts[-1][1]) <= 1.0:
                        d1 = (p_out[0] - new_ref_pts[-1][0], p_out[1] - new_ref_pts[-1][1])
                if (abs(d0[0]) + abs(d0[1]) + abs(d1[0]) + abs(d1[1])) > 1e-6 and len(new_ref_pts) >= 2:
                    cum_d = [0.0]
                    for k_i in range(1, len(new_ref_pts)):
                        cum_d.append(cum_d[-1] + math.hypot(
                            new_ref_pts[k_i][0] - new_ref_pts[k_i - 1][0],
                            new_ref_pts[k_i][1] - new_ref_pts[k_i - 1][1],
                        ))
                    tot_d = max(cum_d[-1], 1e-6)
                    new_ref_pts = [
                        (
                            pt[0] + (1.0 - cd / tot_d) * d0[0] + (cd / tot_d) * d1[0],
                            pt[1] + (1.0 - cd / tot_d) * d0[1] + (cd / tot_d) * d1[1],
                        )
                        for pt, cd in zip(new_ref_pts, cum_d)
                    ]

                dec_w_max = max(new_w_entry, new_w_exit)
                dec_rp = max(min_turn_radius - 0.5 * dec_w_max, 1.5) if (min_turn_radius > 0.0 and ln.odr_type == "driving") else 0.0
                dec_rn = (0.5 * dec_w_max + min_turn_radius) if (min_turn_radius > 0.0 and ln.odr_type == "driving") else 0.0
                new_len, new_pv = _fit_planview_xml(
                    new_ref_pts,
                    max_t_right=dec_w_max,
                    req_r_pos=dec_rp,
                    req_r_neg=dec_rn,
                    max_drivability_dev=max_drivability_dev,
                )
                if new_len < 0.30 or not new_pv:
                    continue

                new_ref_zs = _interp_zs_for_pts(
                    rspec.ref_pts, rspec.ref_zs, new_ref_pts, reverse_src=(not is_right)
                )

                new_rid = next_road_id
                next_road_id += 1
                old_lid = ln.odr_lane_id
                new_ln = _HdLaneSpec(
                    osm_way_id=ln.osm_way_id,
                    lane_index=ln.lane_index,
                    lane_type=ln.lane_type,
                    odr_type=ln.odr_type,
                    direction="forward",
                    boundary_left="",
                    boundary_right="",
                    successors=list(ln.successors),
                    maxspeed_kph=ln.maxspeed_kph,
                    turn_direction=ln.turn_direction,
                    pts_enu=pts_travel,
                    width_start=new_w_entry,
                    width_end=new_w_exit,
                    outer_marking="none",
                    outer_color="white",
                    outer_marking_source="none",
                    outer_mark_segments=[],
                    odr_lane_id=-1,
                )
                roads[new_rid] = _HdRoadSpec(
                    road_id=new_rid,
                    lane_group_id=f"{rspec.lane_group_id}_l{abs(old_lid)}",
                    name=rspec.name,
                    ref_pts=new_ref_pts,
                    length=new_len,
                    planview_xml=new_pv,
                    left_lanes=[],
                    right_lanes=[new_ln],
                    center_marking="none",
                    center_color="white",
                    center_marking_source="none",
                    center_mark_segments=[],
                    reversed_from_lg=False,
                    maxspeed_kph=rspec.maxspeed_kph,
                    junction_id=rspec.junction_id,
                    ref_zs=new_ref_zs,
                )
                lane_way_to_odr[ln.osm_way_id] = (new_rid, -1)

                # Rewire incoming edges for old_lid -> (new_rid, "start", -1)
                for src_rid, src_contact in list(end_incoming.get((rid, entry_contact), ())):
                    lkey_old = (src_rid, src_contact, rid, entry_contact)
                    old_pairs = lane_links_dir.get(lkey_old, [])
                    moved = [(sl, -1) for sl, dl in old_pairs if dl == old_lid]
                    kept = [(sl, dl) for sl, dl in old_pairs if dl != old_lid]
                    if moved:
                        lkey_new = (src_rid, src_contact, new_rid, "start")
                        for p_mv in moved:
                            if p_mv not in lane_links_dir[lkey_new]:
                                lane_links_dir[lkey_new].append(p_mv)
                        end_outgoing[(src_rid, src_contact)].add((new_rid, "start"))
                        end_incoming[(new_rid, "start")].add((src_rid, src_contact))
                        end_neighbors[(src_rid, src_contact)].add((new_rid, "start"))
                        end_neighbors[(new_rid, "start")].add((src_rid, src_contact))
                        if kept:
                            lane_links_dir[lkey_old] = kept
                        else:
                            lane_links_dir.pop(lkey_old, None)
                            end_outgoing[(src_rid, src_contact)].discard((rid, entry_contact))
                            end_incoming[(rid, entry_contact)].discard((src_rid, src_contact))
                            if (src_rid, src_contact) not in end_outgoing.get((rid, entry_contact), ()):
                                end_neighbors[(src_rid, src_contact)].discard((rid, entry_contact))
                                end_neighbors[(rid, entry_contact)].discard((src_rid, src_contact))

                # Rewire outgoing edges for old_lid -> (new_rid, "end", -1)
                for dst_rid, dst_contact in list(end_outgoing.get((rid, exit_contact), ())):
                    lkey_old = (rid, exit_contact, dst_rid, dst_contact)
                    old_pairs = lane_links_dir.get(lkey_old, [])
                    moved = [(-1, dl) for sl, dl in old_pairs if sl == old_lid]
                    kept = [(sl, dl) for sl, dl in old_pairs if sl != old_lid]
                    if moved:
                        lkey_new = (new_rid, "end", dst_rid, dst_contact)
                        for p_mv in moved:
                            if p_mv not in lane_links_dir[lkey_new]:
                                lane_links_dir[lkey_new].append(p_mv)
                        end_outgoing[(new_rid, "end")].add((dst_rid, dst_contact))
                        end_incoming[(dst_rid, dst_contact)].add((new_rid, "end"))
                        end_neighbors[(new_rid, "end")].add((dst_rid, dst_contact))
                        end_neighbors[(dst_rid, dst_contact)].add((new_rid, "end"))
                        if kept:
                            lane_links_dir[lkey_old] = kept
                        else:
                            lane_links_dir.pop(lkey_old, None)
                            end_outgoing[(rid, exit_contact)].discard((dst_rid, dst_contact))
                            end_incoming[(dst_rid, dst_contact)].discard((rid, exit_contact))
                            if (rid, exit_contact) not in end_outgoing.get((dst_rid, dst_contact), ()):
                                end_neighbors[(rid, exit_contact)].discard((dst_rid, dst_contact))
                                end_neighbors[(dst_rid, dst_contact)].discard((rid, exit_contact))

                # If outermost on this side, pop cleanly; otherwise neutralize in-place as a
                # non-drivable `type="none"` asphalt spacer so outer lanes (e.g. bike lanes)
                # preserve their exact 0.000 m lateral position without renumbering IDs.
                if idx_s == len(side_lanes) - 1:
                    side_lanes.pop(idx_s)
                else:
                    ln.lane_type = "boundary_gap"
                    ln.odr_type = "none"
                    ln.outer_marking = "none"
                    ln.outer_marking_source = "none"
                    ln.outer_mark_segments = []
                    ln.successors = []
                    ln.osm_way_id = f"{ln.osm_way_id}_spacer"

                junc_pinched_decomposed += 1

    # 6. Wire OpenDRIVE <road><link>, <lane><link>, and <junction><connection>
    # junction_id -> list of (incoming_road, connecting_road, contact_point, list[(from_lid, to_lid)])
    junction_connections: dict[int, list[tuple[int, int, str, list[tuple[int, int]]]]] = defaultdict(list)

    def _is_pinched_corridor_tip(rid_q: int, lid_q: int, contact_q: str) -> bool:
        rq = roads.get(rid_q)
        if rq is None or rq.junction_id != -1:
            return False
        for ln_q in rq.left_lanes + rq.right_lanes:
            if ln_q.odr_lane_id == lid_q:
                if ln_q.odr_type not in ODR_CARRIAGEWAY_TYPES:
                    return False
                w_here = ln_q.width_start if contact_q == "start" else ln_q.width_end
                w_other = ln_q.width_end if contact_q == "start" else ln_q.width_start
                return w_here < 0.80 and w_other >= 1.50
        return False

    corridor_pinched_links_pruned = 0

    def _assign_corridor_seam_links(
        rid_a: int,
        contact_a: str,
        rid_b: int,
        contact_b: str,
        l_map_a: dict[int, int],
    ) -> None:
        nonlocal corridor_pinched_links_pruned
        # Gather all directed pairs (a_lid, b_lid) across this corridor seam
        pairs: list[tuple[int, int]] = []
        for sl, dl in lane_links_dir.get((rid_a, contact_a, rid_b, contact_b), ()):
            pairs.append((sl, dl))
        for sl, dl in lane_links_dir.get((rid_b, contact_b, rid_a, contact_a), ()):
            pairs.append((dl, sl))

        # Group by a_lid and by b_lid to detect when a wider continuing sibling
        # shares the seam target with a pinched (<0.80m) lane drop or turn-pocket start.
        wide_a_for_b: dict[int, list[int]] = defaultdict(list)
        wide_b_for_a: dict[int, list[int]] = defaultdict(list)
        for al, bl in pairs:
            if not _is_pinched_corridor_tip(rid_a, al, contact_a):
                wide_a_for_b[bl].append(al)
            if not _is_pinched_corridor_tip(rid_b, bl, contact_b):
                wide_b_for_a[al].append(bl)

        # Sort so widest continuing pairs are written last (never overwritten by a pinched tip)
        for al, bl in pairs:
            a_pinched = _is_pinched_corridor_tip(rid_a, al, contact_a)
            b_pinched = _is_pinched_corridor_tip(rid_b, bl, contact_b)
            if a_pinched and wide_a_for_b.get(bl):
                corridor_pinched_links_pruned += 1
                continue
            if b_pinched and wide_b_for_a.get(al):
                corridor_pinched_links_pruned += 1
                continue
            l_map_a[al] = bl

    for rid, rspec in roads.items():
        for contact in ("start", "end"):
            nbs = list(end_neighbors.get((rid, contact), ()))
            if not nbs:
                continue

            if rspec.junction_id == -1:
                # Corridor road
                conn_jids = {roads[nr].junction_id for nr, _ in nbs if roads[nr].junction_id != -1}
                if conn_jids:
                    # Prefer the junction ID with the most connecting roads at this end
                    best_jid = max(
                        conn_jids,
                        key=lambda jid: sum(1 for nr, _ in nbs if roads[nr].junction_id == jid),
                    )
                    if contact == "start":
                        rspec.pred_element = ("junction", best_jid, None)
                    else:
                        rspec.succ_element = ("junction", best_jid, None)
                elif len(nbs) == 1:
                    nr, nc = nbs[0]
                    if contact == "start":
                        rspec.pred_element = ("road", nr, nc)
                    else:
                        rspec.succ_element = ("road", nr, nc)
                    l_map = rspec.lane_pred_links if contact == "start" else rspec.lane_succ_links
                    _assign_corridor_seam_links(rid, contact, nr, nc, l_map)
                else:
                    # Multiple non-junction neighbors: pick the closest-collinear single road link
                    nr, nc = nbs[0]
                    if contact == "start":
                        rspec.pred_element = ("road", nr, nc)
                    else:
                        rspec.succ_element = ("road", nr, nc)
                    l_map = rspec.lane_pred_links if contact == "start" else rspec.lane_succ_links
                    _assign_corridor_seam_links(rid, contact, nr, nc, l_map)
            else:
                # Connecting road inside junction J: link directly to its corridor road neighbor (if any)
                corridor_nbs = [(nr, nc) for nr, nc in nbs if roads[nr].junction_id == -1]
                chosen = corridor_nbs[0] if corridor_nbs else nbs[0]
                nr, nc = chosen
                if contact == "start":
                    rspec.pred_element = ("road", nr, nc)
                else:
                    rspec.succ_element = ("road", nr, nc)
                l_map = rspec.lane_pred_links if contact == "start" else rspec.lane_succ_links
                for src_l, dst_l in lane_links_dir.get((rid, contact, nr, nc), ()):
                    if _is_pinched_corridor_tip(nr, dst_l, nc):
                        # Prefer a wider continuing sibling on nr if one exists for src_l
                        w_sibs = [
                            d2 for s2, d2 in lane_links_dir.get((rid, contact, nr, nc), ())
                            if s2 == src_l and not _is_pinched_corridor_tip(nr, d2, nc)
                        ]
                        if w_sibs:
                            corridor_pinched_links_pruned += 1
                            continue
                    l_map[src_l] = dst_l
                for src_l, dst_l in lane_links_dir.get((nr, nc, rid, contact), ()):
                    if _is_pinched_corridor_tip(nr, src_l, nc):
                        w_sibs = [
                            s2 for s2, d2 in lane_links_dir.get((nr, nc, rid, contact), ())
                            if d2 == dst_l and not _is_pinched_corridor_tip(nr, s2, nc)
                        ]
                        if w_sibs:
                            corridor_pinched_links_pruned += 1
                            continue
                    l_map[dst_l] = src_l

                # Emit <junction><connection> for EVERY incoming corridor road entering this connecting road
                for in_rid, in_contact in end_incoming.get((rid, contact), ()):
                    if roads[in_rid].junction_id == -1:
                        raw_pairs = lane_links_dir.get((in_rid, in_contact, rid, contact), [])
                        wide_in_for_to = {
                            to_l for fr_l, to_l in raw_pairs
                            if not _is_pinched_corridor_tip(in_rid, fr_l, in_contact)
                        }
                        l_pairs = [
                            (fr_l, to_l) for fr_l, to_l in raw_pairs
                            if not (_is_pinched_corridor_tip(in_rid, fr_l, in_contact) and to_l in wide_in_for_to)
                        ]
                        if l_pairs:
                            junction_connections[rspec.junction_id].append((in_rid, rid, contact, l_pairs))

        # Add corridor sidewalks on non-junction roads (including outside curbside parking/shoulder lanes)
        if add_corridor_sidewalks and rspec.junction_id == -1:
            if not rspec.left_lanes or rspec.left_lanes[-1].odr_type != "sidewalk":
                rspec.add_left_sidewalk = True
            if not rspec.right_lanes or rspec.right_lanes[-1].odr_type != "sidewalk":
                rspec.add_right_sidewalk = True

    # 6a-bis. Promote mis-tagged `non_driving` junction connectors that directly link
    # a `cycling` (`biking`) lane at BOTH ends (e.g., HERE HDLM junction corner turns
    # where the turn connector between two bike lanes was labelled `non_driving`).
    bike_end_grid: dict[tuple[int, int], list[tuple[float, float, int]]] = defaultdict(list)
    for rid_b, rspec_b in roads.items():
        for ln_b in rspec_b.left_lanes + rspec_b.right_lanes:
            if ln_b.odr_type == "biking" and len(ln_b.pts_enu) >= 2:
                for ep in (ln_b.pts_enu[0], ln_b.pts_enu[-1]):
                    bike_end_grid[(int(math.floor(ep[0] / 5.0)), int(math.floor(ep[1] / 5.0)))].append(
                        (ep[0], ep[1], rid_b)
                    )

    def _touches_other_bike_lane(pt: tuple[float, float], self_rid: int, tol_m: float = 0.85) -> bool:
        gx, gy = int(math.floor(pt[0] / 5.0)), int(math.floor(pt[1] / 5.0))
        tol2 = tol_m * tol_m
        for ix in (gx - 1, gx, gx + 1):
            for iy in (gy - 1, gy, gy + 1):
                for bx, by, brid in bike_end_grid.get((ix, iy), ()):
                    if brid != self_rid and (pt[0] - bx) ** 2 + (pt[1] - by) ** 2 <= tol2:
                        return True
        return False

    promoted_junc_bike = 0
    for rid_j, rspec_j in roads.items():
        if rspec_j.junction_id == -1:
            continue
        for ln_j in rspec_j.left_lanes + rspec_j.right_lanes:
            if ln_j.lane_type == "boundary_gap":
                ln_j.odr_type = "none"
                ln_j.outer_marking = "none"
                continue
            if (
                ln_j.lane_type == "non_driving"
                and ln_j.odr_type == "shoulder"
                and len(ln_j.pts_enu) >= 2
                and 0.50 <= max(ln_j.width_start, ln_j.width_end) <= 3.0
                and _touches_other_bike_lane(ln_j.pts_enu[0], rid_j)
                and _touches_other_bike_lane(ln_j.pts_enu[-1], rid_j)
            ):
                ln_j.lane_type = "cycling"
                ln_j.odr_type = "biking"
                promoted_junc_bike += 1

    # 6b. G1 Corridor-Seam Tangent Alignment + Category 1b & Category 3 Lane Tapers & Harmonization
    # Eliminates triangular hairline cracks at curved<->straight corridor seams, adds smooth
    # cubic S-curve tapers on abrupt corridor lane drops/starts, and harmonizes head-on
    # 2-way -> 1-way dead-end stubs into tapered curbside shoulders (parking bays) so AD
    # traffic never enters an unroutable dead-end trap.
    def _unit_dir(p0: tuple[float, float], p1: tuple[float, float]) -> tuple[float, float]:
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        L = math.hypot(dx, dy)
        return (dx / L, dy / L) if L > 1e-6 else (1.0, 0.0)

    corridor_pairs_seen: set[tuple[tuple[int, str], tuple[int, str]]] = set()
    seam_tangents: dict[int, list[tuple[float, float] | None]] = {}  # rid -> [start_t, end_t]

    for rid_a, ra in roads.items():
        if ra.junction_id != -1:
            continue
        for end_a, link_a in (("start", ra.pred_element), ("end", ra.succ_element)):
            if not link_a or link_a[0] != "road":
                continue
            rid_b, end_b = link_a[1], link_a[2]
            if rid_b not in roads or end_b is None:
                continue
            rb = roads[rid_b]
            if rb.junction_id != -1:
                continue
            pair_key = (
                ((rid_a, end_a), (rid_b, end_b))
                if (rid_a, end_a) < (rid_b, end_b)
                else ((rid_b, end_b), (rid_a, end_a))
            )
            if pair_key in corridor_pairs_seen:
                continue
            corridor_pairs_seen.add(pair_key)

            # (i) G1 endpoint tangent alignment (prevents triangular hairline seam cracks).
            # Two linked corridor roads can have an exact 0 mm lane-to-lane seam while their
            # OpenDRIVE reference lines are laterally shifted by 1-4 m whenever a leftmost lane
            # or non-driving shoulder starts/ends at the seam (e.g., Unter den Linden). Check
            # longitudinal gap (<= 0.60 m) and lateral shift (<= 4.5 m) rather than radial 0.40 m!
            pa = ra.ref_pts[0] if end_a == "start" else ra.ref_pts[-1]
            pb = rb.ref_pts[0] if end_b == "start" else rb.ref_pts[-1]
            ta_s = _unit_dir(ra.ref_pts[0], ra.ref_pts[1]) if end_a == "start" else _unit_dir(ra.ref_pts[-2], ra.ref_pts[-1])
            tb_s = _unit_dir(rb.ref_pts[0], rb.ref_pts[1]) if end_b == "start" else _unit_dir(rb.ref_pts[-2], rb.ref_pts[-1])
            dx_ab, dy_ab = pb[0] - pa[0], pb[1] - pa[1]
            long_gap = abs(dx_ab * ta_s[0] + dy_ab * ta_s[1])
            lat_shift = abs(-dx_ab * ta_s[1] + dy_ab * ta_s[0])
            if long_gap <= 0.60 and lat_shift <= 4.50:
                # Expected alignment: same sign if start<->end, opposite sign if start<->start or end<->end
                sign_rel = 1.0 if end_a != end_b else -1.0
                tb_in_a = (sign_rel * tb_s[0], sign_rel * tb_s[1])
                dot_t = max(-1.0, min(1.0, ta_s[0] * tb_in_a[0] + ta_s[1] * tb_in_a[1]))
                ang_deg = math.degrees(math.acos(dot_t))
                if 0.03 < ang_deg <= 25.0:
                    # Align BOTH meeting roads (whether 2-node straight or multi-node curved)
                    # to their shared unit bisector tangent for exact 0.000 deg G1 continuity.
                    avg_a = _unit_dir((0.0, 0.0), (ta_s[0] + tb_in_a[0], ta_s[1] + tb_in_a[1]))
                    slot_a = seam_tangents.setdefault(rid_a, [None, None])
                    slot_a[0 if end_a == "start" else 1] = avg_a
                    slot_b = seam_tangents.setdefault(rid_b, [None, None])
                    slot_b[0 if end_b == "start" else 1] = (sign_rel * avg_a[0], sign_rel * avg_a[1])

            # (ii) Category 1b & Category 3: Smooth cubic S-curve tapers & dead-end opposing-lane harmonization
            # When end_a != end_b (start<->end), road A's left matches B's left and A's right matches B's right.
            # When end_a == end_b (start<->start or end<->end), A's left matches B's right and vice versa!
            same_orient = end_a != end_b
            for r_cur, cur_end, r_oth, oth_end in (
                (ra, end_a, rb, end_b),
                (rb, end_b, ra, end_a),
            ):
                if r_cur.length < 4.0:
                    continue
                for cur_side in ("left", "right"):
                    oth_side = cur_side if same_orient else ("right" if cur_side == "left" else "left")
                    cur_lanes = r_cur.left_lanes if cur_side == "left" else r_cur.right_lanes
                    oth_lanes = r_oth.left_lanes if oth_side == "left" else r_oth.right_lanes
                    cur_drv = [ln for ln in cur_lanes if ln.odr_type in ODR_CARRIAGEWAY_TYPES]
                    oth_drv = [ln for ln in oth_lanes if ln.odr_type in ODR_CARRIAGEWAY_TYPES]
                    # Only count lanes that are actually open/wide (>0.6m) at this seam; lanes
                    # that ALREADY tapered smoothly to ~0.05m in HERE HDLM (e.g., Wilhelmstraße
                    # merge/diverge wedges) must NOT trigger a second taper on the continuing lane!
                    active_cur_drv = [
                        ln for ln in cur_drv
                        if (ln.width_start if cur_end == "start" else ln.width_end) > 0.6
                    ]
                    active_oth_drv = [
                        ln for ln in oth_drv
                        if (ln.width_start if oth_end == "start" else ln.width_end) > 0.6
                    ]
                    if len(active_cur_drv) <= len(active_oth_drv):
                        continue

                    # Excess active driving lanes on `cur_side` of `r_cur` that drop at `cur_end`
                    excess_count = len(active_cur_drv) - len(active_oth_drv)
                    excess_lanes = active_cur_drv[-excess_count:]  # outermost active driving lanes
                    is_true_2way_to_1way = (len(active_oth_drv) == 0) and bool(r_cur.left_lanes and r_cur.right_lanes)
                    taper_len = min(15.0, max(4.0, 0.45 * r_cur.length))

                    # Guard Category 1b against lane-type transitions (e.g., driving -> biking/shoulder
                    # at the SAME total carriageway width, like Unter den Linden LG 71154401435 -> 71181901435):
                    # only taper when total carriageway width genuinely narrows by > 1.2 m AND the
                    # lane has no live continuation link across the seam.
                    cur_tot_w = sum(
                        (ln.width_start if cur_end == "start" else ln.width_end)
                        for ln in cur_lanes
                        if ln.odr_type != "sidewalk"
                    )
                    oth_tot_w = sum(
                        (ln.width_start if oth_end == "start" else ln.width_end)
                        for ln in oth_lanes
                        if ln.odr_type != "sidewalk"
                    )
                    cur_lmap = r_cur.lane_pred_links if cur_end == "start" else r_cur.lane_succ_links

                    for ln in excess_lanes:
                        w_at_end = ln.width_start if cur_end == "start" else ln.width_end
                        # Category 3: Opposing lane on a 2-way road meeting a 1-way road head-on
                        if is_true_2way_to_1way:
                            # Right lane (lid < 0) travels start->end; left lane (lid > 0) travels end->start
                            flows_into_seam = (
                                (ln.odr_lane_id < 0 and cur_end == "end")
                                or (ln.odr_lane_id > 0 and cur_end == "start")
                            )
                            if flows_into_seam:
                                # Unroutable head-on dead-end stub (e.g., Bertolt-Brecht-Platz):
                                # convert to paved curbside shoulder/parking bay tapering smoothly to 0.02 m
                                ln.odr_type = "shoulder"
                                r_cur.lane_pred_links.pop(ln.odr_lane_id, None)
                                r_cur.lane_succ_links.pop(ln.odr_lane_id, None)
                                # Purge any junction connections targeting this converted shoulder lane
                                for jid_k, conns_k in junction_connections.items():
                                    for c_i in range(len(conns_k)):
                                        in_r, conn_r, cp_r, lp_r = conns_k[c_i]
                                        if in_r == r_cur.road_id:
                                            conns_k[c_i] = (in_r, conn_r, cp_r, [(f, t) for f, t in lp_r if f != ln.odr_lane_id])
                                        if conn_r == r_cur.road_id:
                                            conns_k[c_i] = (in_r, conn_r, cp_r, [(f, t) for f, t in lp_r if t != ln.odr_lane_id])
                                # Also purge any other road's lane links pointing into this converted shoulder
                                for orid_k, orspec_k in roads.items():
                                    if orspec_k.pred_element and orspec_k.pred_element[0] == "road" and orspec_k.pred_element[1] == r_cur.road_id:
                                        for k_l in [k for k, v in orspec_k.lane_pred_links.items() if v == ln.odr_lane_id]:
                                            del orspec_k.lane_pred_links[k_l]
                                    if orspec_k.succ_element and orspec_k.succ_element[0] == "road" and orspec_k.succ_element[1] == r_cur.road_id:
                                        for k_l in [k for k, v in orspec_k.lane_succ_links.items() if v == ln.odr_lane_id]:
                                            del orspec_k.lane_succ_links[k_l]
                                # Only taper the converted dead-end shoulder bay; NEVER crush a live outgoing lane!
                                if w_at_end > 1.0:
                                    if cur_end == "start":
                                        ln.taper_start_len = max(ln.taper_start_len, taper_len)
                                    else:
                                        ln.taper_end_len = max(ln.taper_end_len, taper_len)
                        else:
                            # Category 1b: Same-direction abrupt lane drop (e.g. 3->2, 2->1)
                            if (
                                w_at_end > 1.2
                                and (cur_tot_w - oth_tot_w) > 1.2
                                and ln.odr_lane_id not in cur_lmap
                            ):
                                if cur_end == "start":
                                    ln.taper_start_len = max(ln.taper_start_len, taper_len)
                                else:
                                    ln.taper_end_len = max(ln.taper_end_len, taper_len)

    def _road_active_curvature_bounds(rs: _HdRoadSpec) -> tuple[float, float, float, float]:
        return _lanes_curvature_bounds(rs.left_lanes, rs.right_lanes, min_turn_radius=min_turn_radius)

    # Pass 1: Re-fit planView for any corridor road that received a G1 seam tangent pin
    for rid_t, (st_t, en_t) in seam_tangents.items():
        rspec_t = roads[rid_t]
        ml, mr, rp, rn = _road_active_curvature_bounds(rspec_t)
        new_l, new_pv = _fit_planview_xml(
            rspec_t.ref_pts,
            start_tangent=st_t,
            end_tangent=en_t,
            max_t_left=ml,
            max_t_right=mr,
            req_r_pos=rp,
            req_r_neg=rn,
            max_drivability_dev=max_drivability_dev,
        )
        if new_l >= 0.30 and new_pv:
            rspec_t.length = new_l
            rspec_t.planview_xml = new_pv

    # Pass 2: G1 Seam-Tangent Alignment for Junction Connecting Roads (Corridor -> Connecting Road)
    # Every connecting road attached to a corridor road inherits the corridor road's exact fitted
    # endpoint heading (sign-adjusted for start<->start / end<->end contact), preserving lane
    # boundary continuity for single-lane, multi-lane, split/merge, and both road orientations
    # without bending the shared corridor approach.
    corridor_end_tangents: dict[int, tuple[tuple[float, float], tuple[float, float]]] = {}
    for rid_c, rspec_c in roads.items():
        if rspec_c.junction_id == -1:
            corridor_end_tangents[rid_c] = _planview_end_tangents(rspec_c.planview_xml, rspec_c.ref_pts)

    junc_seam_tangents: dict[int, list[tuple[float, float] | None]] = {}  # rid -> [start_t, end_t]
    for rid_j, rj in roads.items():
        if rj.junction_id == -1 or len(rj.ref_pts) < 2:
            continue
        for end_j, link_j in (("start", rj.pred_element), ("end", rj.succ_element)):
            # Prefer the corridor road in pred_element/succ_element, else any corridor neighbor
            corr_nb: tuple[int, str] | None = None
            if link_j and link_j[0] == "road" and link_j[1] in corridor_end_tangents and link_j[2] is not None:
                corr_nb = (link_j[1], link_j[2])
            else:
                for nr, nc in end_neighbors.get((rid_j, end_j), ()):
                    if nr in corridor_end_tangents:
                        corr_nb = (nr, nc)
                        break
            if corr_nb is None:
                continue
            nb_rid, nb_end = corr_nb
            t_st_nb, t_en_nb = corridor_end_tangents[nb_rid]
            t_nb = t_st_nb if nb_end == "start" else t_en_nb
            sign_rel = 1.0 if end_j != nb_end else -1.0
            target_t = (sign_rel * t_nb[0], sign_rel * t_nb[1])

            tj_chord = (
                _unit_dir(rj.ref_pts[0], rj.ref_pts[1])
                if end_j == "start"
                else _unit_dir(rj.ref_pts[-2], rj.ref_pts[-1])
            )
            dot_t = max(-1.0, min(1.0, tj_chord[0] * target_t[0] + tj_chord[1] * target_t[1]))
            ang_deg = math.degrees(math.acos(dot_t))
            if ang_deg <= 60.0:
                slot_j = junc_seam_tangents.setdefault(rid_j, [None, None])
                slot_j[0 if end_j == "start" else 1] = target_t

    # Pass 3: G1 Seam-Tangent Alignment for Chained Junction <-> Junction Connecting Road Seams
    junc_pairs_seen: set[tuple[tuple[int, str], tuple[int, str]]] = set()
    for rid_a, ra in roads.items():
        if ra.junction_id == -1 or len(ra.ref_pts) < 2:
            continue
        for end_a, link_a in (("start", ra.pred_element), ("end", ra.succ_element)):
            slot_a_idx = 0 if end_a == "start" else 1
            if rid_a in junc_seam_tangents and junc_seam_tangents[rid_a][slot_a_idx] is not None:
                continue
            cand_nb: tuple[int, str] | None = None
            if link_a and link_a[0] == "road" and link_a[1] in roads and link_a[1] != rid_a and link_a[2] is not None:
                if roads[link_a[1]].junction_id != -1:
                    cand_nb = (link_a[1], link_a[2])
            if cand_nb is None:
                for nr, nc in end_neighbors.get((rid_a, end_a), ()):
                    if nr != rid_a and nr in roads and roads[nr].junction_id != -1:
                        cand_nb = (nr, nc)
                        break
            if cand_nb is None:
                continue
            rid_b, end_b = cand_nb
            rb = roads[rid_b]
            if len(rb.ref_pts) < 2:
                continue
            pair_key = (
                ((rid_a, end_a), (rid_b, end_b))
                if (rid_a, end_a) < (rid_b, end_b)
                else ((rid_b, end_b), (rid_a, end_a))
            )
            if pair_key in junc_pairs_seen:
                continue
            junc_pairs_seen.add(pair_key)

            sign_rel = 1.0 if end_a != end_b else -1.0
            slot_b_idx = 0 if end_b == "start" else 1
            tb_pinned = (
                junc_seam_tangents[rid_b][slot_b_idx]
                if rid_b in junc_seam_tangents
                else None
            )
            ta_chord = (
                _unit_dir(ra.ref_pts[0], ra.ref_pts[1])
                if end_a == "start"
                else _unit_dir(ra.ref_pts[-2], ra.ref_pts[-1])
            )
            if tb_pinned is not None:
                target_a = (sign_rel * tb_pinned[0], sign_rel * tb_pinned[1])
                dot_t = max(-1.0, min(1.0, ta_chord[0] * target_a[0] + ta_chord[1] * target_a[1]))
                if math.degrees(math.acos(dot_t)) <= 60.0:
                    slot_a = junc_seam_tangents.setdefault(rid_a, [None, None])
                    slot_a[slot_a_idx] = target_a
            else:
                tb_chord = (
                    _unit_dir(rb.ref_pts[0], rb.ref_pts[1])
                    if end_b == "start"
                    else _unit_dir(rb.ref_pts[-2], rb.ref_pts[-1])
                )
                tb_in_a = (sign_rel * tb_chord[0], sign_rel * tb_chord[1])
                dot_t = max(-1.0, min(1.0, ta_chord[0] * tb_in_a[0] + ta_chord[1] * tb_in_a[1]))
                ang_deg = math.degrees(math.acos(dot_t))
                if 0.03 < ang_deg <= 45.0:
                    avg_a = _unit_dir((0.0, 0.0), (ta_chord[0] + tb_in_a[0], ta_chord[1] + tb_in_a[1]))
                    slot_a = junc_seam_tangents.setdefault(rid_a, [None, None])
                    slot_a[slot_a_idx] = avg_a
                    slot_b = junc_seam_tangents.setdefault(rid_b, [None, None])
                    slot_b[slot_b_idx] = (sign_rel * avg_a[0], sign_rel * avg_a[1])

    # Re-fit planView for all junction connecting roads that received G1 seam tangent pins
    for rid_j, (st_j, en_j) in junc_seam_tangents.items():
        rspec_j = roads[rid_j]
        ml, mr, rp, rn = _road_active_curvature_bounds(rspec_j)
        new_l, new_pv = _fit_planview_xml(
            rspec_j.ref_pts,
            start_tangent=st_j,
            end_tangent=en_j,
            max_t_left=ml,
            max_t_right=mr,
            req_r_pos=rp,
            req_r_neg=rn,
            max_drivability_dev=max_drivability_dev,
        )
        if new_l >= 0.30 and new_pv:
            rspec_j.length = new_l
            rspec_j.planview_xml = new_pv

    # Suppress any synthetic corridor sidewalk that would overlap another HD road's
    # non-sidewalk lanes (driving, shoulder/tram/median, biking, parking — e.g., back-to-back
    # opposing one-way carriageways with zero physical median such as Friedrichstraße,
    # Leipziger Straße, or Spandauer Straße).
    if add_corridor_sidewalks:
        drv_seg_grid: dict[tuple[int, int], list[tuple[float, float, float, float, float, float, float, int]]] = defaultdict(list)
        for rid, rspec in roads.items():
            for ln in rspec.left_lanes + rspec.right_lanes:
                if ln.odr_type == "sidewalk" or len(ln.pts_enu) < 2:
                    continue
                pts = ln.pts_enu
                cum_l = [0.0]
                for i in range(len(pts) - 1):
                    cum_l.append(cum_l[-1] + math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]))
                tot_ln = max(cum_l[-1], 1e-6)
                for i in range(len(pts) - 1):
                    x0, y0 = pts[i]
                    x1, y1 = pts[i + 1]
                    dx, dy = x1 - x0, y1 - y0
                    l2 = dx * dx + dy * dy
                    if l2 < 1e-6:
                        continue
                    f0 = cum_l[i] / tot_ln
                    f1 = cum_l[i + 1] / tot_ln
                    hw0 = 0.5 * (ln.width_start + f0 * (ln.width_end - ln.width_start))
                    hw1 = 0.5 * (ln.width_start + f1 * (ln.width_end - ln.width_start))
                    seg = (x0, y0, dx, dy, l2, hw0, hw1, rid)
                    for cx in range(int(math.floor(min(x0, x1) / 20.0)), int(math.floor(max(x0, x1) / 20.0)) + 1):
                        for cy in range(int(math.floor(min(y0, y1) / 20.0)), int(math.floor(max(y0, y1) / 20.0)) + 1):
                            drv_seg_grid[(cx, cy)].append(seg)

        def _direct_corridor_neighbors(rid_self: int) -> set[int]:
            r_self = roads[rid_self]
            skip: set[int] = {rid_self}
            for el in (r_self.pred_element, r_self.succ_element):
                if el is not None and el[0] == "road":
                    n_rid = int(el[1])
                    if n_rid in roads and roads[n_rid].junction_id == -1:
                        skip.add(n_rid)
            return skip

        def _sidewalk_hits_other_driving(
            rid_self: int,
            sw_center_pts: list[tuple[float, float]],
            strip_half_w: float | None = None,
            extra_margin: float = 0.15,
        ) -> bool:
            if len(sw_center_pts) < 2:
                return False
            skip_rids = _direct_corridor_neighbors(rid_self)
            # Sample 5 evenly spaced interior points along the proposed strip centerline
            cum = [0.0]
            for i in range(len(sw_center_pts) - 1):
                cum.append(cum[-1] + math.hypot(
                    sw_center_pts[i + 1][0] - sw_center_pts[i][0],
                    sw_center_pts[i + 1][1] - sw_center_pts[i][1],
                ))
            tot_l = cum[-1]
            if tot_l < 0.2:
                return False
            hits = 0
            sw_half_w = (0.5 * default_sidewalk_width) if strip_half_w is None else strip_half_w
            for frac in (0.15, 0.30, 0.50, 0.70, 0.85):
                target_s = tot_l * frac
                px, py = sw_center_pts[0]
                for i in range(len(cum) - 1):
                    if cum[i + 1] >= target_s:
                        seg_l = max(cum[i + 1] - cum[i], 1e-6)
                        t = (target_s - cum[i]) / seg_l
                        px = sw_center_pts[i][0] + t * (sw_center_pts[i + 1][0] - sw_center_pts[i][0])
                        py = sw_center_pts[i][1] + t * (sw_center_pts[i + 1][1] - sw_center_pts[i][1])
                        break
                cx, cy = int(math.floor(px / 20.0)), int(math.floor(py / 20.0))
                hit = False
                for gx in (cx - 1, cx, cx + 1):
                    for gy in (cy - 1, cy, cy + 1):
                        for x0, y0, dx, dy, l2, ohw0, ohw1, orid in drv_seg_grid.get((gx, gy), ()):
                            if orid in skip_rids:
                                continue
                            u = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / l2))
                            ohw = ohw0 + u * (ohw1 - ohw0)
                            d = math.hypot(px - (x0 + u * dx), py - (y0 + u * dy))
                            if d < ohw + sw_half_w + extra_margin:
                                hit = True
                                break
                        if hit:
                            break
                    if hit:
                        break
                if hit:
                    hits += 1
            return hits >= 2

        # Complementary tapered outer shoulder pass (Bug B):
        # When a corridor road's outer lane tapers open from a pinch right after a predecessor
        # carrying a wide curbside parking shoulder (or tapers closed right into a successor's
        # wide parking shoulder), taper the synthetic outer gutter shoulder smoothly from the
        # neighbor's curb line to `curb_gutter_buffer_width` so the triangular transition wedge
        # is paved asphalt and the outer curb/sidewalk stays straight and unbroken.
        def _neighbor_side_outer_info(
            link_el: tuple[str, int, str | None] | None,
            my_side: str,
            my_end: str,
        ) -> tuple[float, bool] | None:
            if link_el is None or link_el[0] != "road":
                return None
            n_rid = int(link_el[1])
            n_cp = link_el[2]
            if n_rid not in roads or roads[n_rid].junction_id != -1:
                return None
            n_r = roads[n_rid]
            # Same orientation when my start links to neighbor end, or my end links to neighbor start
            same_dir = (my_end == "start" and n_cp == "end") or (my_end == "end" and n_cp == "start")
            n_side = my_side if same_dir else ("right" if my_side == "left" else "left")
            n_at_end = (n_cp == "end")
            n_lanes = n_r.left_lanes if n_side == "left" else n_r.right_lanes
            if not n_lanes:
                return None
            tot_w = sum((ln.width_end if n_at_end else ln.width_start) for ln in n_lanes)
            outer_ln = n_lanes[-1]
            outer_w = outer_ln.width_end if n_at_end else outer_ln.width_start
            has_wide_sh = (
                outer_ln.odr_type == "shoulder"
                and outer_ln.taper_start_len <= 0.0
                and outer_ln.taper_end_len <= 0.0
                and outer_w >= 1.50
            )
            return tot_w, has_wide_sh

        for rid, rspec in roads.items():
            if rspec.junction_id != -1 or rspec.length < 1.5 or curb_gutter_buffer_width <= 0.01:
                continue
            for side_name, side_lanes, sgn in (
                ("left", rspec.left_lanes, +1.0),
                ("right", rspec.right_lanes, -1.0),
            ):
                if not side_lanes:
                    continue
                outer_ln = side_lanes[-1]
                if (
                    outer_ln.odr_type == "shoulder"
                    and outer_ln.taper_start_len <= 0.0
                    and outer_ln.taper_end_len <= 0.0
                ):
                    continue
                if outer_ln.taper_start_len > 0.0 or outer_ln.taper_end_len > 0.0:
                    continue
                w0 = sum(ln.width_start for ln in side_lanes)
                w1 = sum(ln.width_end for ln in side_lanes)
                if abs(w1 - w0) < 0.80:
                    continue
                g0 = curb_gutter_buffer_width
                g1 = curb_gutter_buffer_width
                changed = False
                if w0 < w1 - 0.80:
                    # Opening taper at s=0: match predecessor's wide curbside shoulder
                    p_info = _neighbor_side_outer_info(rspec.pred_element, side_name, "start")
                    if p_info is not None and p_info[1] and (p_info[0] - w0) >= 1.0:
                        g0 = min(5.5, max(curb_gutter_buffer_width, p_info[0] - w0))
                        changed = True
                elif w1 < w0 - 0.80:
                    # Closing taper at s=L: match successor's wide curbside shoulder
                    s_info = _neighbor_side_outer_info(rspec.succ_element, side_name, "end")
                    if s_info is not None and s_info[1] and (s_info[0] - w1) >= 1.0:
                        g1 = min(5.5, max(curb_gutter_buffer_width, s_info[0] - w1))
                        changed = True
                if changed:
                    # Verify the complementary asphalt shoulder strip does not intrude on another road
                    sh_pts = _offset_polyline_left_varying(
                        rspec.ref_pts,
                        sgn * (w0 + 0.5 * g0),
                        sgn * (w1 + 0.5 * g1),
                    )
                    if not _sidewalk_hits_other_driving(rid, sh_pts, strip_half_w=0.25 * (g0 + g1), extra_margin=0.05):
                        if side_name == "left":
                            rspec.left_gutter_start = g0
                            rspec.left_gutter_end = g1
                        else:
                            rspec.right_gutter_start = g0
                            rspec.right_gutter_end = g1

        # Now test corridor sidewalks using the exact linearly tapered outer curb offset
        for rid, rspec in roads.items():
            if rspec.junction_id != -1:
                continue
            if rspec.add_left_sidewalk:
                l_w0 = sum(ln.width_start for ln in rspec.left_lanes)
                l_w1 = sum(ln.width_end for ln in rspec.left_lanes)
                has_sh_l = bool(
                    rspec.left_lanes
                    and rspec.left_lanes[-1].odr_type == "shoulder"
                    and rspec.left_lanes[-1].taper_start_len <= 0.0
                    and rspec.left_lanes[-1].taper_end_len <= 0.0
                )
                buf0 = 0.0 if has_sh_l else (rspec.left_gutter_start if rspec.left_gutter_start is not None else curb_gutter_buffer_width)
                buf1 = 0.0 if has_sh_l else (rspec.left_gutter_end if rspec.left_gutter_end is not None else curb_gutter_buffer_width)
                sw_pts = _offset_polyline_left_varying(
                    rspec.ref_pts,
                    +(l_w0 + buf0 + 0.5 * default_sidewalk_width),
                    +(l_w1 + buf1 + 0.5 * default_sidewalk_width),
                )
                if _sidewalk_hits_other_driving(rid, sw_pts):
                    rspec.add_left_sidewalk = False
            if rspec.add_right_sidewalk:
                r_w0 = sum(ln.width_start for ln in rspec.right_lanes)
                r_w1 = sum(ln.width_end for ln in rspec.right_lanes)
                has_sh_r = bool(
                    rspec.right_lanes
                    and rspec.right_lanes[-1].odr_type == "shoulder"
                    and rspec.right_lanes[-1].taper_start_len <= 0.0
                    and rspec.right_lanes[-1].taper_end_len <= 0.0
                )
                buf0 = 0.0 if has_sh_r else (rspec.right_gutter_start if rspec.right_gutter_start is not None else curb_gutter_buffer_width)
                buf1 = 0.0 if has_sh_r else (rspec.right_gutter_end if rspec.right_gutter_end is not None else curb_gutter_buffer_width)
                sw_pts = _offset_polyline_left_varying(
                    rspec.ref_pts,
                    -(r_w0 + buf0 + 0.5 * default_sidewalk_width),
                    -(r_w1 + buf1 + 0.5 * default_sidewalk_width),
                )
                if _sidewalk_hits_other_driving(rid, sw_pts):
                    rspec.add_right_sidewalk = False

    # Guarantee every road with junction_id != -1 is referenced by at least one
    # <junction><connection>. CARLA's LibCarla Map::GenerateChunkedMesh() ONLY meshes
    # junction roads listed in junction.GetConnections() (and GenerateJunctionFill only
    # paves wedges between them), so unreferenced junction roads (chained connectors inside
    # complex intersections or boundary connectors with no HD predecessor) would otherwise
    # vanish completely!
    referenced_conn_roads: set[int] = {
        conn_rid for conns in junction_connections.values() for (_, conn_rid, _, _) in conns
    }
    for rid, rspec in roads.items():
        if rspec.junction_id == -1 or rid in referenced_conn_roads:
            continue
        added = False
        # 1) Prefer any incoming connecting road (chained junction connector)
        for contact in ("start", "end"):
            for in_rid, in_contact in end_incoming.get((rid, contact), ()):
                l_pairs = lane_links_dir.get((in_rid, in_contact, rid, contact), [])
                if l_pairs:
                    junction_connections[rspec.junction_id].append((in_rid, rid, contact, l_pairs))
                    added = True
        # 2) Boundary-entry connecting road (no HD incoming road because HD coverage ends here):
        #    self-reference incomingRoad=rid so LibCarla meshes its lanes and includes it in
        #    GenerateJunctionFill without injecting false routing links on any corridor road.
        if not added:
            drv_pairs = [
                (ln.odr_lane_id, ln.odr_lane_id)
                for ln in (rspec.left_lanes + rspec.right_lanes)
                if ln.odr_type in ODR_CARRIAGEWAY_TYPES
            ]
            if drv_pairs:
                junction_connections[rspec.junction_id].append((rid, rid, "start", drv_pairs))
                added = True
        if added:
            referenced_conn_roads.add(rid)

    # Ensure every assigned junction actually has >=1 connection; demote empty junctions back to -1
    valid_jids = {jid for jid, conns in junction_connections.items() if conns}
    for rspec in roads.values():
        if rspec.junction_id != -1 and rspec.junction_id not in valid_jids:
            rspec.junction_id = -1
        if rspec.pred_element and rspec.pred_element[0] == "junction" and rspec.pred_element[1] not in valid_jids:
            rspec.pred_element = None
        if rspec.succ_element and rspec.succ_element[0] == "junction" and rspec.succ_element[1] not in valid_jids:
            rspec.succ_element = None

    # 7. Clipped SD Fallback for uncovered vehicular roads
    sd_road_xmls: list[str] = []
    sd_junc_xmls: list[str] = []
    sd_stats: dict[str, int] = {
        "sd_total": len(sd_projected),
        "sd_dropped_covered": 0,
        "sd_partial_clipped": 0,
        "sd_kept_full": 0,
        "sd_subways_emitted": 0,
        "sd_roads_merged": 0,
    }

    if include_sd_fallback and sd_projected and hd_driving_polylines:
        hd_grid = _build_hd_segment_grid(hd_driving_polylines, cell_size=25.0)
        kept_subways, sd_stats = _extract_uncovered_sd_subways(sd_projected, nodes_latlon, hd_grid)
        if kept_subways:
            sd_road_xmls, sd_junc_xmls, n_merged = _compile_sd_fallback_fragments(
                kept_subways=kept_subways,
                nodes_latlon=nodes_latlon,
                hd_georef=georef,
                hd_project_fn=proj_enu,
                id_offset_roads=next_road_id + 1000,
                id_offset_junctions=next_junc_id + 1000,
            )
            sd_stats["sd_roads_merged"] = n_merged
        else:
            sd_stats["sd_roads_merged"] = 0

    # 7b. Real 3D Elevation Continuity (Seam-Locked Endpoints + Smooth Cubic <elevationProfile>)
    if has_real_ele and roads:
        # Build union-find over all (rid, "start"|"end") endpoints touching topologically or within 0.60 m XY
        ep_parent: dict[tuple[int, str], tuple[int, str]] = {}

        def _ep_find(k: tuple[int, str]) -> tuple[int, str]:
            while ep_parent[k] != k:
                ep_parent[k] = ep_parent[ep_parent[k]]
                k = ep_parent[k]
            return k

        def _ep_union(a: tuple[int, str], b: tuple[int, str]) -> None:
            ra, rb = _ep_find(a), _ep_find(b)
            if ra != rb:
                ep_parent[rb] = ra

        ep_coords: dict[tuple[int, str], tuple[float, float, float]] = {}
        ep_grid: dict[tuple[int, int], list[tuple[int, str]]] = defaultdict(list)
        for rid, rspec in roads.items():
            if len(rspec.ref_zs) != len(rspec.ref_pts):
                rspec.ref_zs = [0.0] * len(rspec.ref_pts)
            for end_name, pt, zv in (
                ("start", rspec.ref_pts[0], rspec.ref_zs[0]),
                ("end", rspec.ref_pts[-1], rspec.ref_zs[-1]),
            ):
                key = (rid, end_name)
                ep_parent[key] = key
                ep_coords[key] = (pt[0], pt[1], zv)
                gx, gy = int(math.floor(pt[0] / 2.0)), int(math.floor(pt[1] / 2.0))
                ep_grid[(gx, gy)].append(key)

        for k, nbs in end_neighbors.items():
            if k in ep_parent:
                for nb in nbs:
                    if nb in ep_parent:
                        _ep_union(k, nb)

        # Also weld geometrically co-located endpoints (<= 0.60 m XY and <= 1.2 m Z so bridges don't weld to underpasses)
        for key, (x0, y0, z0) in ep_coords.items():
            gx, gy = int(math.floor(x0 / 2.0)), int(math.floor(y0 / 2.0))
            for ix in (gx - 1, gx, gx + 1):
                for iy in (gy - 1, gy, gy + 1):
                    for okey in ep_grid.get((ix, iy), ()):
                        if okey <= key:
                            continue
                        ox, oy, oz = ep_coords[okey]
                        if math.hypot(x0 - ox, y0 - oy) <= 0.60 and abs(z0 - oz) <= 1.2:
                            _ep_union(key, okey)

        clusters: dict[tuple[int, str], list[tuple[int, str]]] = defaultdict(list)
        for key in ep_parent:
            clusters[_ep_find(key)].append(key)

        locked_z: dict[tuple[int, str], float] = {}
        for root_k, members in clusters.items():
            avg_z = sum(ep_coords[m][2] for m in members) / len(members)
            for m in members:
                locked_z[m] = avg_z

        # Coplanar 2D tilted-plane elevation fitting per grade-level junction:
        # Ensures crossing connecting roads inside a sloped intersection (e.g. Mühlendamm /
        # Gertraudenstraße rising 60 cm across 40 m) share the same smooth 2D surface z(x, y)
        # instead of differing by 20-25 cm where they cross, while preserving exact seam-locked
        # Z at every corridor entry/exit endpoint.
        junc_planes: dict[int, tuple[float, float, float, float, float]] = {}  # jid -> (xm, ym, a, b, c)
        junc_roads_map: dict[int, list[int]] = defaultdict(list)
        for rid_j, rs_j in roads.items():
            if rs_j.junction_id != -1 and len(rs_j.ref_pts) >= 2:
                junc_roads_map[rs_j.junction_id].append(rid_j)

        for jid_p, jrids in junc_roads_map.items():
            if len(jrids) < 2:
                continue
            # Collect unique seam-locked corner endpoints (deduped within 0.6 m XY)
            corner_pts: list[tuple[float, float, float]] = []
            for rid_j in jrids:
                rs_j = roads[rid_j]
                for ename, pt_e in (("start", rs_j.ref_pts[0]), ("end", rs_j.ref_pts[-1])):
                    ze = locked_z[(rid_j, ename)]
                    if not any(math.hypot(pt_e[0] - cx, pt_e[1] - cy) < 0.6 for cx, cy, _ in corner_pts):
                        corner_pts.append((pt_e[0], pt_e[1], ze))
            if len(corner_pts) < 3:
                continue
            z_vals_c = [p[2] for p in corner_pts]
            # Skip grade-separated multi-level junctions (overpass / underpass stacks)
            if (max(z_vals_c) - min(z_vals_c)) > 2.5:
                continue
            xm = sum(p[0] for p in corner_pts) / len(corner_pts)
            ym = sum(p[1] for p in corner_pts) / len(corner_pts)
            sxx = sum((p[0] - xm) ** 2 for p in corner_pts)
            syy = sum((p[1] - ym) ** 2 for p in corner_pts)
            sxy = sum((p[0] - xm) * (p[1] - ym) for p in corner_pts)
            sxz = sum((p[0] - xm) * p[2] for p in corner_pts)
            syz = sum((p[1] - ym) * p[2] for p in corner_pts)
            sz_sum = sum(p[2] for p in corner_pts)
            det = sxx * syy - sxy * sxy
            if det > 1.0:
                a_pl = (syy * sxz - sxy * syz) / det
                b_pl = (-sxy * sxz + sxx * syz) / det
                c_pl = sz_sum / len(corner_pts)
                # Guard against degenerate near-collinear steep planes (> 12% slope)
                if math.hypot(a_pl, b_pl) <= 0.12:
                    junc_planes[jid_p] = (xm, ym, a_pl, b_pl, c_pl)

        # Propagate seam corrections & coplanar junction plane smoothly into interior points
        # and fit cubic <elevationProfile>
        for rid, rspec in roads.items():
            pts = rspec.ref_pts
            zs = list(rspec.ref_zs)
            m = len(pts)
            if m < 2:
                rspec.elevation_xml = ['<elevation s="0.000000" a="0.000000" b="0.000000" c="0.000000" d="0.000000" />']
                continue
            cum_s = [0.0]
            for i in range(1, m):
                cum_s.append(cum_s[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
            raw_len = max(cum_s[-1], 1e-4)
            # Rescale cum_s cleanly to match exact rspec.length (after paramPoly3 arc length fitting)
            scale_s = rspec.length / raw_len
            s_vals = [sv * scale_s for sv in cum_s]
            s_vals[-1] = rspec.length

            if rspec.junction_id in junc_planes:
                xm, ym, a_pl, b_pl, c_pl = junc_planes[rspec.junction_id]
                # Evaluate the 2D junction plane at the road's lateral carriageway centroid
                # (t_mid = 0.5 * (t_left - t_right)) so wide multi-lane connecting roads
                # (e.g. 3 lanes = 10.5 m wide) don't carry their outer-edge t=0 elevation
                # horizontally across a sloped intersection, while res0/res1 keep endpoints
                # 100% locked to seam-averaged locked_z.
                ml_c = sum(0.5 * (ln.width_start + ln.width_end) for ln in rspec.left_lanes if ln.odr_type != "sidewalk")
                mr_c = sum(0.5 * (ln.width_start + ln.width_end) for ln in rspec.right_lanes if ln.odr_type != "sidewalk")
                t_mid_c = 0.5 * (ml_c - mr_c)

                def _eval_junc_plane(px_i: float, py_i: float, tx_i: float, ty_i: float) -> float:
                    # Left normal is (-ty, tx)
                    cx_i = px_i - t_mid_c * ty_i
                    cy_i = py_i + t_mid_c * tx_i
                    return a_pl * (cx_i - xm) + b_pl * (cy_i - ym) + c_pl

                def _seg_u(p_a: tuple[float, float], p_b: tuple[float, float]) -> tuple[float, float]:
                    dx_s, dy_s = p_b[0] - p_a[0], p_b[1] - p_a[1]
                    l_s = math.hypot(dx_s, dy_s)
                    return (dx_s / l_s, dy_s / l_s) if l_s > 1e-6 else (1.0, 0.0)

                u_st = _seg_u(pts[0], pts[1])
                u_en = _seg_u(pts[-2], pts[-1])
                z_p0 = _eval_junc_plane(pts[0][0], pts[0][1], u_st[0], u_st[1])
                z_p1 = _eval_junc_plane(pts[-1][0], pts[-1][1], u_en[0], u_en[1])
                res0 = locked_z[(rid, "start")] - z_p0
                res1 = locked_z[(rid, "end")] - z_p1
                # Subdivide long segments to <= 3 m so curved turns follow the 2D tilted plane accurately
                dense_s: list[float] = []
                dense_z: list[float] = []
                for i in range(m - 1):
                    seg_len = max(s_vals[i + 1] - s_vals[i], 1e-4)
                    n_sub = max(1, int(math.ceil(seg_len / 3.0)))
                    ux_i, uy_i = _seg_u(pts[i], pts[i + 1])
                    for k_sub in range(n_sub):
                        fr = k_sub / n_sub
                        px = pts[i][0] + fr * (pts[i + 1][0] - pts[i][0])
                        py = pts[i][1] + fr * (pts[i + 1][1] - pts[i][1])
                        sv = s_vals[i] + fr * seg_len
                        t_r = sv / max(rspec.length, 1e-4)
                        zv = _eval_junc_plane(px, py, ux_i, uy_i) + (1.0 - t_r) * res0 + t_r * res1
                        dense_s.append(sv)
                        dense_z.append(zv)
                dense_s.append(rspec.length)
                dense_z.append(locked_z[(rid, "end")])
                dense_z[0] = locked_z[(rid, "start")]
                # Update ref_zs at original vertices to match
                for i in range(m):
                    ux_i, uy_i = _seg_u(pts[i], pts[i + 1]) if i < m - 1 else u_en
                    t_r = s_vals[i] / max(rspec.length, 1e-4)
                    zs[i] = _eval_junc_plane(pts[i][0], pts[i][1], ux_i, uy_i) + (1.0 - t_r) * res0 + t_r * res1
                zs[0] = locked_z[(rid, "start")]
                zs[-1] = locked_z[(rid, "end")]
                rspec.ref_zs = zs
                rspec.elevation_xml = fit_elevation_profile_xml(dense_s, dense_z, rspec.length, tol_z=0.015)
            else:
                dz0 = locked_z[(rid, "start")] - zs[0]
                dz1 = locked_z[(rid, "end")] - zs[-1]
                for i in range(m):
                    t = s_vals[i] / max(rspec.length, 1e-4)
                    zs[i] += (1.0 - t) * dz0 + t * dz1
                zs[0] = locked_z[(rid, "start")]
                zs[-1] = locked_z[(rid, "end")]
                rspec.ref_zs = zs
                rspec.elevation_xml = fit_elevation_profile_xml(s_vals, zs, rspec.length, tol_z=0.02)

        # Also drape SD fallback roads onto the continuous 3D ground elevation model
        if sd_road_xmls:
            try:
                elev_model_sd = ElevationModel.from_osm(
                    osm_xml_or_path,
                    project_xy_fn=proj_enu,
                    z_ref_override=z_ref,
                )
                if elev_model_sd.has_elevation:
                    sd_road_xmls = [
                        _inject_elevation_into_sd_road_xml(rx, elev_model_sd) for rx in sd_road_xmls
                    ]
            except Exception:
                pass

    # 8. Serialize unified OpenDRIVE 1.4 XML
    xml_parts: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<OpenDRIVE>",
        '    <header revMajor="1" revMinor="4" name="here_hdlm" version="1.0" vendor="carla_hdlm">',
        f"        <geoReference><![CDATA[{georef}]]></geoReference>",
    ]
    if has_real_ele:
        xml_parts.append(
            f'        <userData><carlaElevationDatum zRef="{z_ref:.6f}" /></userData>'
        )
    xml_parts.append("    </header>")

    for rid in sorted(roads.keys()):
        rspec = roads[rid]
        xml_parts.append(
            f'    <road name="{xml_escape(rspec.name)}" length="{rspec.length:.6f}" '
            f'id="{rspec.road_id}" junction="{rspec.junction_id}" rule="RHT">'
        )
        if rspec.pred_element or rspec.succ_element:
            xml_parts.append("        <link>")
            if rspec.pred_element:
                et, eid, cp = rspec.pred_element
                cp_attr = f' contactPoint="{cp}"' if cp else ""
                xml_parts.append(f'            <predecessor elementType="{et}" elementId="{eid}"{cp_attr} />')
            if rspec.succ_element:
                et, eid, cp = rspec.succ_element
                cp_attr = f' contactPoint="{cp}"' if cp else ""
                xml_parts.append(f'            <successor elementType="{et}" elementId="{eid}"{cp_attr} />')
            xml_parts.append("        </link>")

        if rspec.maxspeed_kph is not None:
            xml_parts.append(
                f'        <type s="0.0" type="town"><speed max="{rspec.maxspeed_kph:.0f}" unit="km/h" /></type>'
            )

        xml_parts.append("        <planView>")
        xml_parts.extend(rspec.planview_xml)
        xml_parts.append("        </planView>")
        if rspec.elevation_xml:
            xml_parts.append("        <elevationProfile>")
            for eline in rspec.elevation_xml:
                xml_parts.append(f"            {eline}")
            xml_parts.append("        </elevationProfile>")
        else:
            xml_parts.append('        <elevationProfile><elevation s="0" a="0" b="0" c="0" d="0" /></elevationProfile>')
        xml_parts.append("        <lanes>")

        # Collect laneSection split points for any lanes carrying smooth cubic S-curve tapers.
        # Subdivide tapered intervals into ~2.5 m sub-sections because LibCarla's MeshFactory
        # optimizes straight <line/> geometries by placing vertices only at <laneSection> bounds.
        is_junc_road = rspec.junction_id != -1
        all_base_lanes = rspec.left_lanes + rspec.right_lanes
        raw_splits: list[float] = [0.0, rspec.length]
        for ln in all_base_lanes:
            if ln.taper_start_len > 0.5 and ln.taper_start_len < rspec.length - 0.5:
                n_sub = max(2, int(round(ln.taper_start_len / 2.5)))
                for k in range(1, n_sub + 1):
                    raw_splits.append(ln.taper_start_len * (k / n_sub))
            if ln.taper_end_len > 0.5 and (rspec.length - ln.taper_end_len) > 0.5:
                s_base = rspec.length - ln.taper_end_len
                n_sub = max(2, int(round(ln.taper_end_len / 2.5)))
                for k in range(0, n_sub):
                    raw_splits.append(s_base + ln.taper_end_len * (k / n_sub))
        raw_splits.sort()
        sec_bounds: list[float] = [0.0]
        for sp in raw_splits[1:]:
            if sp - sec_bounds[-1] >= 0.5 and (rspec.length - sp) >= 0.5:
                sec_bounds.append(sp)
        sec_bounds.append(rspec.length)
        n_secs = len(sec_bounds) - 1

        # Build unified lane descriptors: (lid, ltype, w0, w1, mk, col, spd, taper_start_len, taper_end_len, mark_segs)
        # Always preserve genuine HERE-observed markings (`marking:source` in ("here", "partial")).
        # When `synthesize_unmarked_dividers` is True (default), unmarked lane-to-lane dividers on
        # corridors and all unmarked lane boundaries inside intersections receive white dashed
        # (`broken`) dividers while corridor curb edges stay clean unless HERE explicitly marked them.
        # When False, only HERE-observed markings are emitted (`marking:source == "none"` stays "none").
        def _resolve_lane_marking(
            raw_mk: str,
            raw_col: str,
            raw_src: str,
            raw_segs: list[tuple[float, float, str, str]],
            is_interior_or_junc_divider: bool,
        ) -> tuple[str, str, list[tuple[float, float, str, str]]]:
            if raw_src == "partial" and raw_segs:
                if synthesize_unmarked_dividers and is_interior_or_junc_divider:
                    filled = [
                        (a, b, "broken" if m == "none" else m, "white" if m == "none" else c)
                        for a, b, m, c in raw_segs
                    ]
                    return ("none", raw_col, filled)
                return ("none", raw_col, raw_segs)
            if raw_src == "here":
                return (raw_mk, raw_col, [])
            if synthesize_unmarked_dividers and is_interior_or_junc_divider:
                return ("broken", "white", [])
            if not is_junc_road and raw_src == "assumed" and synthesize_unmarked_dividers:
                return (raw_mk, raw_col, [])
            return ("none", "white", [])

        # Classify junction turning angle (|delta heading|):
        #   > 130 deg: U-turn loop (keep clean — never synthesize dividers)
        #   25..130 deg: left/right turning connecting road (synthesize single
        #     inner `center` lid=0 dashed turning guide, i.e. Abbiege-Leitlinie)
        is_uturn_junc = False
        is_turn_junc = False
        if is_junc_road and len(rspec.ref_pts) >= 2:
            p0, p1 = rspec.ref_pts[0], rspec.ref_pts[1]
            pe0, pe1 = rspec.ref_pts[-2], rspec.ref_pts[-1]
            h0 = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            h1 = math.atan2(pe1[1] - pe0[1], pe1[0] - pe0[0])
            dh = abs(math.degrees((h1 - h0 + math.pi) % (2.0 * math.pi) - math.pi))
            if dh > 130.0:
                is_uturn_junc = True
            elif dh > 25.0:
                is_turn_junc = True

        _ACTIVE_DIVIDER_TYPES = ("driving", "restricted", "biking")
        left_xml_lanes: list[tuple[int, str, float, float, str, str, float | None, float, float, list[tuple[float, float, str, str]]]] = []
        n_left_hd = len(rspec.left_lanes)
        for idx_l, ln in enumerate(rspec.left_lanes):
            # Synthesize unmarked lane-to-lane dividers between active drivable/biking
            # lanes (both corridors and non-U-turn junctions) plus inner/outer borders of
            # bike crossings inside junctions; leave `type="none"` spacers and outer edges
            # of 1-lane turning/U-turn trajectories clean unless HERE explicitly marked them.
            nxt_l = rspec.left_lanes[idx_l + 1] if (idx_l + 1 < n_left_hd) else None
            is_divider = (not is_uturn_junc) and (
                (
                    nxt_l is not None
                    and ln.odr_type in _ACTIVE_DIVIDER_TYPES
                    and nxt_l.odr_type in _ACTIVE_DIVIDER_TYPES
                )
                or (is_junc_road and ln.odr_type == "biking")
                or (is_junc_road and nxt_l is not None and nxt_l.odr_type == "biking")
            )
            eff_mk, eff_col, eff_segs = _resolve_lane_marking(
                ln.outer_marking,
                ln.outer_color,
                ln.outer_marking_source,
                ln.outer_mark_segments,
                is_divider,
            )
            left_xml_lanes.append((
                ln.odr_lane_id,
                ln.odr_type,
                ln.width_start,
                ln.width_end,
                eff_mk,
                eff_col,
                ln.maxspeed_kph,
                ln.taper_start_len,
                ln.taper_end_len,
                eff_segs,
            ))
        if rspec.add_left_sidewalk:
            next_l_id = len(rspec.left_lanes) + 1
            has_untapered_shoulder = bool(
                rspec.left_lanes
                and rspec.left_lanes[-1].odr_type == "shoulder"
                and rspec.left_lanes[-1].taper_start_len <= 0.0
                and rspec.left_lanes[-1].taper_end_len <= 0.0
            )
            if curb_gutter_buffer_width > 0.01 and not has_untapered_shoulder:
                lg0 = rspec.left_gutter_start if rspec.left_gutter_start is not None else curb_gutter_buffer_width
                lg1 = rspec.left_gutter_end if rspec.left_gutter_end is not None else curb_gutter_buffer_width
                left_xml_lanes.append((
                    next_l_id,
                    "shoulder",
                    lg0,
                    lg1,
                    "none",
                    "white",
                    None,
                    0.0,
                    0.0,
                    [],
                ))
                next_l_id += 1
            left_xml_lanes.append((next_l_id, "sidewalk", default_sidewalk_width, default_sidewalk_width, "none", "white", None, 0.0, 0.0, []))

        right_xml_lanes: list[tuple[int, str, float, float, str, str, float | None, float, float, list[tuple[float, float, str, str]]]] = []
        n_right_hd = len(rspec.right_lanes)
        for idx_r, ln in enumerate(rspec.right_lanes):
            nxt_r = rspec.right_lanes[idx_r + 1] if (idx_r + 1 < n_right_hd) else None
            is_divider = (not is_uturn_junc) and (
                (
                    nxt_r is not None
                    and ln.odr_type in _ACTIVE_DIVIDER_TYPES
                    and nxt_r.odr_type in _ACTIVE_DIVIDER_TYPES
                )
                or (is_junc_road and ln.odr_type == "biking")
                or (is_junc_road and nxt_r is not None and nxt_r.odr_type == "biking")
            )
            eff_mk, eff_col, eff_segs = _resolve_lane_marking(
                ln.outer_marking,
                ln.outer_color,
                ln.outer_marking_source,
                ln.outer_mark_segments,
                is_divider,
            )
            right_xml_lanes.append((
                ln.odr_lane_id,
                ln.odr_type,
                ln.width_start,
                ln.width_end,
                eff_mk,
                eff_col,
                ln.maxspeed_kph,
                ln.taper_start_len,
                ln.taper_end_len,
                eff_segs,
            ))
        if rspec.add_right_sidewalk:
            next_r_id = -(len(rspec.right_lanes) + 1)
            has_untapered_shoulder = bool(
                rspec.right_lanes
                and rspec.right_lanes[-1].odr_type == "shoulder"
                and rspec.right_lanes[-1].taper_start_len <= 0.0
                and rspec.right_lanes[-1].taper_end_len <= 0.0
            )
            if curb_gutter_buffer_width > 0.01 and not has_untapered_shoulder:
                rg0 = rspec.right_gutter_start if rspec.right_gutter_start is not None else curb_gutter_buffer_width
                rg1 = rspec.right_gutter_end if rspec.right_gutter_end is not None else curb_gutter_buffer_width
                right_xml_lanes.append((
                    next_r_id,
                    "shoulder",
                    rg0,
                    rg1,
                    "none",
                    "white",
                    None,
                    0.0,
                    0.0,
                    [],
                ))
                next_r_id -= 1
            right_xml_lanes.append((next_r_id, "sidewalk", default_sidewalk_width, default_sidewalk_width, "none", "white", None, 0.0, 0.0, []))

        def _emit_roadmarks_for_section(
            mk: str,
            col: str,
            mark_segs: Sequence[tuple[float, float, str, str]],
            s0: float,
            s1: float,
            always_emit: bool = False,
        ) -> None:
            if mark_segs:
                emitted_any = False
                for seg_a, seg_b, seg_mk, seg_col in mark_segs:
                    if seg_b <= s0 + 0.02 or seg_a >= s1 - 0.02:
                        continue
                    s_off = max(0.0, seg_a - s0)
                    xml_parts.append(
                        f'                        <roadMark sOffset="{s_off:.4f}" type="{seg_mk}" color="{seg_col}" width="0.12" />'
                    )
                    emitted_any = True
                if not emitted_any and always_emit:
                    xml_parts.append(
                        f'                        <roadMark sOffset="0" type="none" color="{col}" width="0.12" />'
                    )
                return
            if always_emit or mk != "none":
                xml_parts.append(
                    f'                        <roadMark sOffset="0" type="{mk}" color="{col}" width="0.12" />'
                )

        def _eval_taper_width(
            w0: float, w1: float, road_L: float, t_st: float, t_en: float, s_pos: float
        ) -> float:
            w_lin = w0 + (w1 - w0) * (s_pos / road_L)
            if t_st > 0.5 and s_pos < t_st:
                u = max(0.0, min(1.0, s_pos / t_st))
                w_target = w0 + (w1 - w0) * (t_st / road_L)
                return 0.02 + (w_target - 0.02) * (3.0 * u * u - 2.0 * u * u * u)
            if t_en > 0.5 and s_pos > (road_L - t_en):
                u = max(0.0, min(1.0, (s_pos - (road_L - t_en)) / t_en))
                w_base = w0 + (w1 - w0) * ((road_L - t_en) / road_L)
                return w_base + (0.02 - w_base) * (3.0 * u * u - 2.0 * u * u * u)
            return w_lin

        lane_osm_way_by_id: dict[int, str] = {
            ln.odr_lane_id: ln.osm_way_id
            for ln in (rspec.left_lanes + rspec.right_lanes)
            if ln.osm_way_id
        }

        def _emit_lane_xml(
            lane_desc: tuple[int, str, float, float, str, str, float | None, float, float, list[tuple[float, float, str, str]]],
            sec_idx: int,
            s0: float,
            s1: float,
        ) -> None:
            lid, ltype, w0, w1, mk, col, spd, t_st, t_en, mark_segs = lane_desc
            sec_len = max(s1 - s0, 0.05)
            road_L = max(rspec.length, 0.1)
            w_s0 = _eval_taper_width(w0, w1, road_L, t_st, t_en, s0)
            w_s1 = _eval_taper_width(w0, w1, road_L, t_st, t_en, s1)
            a_c = w_s0
            b_c = (w_s1 - w_s0) / sec_len
            c_c = 0.0
            d_c = 0.0

            xml_parts.append(f'                    <lane id="{lid}" type="{ltype}" level="false">')
            pred_l = rspec.lane_pred_links.get(lid) if sec_idx == 0 else lid
            succ_l = rspec.lane_succ_links.get(lid) if sec_idx == n_secs - 1 else lid
            if pred_l is not None or succ_l is not None:
                xml_parts.append("                        <link>")
                if pred_l is not None:
                    xml_parts.append(f'                            <predecessor id="{pred_l}" />')
                if succ_l is not None:
                    xml_parts.append(f'                            <successor id="{succ_l}" />')
                xml_parts.append("                        </link>")
            xml_parts.append(
                f'                        <width sOffset="0" a="{a_c:.4f}" b="{b_c:.6f}" c="{c_c:.8f}" d="{d_c:.10f}" />'
            )
            if ltype != "sidewalk":
                _emit_roadmarks_for_section(mk, col, mark_segs, s0, s1, always_emit=False)
            if spd is not None and ltype in ODR_CARRIAGEWAY_TYPES:
                xml_parts.append(f'                        <speed sOffset="0" max="{spd:.0f}" unit="km/h" />')
            if sec_idx == 0 and lid in lane_osm_way_by_id:
                ow_esc = xml_escape(lane_osm_way_by_id[lid])
                xml_parts.append(
                    f'                        <userData><carlaLaneSource osmWayId="{ow_esc}" /></userData>'
                )
            xml_parts.append("                    </lane>")

        has_active_inner_lane = any(
            ln.odr_type in _ACTIVE_DIVIDER_TYPES
            for ln in (rspec.right_lanes[:1] + rspec.left_lanes[:1])
        )
        center_is_divider = (not is_uturn_junc) and (
            bool(rspec.left_lanes and rspec.right_lanes)
            or (is_turn_junc and has_active_inner_lane)
        )
        center_mk, center_col, center_segs = _resolve_lane_marking(
            rspec.center_marking,
            rspec.center_color,
            rspec.center_marking_source,
            rspec.center_mark_segments,
            center_is_divider,
        )
        for sec_idx in range(n_secs):
            s0 = sec_bounds[sec_idx]
            s1 = sec_bounds[sec_idx + 1]
            xml_parts.append(f'            <laneSection s="{s0:.6f}">')
            if left_xml_lanes:
                xml_parts.append("                <left>")
                for ldesc in reversed(left_xml_lanes):
                    _emit_lane_xml(ldesc, sec_idx, s0, s1)
                xml_parts.append("                </left>")
            xml_parts.append("                <center>")
            xml_parts.append('                    <lane id="0" type="none" level="false">')
            _emit_roadmarks_for_section(center_mk, center_col, center_segs, s0, s1, always_emit=True)
            xml_parts.append("                    </lane>")
            xml_parts.append("                </center>")
            if right_xml_lanes:
                xml_parts.append("                <right>")
                for ldesc in right_xml_lanes:
                    _emit_lane_xml(ldesc, sec_idx, s0, s1)
                xml_parts.append("                </right>")
            xml_parts.append("            </laneSection>")
        xml_parts.append("        </lanes>")
        lg_esc = xml_escape(rspec.lane_group_id)
        xml_parts.append(
            f'        <userData><carlaSource source="hdlm" hereLaneGroup="{lg_esc}" /></userData>'
        )
        xml_parts.append("    </road>")

    # Append clipped SD fallback roads
    xml_parts.extend(sd_road_xmls)

    # Emit HD <junction> blocks
    for jid in sorted(valid_jids):
        xml_parts.append(f'    <junction id="{jid}" name="HD_Junction_{jid}">')
        for c_idx, (in_rid, conn_rid, cp, l_pairs) in enumerate(junction_connections[jid]):
            xml_parts.append(
                f'        <connection id="{c_idx}" incomingRoad="{in_rid}" '
                f'connectingRoad="{conn_rid}" contactPoint="{cp}">'
            )
            for from_l, to_l in l_pairs:
                xml_parts.append(f'            <laneLink from="{from_l}" to="{to_l}" />')
            xml_parts.append("        </connection>")
        xml_parts.append("    </junction>")

    # Append clipped SD fallback junctions
    xml_parts.extend(sd_junc_xmls)
    xml_parts.append("</OpenDRIVE>")

    stats = {
        "hd_roads": len(roads),
        "hd_corridor_roads": sum(1 for r in roads.values() if r.junction_id == -1),
        "hd_connecting_roads": sum(1 for r in roads.values() if r.junction_id != -1),
        "hd_junctions": len(valid_jids),
        "hd_lanes_mapped": len(lane_way_to_odr),
        "has_real_elevation": has_real_ele,
        "elevation_z_ref": z_ref,
        "skipped_nondriving_groups": skipped_nondriving,
        "skipped_degenerate_groups": skipped_degenerate,
        "skipped_restricted_stubs": skipped_restricted_stubs,
        "skipped_orphan_stub_connectors": skipped_orphan_stub_connectors,
        "restricted_lanes": restricted_lanes_count,
        "partial_boundaries_compiled": partial_boundaries_compiled,
        "junc_pinched_decomposed": junc_pinched_decomposed,
        "corridor_pinched_links_pruned": corridor_pinched_links_pruned,
        "synthesized_bare_connectors": synthesized_bare_connectors,
        **sd_stats,
    }
    return "\n".join(xml_parts) + "\n", stats


# =============================================================================
# HD Stop-Line Geometry Extraction (road_marking=stop_line)
# =============================================================================

def generate_hdlm_stop_line_meshes(
    osm_xml_or_path: str | Path,
    project_coord_fn: Callable[[float, float], tuple[float, float, float]],
    default_width_m: float = 0.42,
    z_offset: float = 0.025,
    carla_map: Any = None,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    list[tuple[float, float, float]],
    list[tuple[float, float]],
    int,
]:
    """
    Extracts authentic HERE HDLM `road_marking=stop_line` ways (excluding virtual
    `here:stopping_location=crosswalk` markers handled by `osm_crosswalks.py`) and builds
    crisp, 3D-draped white stop-line strips in CARLA coordinates.

    Improvements over naive 2-point emission:
      - Supports multi-lane boulevard stop bars up to 26 m wide (previously capped at 8 m).
      - Preserves stop bars sitting right on junction entrances (previously dropped whenever
        midpoint snapped across the junction boundary), while clipping endpoints strictly
        inside drivable/bike road asphalt so bars never protrude onto sidewalks or off-road.
      - Drapes every vertex along the bar to exact local 3D OpenDRIVE surface height + z_offset.
      - Deduplicates overlapping collinear per-lane and full-carriageway stop bars cleanly.

    Returns (vertices, triangles, normals, uvs, count).
    """
    if isinstance(osm_xml_or_path, Path) or (
        isinstance(osm_xml_or_path, str) and not osm_xml_or_path.strip().startswith("<")
    ):
        root = ET.parse(str(osm_xml_or_path)).getroot()
    else:
        root = ET.fromstring(osm_xml_or_path)

    nodes: dict[str, tuple[float, float]] = {}
    for n in root.findall("node"):
        nid = n.get("id")
        lat = n.get("lat")
        lon = n.get("lon")
        if nid and lat and lon:
            nodes[nid] = (float(lat), float(lon))

    # 1. Collect candidate stop-line segments.
    #    Prioritize authentic HERE HDLM (`here:source=hdlm` / `here:stopping_location=stop_line`)
    #    bars ahead of synthetic full-carriageway exporter bars (`width=0.40`, no `here:source`),
    #    so synthetic bars never duplicate authentic HDLM stop lines on the same approach.
    # Tuple: (is_hdlm, seg_len, p0, p1, w_m)
    raw_bars: list[tuple[bool, float, tuple[float, float, float], tuple[float, float, float], float]] = []
    for w in root.findall("way"):
        tags = {t.get("k", ""): t.get("v", "") for t in w.findall("tag")}
        if tags.get("road_marking") != "stop_line":
            continue
        stop_loc = tags.get("here:stopping_location", "").strip().lower()
        if stop_loc and stop_loc != "stop_line":
            continue
        nds = [nd.get("ref", "") for nd in w.findall("nd") if nd.get("ref", "") in nodes]
        if len(nds) < 2:
            continue

        pts = [project_coord_fn(*nodes[r]) for r in nds]
        p0, p1 = pts[0], pts[-1]
        seg_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if seg_len < 1.0 or seg_len > 26.0:
            continue

        try:
            w_m = float(tags.get("width", str(default_width_m)))
            w_m = max(0.28, min(0.65, w_m))
        except ValueError:
            w_m = default_width_m
        is_hdlm = (tags.get("here:source", "").strip().lower() == "hdlm") or (stop_loc == "stop_line")
        raw_bars.append((is_hdlm, seg_len, p0, p1, w_m))

    # Process authentic HDLM stop bars FIRST (longest first), then synthetic bars (longest first).
    raw_bars.sort(key=lambda item: (0 if item[0] else 1, -item[1]))

    road_asphalt_mask = (
        (
            carla.LaneType.Driving
            | carla.LaneType.Biking
            | carla.LaneType.Shoulder
            | carla.LaneType.Parking
            | carla.LaneType.Bidirectional
            | carla.LaneType.Restricted
            | carla.LaneType.Stop
        )
        if carla is not None
        else None
    )

    def _sample_asphalt_z(
        px: float,
        py: float,
        fallback_z: float,
        approaching_driving_only: bool = False,
        driving_only: bool = False,
    ) -> float | None:
        """Returns road surface Z if (px, py) lies on valid road asphalt (not sidewalk/off-road)."""
        if carla_map is None or carla is None:
            return fallback_z
        loc = carla.Location(x=px, y=py, z=0.0)
        wp_sw = carla_map.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Sidewalk)
        if wp_sw is not None:
            return None
        if approaching_driving_only or driving_only:
            wp_drv = carla_map.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Driving)
            if wp_drv is None:
                return None
            if approaching_driving_only:
                if wp_drv.is_junction:
                    return float(wp_drv.transform.location.z)
                try:
                    if not any(nw.is_junction for nw in wp_drv.next(14.0)):
                        return None
                except Exception:
                    return None
            return float(wp_drv.transform.location.z)
        wp_exact = carla_map.get_waypoint(loc, project_to_road=False, lane_type=road_asphalt_mask)
        if wp_exact is not None:
            return float(wp_exact.transform.location.z)
        # Allow tiny <=0.65m bridge across OpenDRIVE road-to-junction seams when clearly between lanes
        wp_near = carla_map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp_near is not None:
            d = math.hypot(px - wp_near.transform.location.x, py - wp_near.transform.location.y)
            if d <= 0.5 * float(wp_near.lane_width) + 0.35:
                return float(wp_near.transform.location.z)
        return None

    # Deduplicate overlapping collinear stop bars: list of (p0_xy, p1_xy, dir_xy, len, is_hdlm)
    placed_bars: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float], float, bool]] = []

    def _overlaps_existing_bar(a: tuple[float, float], b: tuple[float, float], is_hdlm_cand: bool) -> bool:
        abx, aby = b[0] - a[0], b[1] - a[1]
        L_ab = math.hypot(abx, aby)
        if L_ab < 0.2:
            return True
        ux, uy = abx / L_ab, aby / L_ab
        for pa, pb, (vx, vy), L_v, bar_is_hdlm in placed_bars:
            # Must be nearly parallel (|dot| >= 0.85 -> <= ~32 deg)
            if abs(ux * vx + uy * vy) < 0.85:
                continue
            mx = 0.5 * (a[0] + b[0]) - pa[0]
            my = 0.5 * (a[1] + b[1]) - pa[1]
            perp = abs(mx * (-vy) + my * vx)
            # Suppress synthetic bars when an authentic HDLM bar already sits within 10 m on the same approach;
            # otherwise deduplicate collinear bars within 0.90 m.
            max_perp = 10.0 if (not is_hdlm_cand and bar_is_hdlm) else 0.90
            if perp > max_perp:
                continue
            # Lateral interval overlap along existing bar axis
            t0 = (a[0] - pa[0]) * vx + (a[1] - pa[1]) * vy
            t1 = (b[0] - pa[0]) * vx + (b[1] - pa[1]) * vy
            lo, hi = min(t0, t1), max(t0, t1)
            ov = min(hi, L_v) - max(lo, 0.0)
            min_ov_frac = 0.25 if (not is_hdlm_cand and bar_is_hdlm) else 0.45
            if ov > min_ov_frac * min(L_ab, L_v):
                return True
        return False

    vertices: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    count = 0

    for is_hdlm, seg_len, p0, p1, w_m in raw_bars:
        # Early approach-level suppression for synthetic bars shadowed by an authentic HDLM bar
        if not is_hdlm and _overlaps_existing_bar((p0[0], p0[1]), (p1[0], p1[1]), is_hdlm_cand=False):
            continue

        # Sample along the stop bar every ~0.45m, keeping only contiguous runs on valid asphalt.
        # Synthetic full-carriageway bars are clipped to approaching driving lanes so they never
        # paint across oncoming lanes, bike lanes, or parking strips.
        n_sub = max(2, int(math.ceil(seg_len / 0.45)))
        sampled: list[tuple[float, float, float | None]] = []
        if not is_hdlm and carla_map is not None:
            for k in range(n_sub + 1):
                t = k / n_sub
                sx = p0[0] + t * (p1[0] - p0[0])
                sy = p0[1] + t * (p1[1] - p0[1])
                sz_fb = p0[2] + t * (p1[2] - p0[2])
                sampled.append((sx, sy, _sample_asphalt_z(sx, sy, sz_fb, approaching_driving_only=True)))
            if not any(sz is not None for _, _, sz in sampled):
                # Mid-block pedestrian crossing stop bar (no junction within 14m): fall back to Driving lanes only
                sampled = [
                    (
                        p0[0] + (k / n_sub) * (p1[0] - p0[0]),
                        p0[1] + (k / n_sub) * (p1[1] - p0[1]),
                        _sample_asphalt_z(
                            p0[0] + (k / n_sub) * (p1[0] - p0[0]),
                            p0[1] + (k / n_sub) * (p1[1] - p0[1]),
                            p0[2] + (k / n_sub) * (p1[2] - p0[2]),
                            driving_only=True,
                        ),
                    )
                    for k in range(n_sub + 1)
                ]
        else:
            for k in range(n_sub + 1):
                t = k / n_sub
                sx = p0[0] + t * (p1[0] - p0[0])
                sy = p0[1] + t * (p1[1] - p0[1])
                sz_fb = p0[2] + t * (p1[2] - p0[2])
                sampled.append((sx, sy, _sample_asphalt_z(sx, sy, sz_fb)))

        # Extract contiguous on-asphalt runs >= 1.1m
        runs: list[list[tuple[float, float, float]]] = []
        cur: list[tuple[float, float, float]] = []
        for sx, sy, sz in sampled:
            if sz is not None:
                cur.append((sx, sy, sz))
            else:
                if len(cur) >= 2:
                    runs.append(cur)
                cur = []
        if len(cur) >= 2:
            runs.append(cur)

        hw = 0.5 * w_m
        for run in runs:
            r_start, r_end = run[0], run[-1]
            r_dx = r_end[0] - r_start[0]
            r_dy = r_end[1] - r_start[1]
            r_len = math.hypot(r_dx, r_dy)
            if r_len < 1.1:
                continue
            if _overlaps_existing_bar((r_start[0], r_start[1]), (r_end[0], r_end[1]), is_hdlm_cand=is_hdlm):
                continue

            ux, uy = r_dx / r_len, r_dy / r_len
            placed_bars.append(((r_start[0], r_start[1]), (r_end[0], r_end[1]), (ux, uy), r_len, is_hdlm))
            nx, ny = -uy, ux

            # Emit 3D-draped multi-segment quad strip following road crown/slope smoothly
            u_cum = 0.0
            for k in range(len(run) - 1):
                a = run[k]
                b = run[k + 1]
                d_k = math.hypot(b[0] - a[0], b[1] - a[1])
                if d_k < 1e-4:
                    continue
                za = a[2] + z_offset
                zb = b[2] + z_offset
                v0 = (a[0] + nx * hw, a[1] + ny * hw, za)
                v1 = (a[0] - nx * hw, a[1] - ny * hw, za)
                v2 = (b[0] - nx * hw, b[1] - ny * hw, zb)
                v3 = (b[0] + nx * hw, b[1] + ny * hw, zb)

                vb = len(vertices)
                vertices.extend([v0, v1, v2, v3])
                normals.extend([(0.0, 0.0, 1.0)] * 4)
                u0 = u_cum / max(r_len, 1e-4)
                u1 = (u_cum + d_k) / max(r_len, 1e-4)
                u_cum += d_k
                uvs.extend([(u0, 0.0), (u0, 1.0), (u1, 1.0), (u1, 0.0)])

                cross = (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0])
                if cross > 0:
                    triangles.append((vb, vb + 2, vb + 1))
                    triangles.append((vb, vb + 3, vb + 2))
                else:
                    triangles.append((vb, vb + 1, vb + 2))
                    triangles.append((vb, vb + 2, vb + 3))
            count += 1

    return vertices, triangles, normals, uvs, count


# =============================================================================
# Offline OpenDRIVE Drivability, Offset-Fold & Seam Continuity Validator
# =============================================================================

def validate_xodr_drivability(
    xodr_xml: str,
    carla_map: Any = None,
    min_turn_radius: float = 4.1,
    max_seam_gap: float = 0.05,
    max_seam_heading_deg: float = 2.0,
) -> dict[str, Any]:
    """
    Validates an OpenDRIVE XML string (using native `carla.Map` waypoints when supplied)
    for physical vehicle drivability and seam continuity across both HDLM and SD roads:
      1. Minimum driving-lane-centre turning radius (`R_lc < min_turn_radius`).
      2. Offset-curve fold checks (`1 - t_edge * kappa <= 0`) on active non-sidewalk lanes.
      3. Degenerate sharp micro-arcs (`length < 0.25 m` and `|curvature| > 0.5 /m`).
      4. Driving-lane endpoint position gaps (`> max_seam_gap`) and heading jumps
         (`> max_seam_heading_deg`) across corridor and junction seams.

    Returns a structured report dict with counts and per-defect diagnostics naming
    OpenDRIVE road/lane IDs, HERE lane group IDs, OSM way IDs, and HD/SD source tags.
    """
    root = ET.fromstring(xodr_xml)

    # Identify HD junctions as a fallback classifier for older bundles lacking <userData>
    hd_junc_ids: set[str] = set()
    for j_el in root.findall("junction"):
        jname = j_el.get("name", "")
        if jname.startswith("HD_Junction_"):
            hd_junc_ids.add(j_el.get("id", ""))

    roads_by_id: dict[int, ET.Element] = {}
    road_meta: dict[int, dict[str, Any]] = {}
    lane_osm_ids: dict[tuple[int, int], str] = {}

    tight_lanes: list[dict[str, Any]] = []
    folded_roads: list[dict[str, Any]] = []
    micro_arcs: list[dict[str, Any]] = []
    seam_defects: list[dict[str, Any]] = []

    hd_driving_lanes = 0
    sd_driving_lanes = 0

    for r in root.findall("road"):
        rid = int(r.get("id", "0"))
        rname = r.get("name", "")
        rlen = float(r.get("length", "0.0"))
        junc_str = r.get("junction", "-1")
        is_junc = junc_str != "-1"

        src_el = r.find("userData/carlaSource")
        if src_el is not None:
            source = "HD" if src_el.get("source", "").lower() == "hdlm" else "SD"
            here_lg = src_el.get("hereLaneGroup", "")
        else:
            is_hd_guess = rname.startswith("HD_") or (junc_str in hd_junc_ids)
            source = "HD" if is_hd_guess else "SD"
            here_lg = rname[3:] if rname.startswith("HD_") else ""

        roads_by_id[rid] = r
        road_meta[rid] = {
            "road_id": rid,
            "road_name": rname,
            "length": rlen,
            "junction": junc_str,
            "is_junction": is_junc,
            "source": source,
            "here_lane_group": here_lg,
        }

        # Collect lane widths, driving lane IDs, and OSM lane way IDs
        lsec = r.find("lanes/laneSection")
        if lsec is None:
            continue
        driving_lids: list[int] = []
        t_left_edge = 0.0
        t_right_edge = 0.0
        for side in ("left", "right"):
            side_el = lsec.find(side)
            if side_el is None:
                continue
            for ln in side_el.findall("lane"):
                lid = int(ln.get("id", "0"))
                ltype = ln.get("type", "")
                ls_el = ln.find("userData/carlaLaneSource")
                if ls_el is not None and ls_el.get("osmWayId"):
                    lane_osm_ids[(rid, lid)] = ls_el.get("osmWayId", "")
                if ltype != "sidewalk":
                    w_el = ln.find("width")
                    w_a = float(w_el.get("a", "0.0")) if w_el is not None else 0.0
                    w_b = float(w_el.get("b", "0.0")) if w_el is not None else 0.0
                    w_max = max(w_a, w_a + w_b * rlen, 0.0)
                    if side == "left":
                        t_left_edge += w_max
                    else:
                        t_right_edge += w_max
                if ltype == "driving":
                    driving_lids.append(lid)

        if source == "HD":
            hd_driving_lanes += len(driving_lids)
        else:
            sd_driving_lanes += len(driving_lids)

        # Analytic planView curvature check: offset-curve fold + micro-arc spikes
        pv = r.find("planView")
        if pv is not None:
            min_fold_f = 1.0
            worst_fold_s = 0.0
            for g in pv.findall("geometry"):
                s0 = float(g.get("s", "0.0"))
                gL = float(g.get("length", "0.0"))
                children = list(g)
                if not children:
                    continue
                ch = children[0]
                if ch.tag == "arc":
                    k = float(ch.get("curvature", "0.0"))
                    if gL < 0.25 and abs(k) > 0.5:
                        micro_arcs.append({
                            "road_id": rid,
                            "road_name": rname,
                            "source": source,
                            "here_lane_group": here_lg,
                            "s": round(s0, 3),
                            "length_m": round(gL, 4),
                            "curvature": round(k, 4),
                            "radius_m": round(1.0 / abs(k), 4),
                        })
                    f = 1.0
                    if t_left_edge > 0.0:
                        f = min(f, 1.0 - t_left_edge * k)
                    if t_right_edge > 0.0:
                        f = min(f, 1.0 + t_right_edge * k)
                    if f < min_fold_f:
                        min_fold_f = f
                        worst_fold_s = s0 + 0.5 * gL
                elif ch.tag == "paramPoly3":
                    bU = float(ch.get("bU", "1.0"))
                    cU = float(ch.get("cU", "0.0"))
                    dU = float(ch.get("dU", "0.0"))
                    bV = float(ch.get("bV", "0.0"))
                    cV = float(ch.get("cV", "0.0"))
                    dV = float(ch.get("dV", "0.0"))
                    pr = ch.get("pRange", "normalized")
                    p_max = 1.0 if pr == "normalized" else gL
                    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                        p = frac * p_max
                        du = bU + 2.0 * cU * p + 3.0 * dU * p * p
                        dv = bV + 2.0 * cV * p + 3.0 * dV * p * p
                        ddu = 2.0 * cU + 6.0 * dU * p
                        ddv = 2.0 * cV + 6.0 * dV * p
                        spd = math.hypot(du, dv)
                        if spd > 1e-9:
                            k = (du * ddv - dv * ddu) / (spd * spd * spd)
                            f = 1.0
                            if t_left_edge > 0.0:
                                f = min(f, 1.0 - t_left_edge * k)
                            if t_right_edge > 0.0:
                                f = min(f, 1.0 + t_right_edge * k)
                            if f < min_fold_f:
                                min_fold_f = f
                                worst_fold_s = s0 + frac * gL
            if min_fold_f <= 0.0:
                folded_roads.append({
                    "road_id": rid,
                    "road_name": rname,
                    "source": source,
                    "is_junction": is_junc,
                    "here_lane_group": here_lg,
                    "min_fold_factor": round(min_fold_f, 4),
                    "s": round(worst_fold_s, 2),
                })

        # Native carla.Map driving-lane-centre 3-point turning radius check
        if carla_map is not None and driving_lids and rlen >= 0.5:
            step = 0.25 if rlen <= 40.0 else 0.5
            n_steps = int(rlen / step)
            if n_steps >= 2:
                for lid in driving_lids:
                    pts: list[tuple[float, float, float]] = []
                    for i in range(n_steps + 1):
                        s_val = min(i * step, max(rlen - 1e-3, 0.0))
                        wp = carla_map.get_waypoint_xodr(rid, lid, s_val)
                        if wp is not None:
                            loc = wp.transform.location
                            pts.append((wp.s, loc.x, loc.y))
                    if len(pts) < 3:
                        continue
                    min_r = float("inf")
                    worst_s = 0.0
                    for a, b, c in zip(pts, pts[1:], pts[2:]):
                        ax, ay = a[1], a[2]
                        bx, by = b[1], b[2]
                        cx, cy = c[1], c[2]
                        cross = abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
                        if cross > 1e-9:
                            rad = (
                                math.hypot(bx - ax, by - ay)
                                * math.hypot(cx - bx, cy - by)
                                * math.hypot(cx - ax, cy - ay)
                                / (2.0 * cross)
                            )
                            if rad < min_r:
                                min_r = rad
                                worst_s = b[0]
                    if min_r < min_turn_radius:
                        tight_lanes.append({
                            "road_id": rid,
                            "lane_id": lid,
                            "road_name": rname,
                            "source": source,
                            "is_junction": is_junc,
                            "junction": junc_str,
                            "here_lane_group": here_lg,
                            "osm_way_id": lane_osm_ids.get((rid, lid), ""),
                            "min_radius_m": round(min_r, 4),
                            "s": round(worst_s, 2),
                            "length_m": round(rlen, 2),
                        })

    # Seam continuity check (corridor + junction driving-lane transitions via carla.Map)
    if carla_map is not None:
        checked_seams: set[tuple[int, int, str, int, int, str]] = set()

        def _check_lane_seam(
            ra_id: int, la_id: int, end_a: str,
            rb_id: int, lb_id: int, end_b: str,
        ) -> None:
            if ra_id == rb_id or ra_id not in road_meta or rb_id not in road_meta:
                return
            key = (
                (ra_id, la_id, end_a, rb_id, lb_id, end_b)
                if (ra_id, la_id, end_a) <= (rb_id, lb_id, end_b)
                else (rb_id, lb_id, end_b, ra_id, la_id, end_a)
            )
            if key in checked_seams:
                return
            checked_seams.add(key)

            len_a = road_meta[ra_id]["length"]
            len_b = road_meta[rb_id]["length"]
            if len_a < 0.05 or len_b < 0.05:
                return
            sa = 1e-3 if end_a == "start" else max(len_a - 1e-3, 0.0)
            sb = 1e-3 if end_b == "start" else max(len_b - 1e-3, 0.0)
            wp_a = carla_map.get_waypoint_xodr(ra_id, la_id, sa)
            wp_b = carla_map.get_waypoint_xodr(rb_id, lb_id, sb)
            if wp_a is None or wp_b is None:
                return
            gap = math.hypot(
                wp_a.transform.location.x - wp_b.transform.location.x,
                wp_a.transform.location.y - wp_b.transform.location.y,
            )
            ya = wp_a.transform.rotation.yaw
            yb = wp_b.transform.rotation.yaw
            d_yaw = abs((ya - yb + 180.0) % 360.0 - 180.0)
            # Opposite contact orientations (start<->start or end<->end) can flip yaw by 180 deg
            if end_a == end_b and d_yaw > 90.0:
                d_yaw = abs(180.0 - d_yaw)
            if gap > max_seam_gap or d_yaw > max_seam_heading_deg:
                ma = road_meta[ra_id]
                mb = road_meta[rb_id]
                src = "HD" if (ma["source"] == "HD" and mb["source"] == "HD") else "SD"
                seam_defects.append({
                    "from_road": ra_id,
                    "from_lane": la_id,
                    "from_end": end_a,
                    "to_road": rb_id,
                    "to_lane": lb_id,
                    "to_end": end_b,
                    "source": src,
                    "is_junction": ma["is_junction"] or mb["is_junction"],
                    "from_here_lg": ma["here_lane_group"],
                    "to_here_lg": mb["here_lane_group"],
                    "gap_m": round(gap, 4),
                    "heading_deg": round(d_yaw, 3),
                })

        # 1. Direct road-to-road links (corridor<->corridor & connecting->corridor)
        for rid, r in roads_by_id.items():
            link = r.find("link")
            if link is None:
                continue
            lsecs = r.findall("lanes/laneSection")
            if not lsecs:
                continue
            for end_name, tag_name, lsec_el in (
                ("start", "predecessor", lsecs[0]),
                ("end", "successor", lsecs[-1]),
            ):
                lk = link.find(tag_name)
                if lk is None or lk.get("elementType") != "road":
                    continue
                nb_id = int(lk.get("elementId", "-1"))
                nb_cp = lk.get("contactPoint", "")
                if nb_cp not in ("start", "end"):
                    continue
                for side in ("left", "right"):
                    s_el = lsec_el.find(side)
                    if s_el is None:
                        continue
                    for ln in s_el.findall("lane"):
                        if ln.get("type") != "driving":
                            continue
                        lid = int(ln.get("id", "0"))
                        llk = ln.find(f"link/{tag_name}")
                        if llk is not None:
                            nb_lid = int(llk.get("id", "0"))
                            if nb_lid != 0:
                                _check_lane_seam(rid, lid, end_name, nb_id, nb_lid, nb_cp)

        # 2. Junction <connection> links (incoming road -> connecting road)
        for j_el in root.findall("junction"):
            jid_str = j_el.get("id", "")
            for conn in j_el.findall("connection"):
                in_id = int(conn.get("incomingRoad", "-1"))
                cn_id = int(conn.get("connectingRoad", "-1"))
                cp = conn.get("contactPoint", "start")
                if in_id == cn_id or in_id not in roads_by_id or cn_id not in roads_by_id or cp not in ("start", "end"):
                    continue
                # Determine which end of incomingRoad touches connectingRoad's `cp` end:
                # 1) Prefer connectingRoad's explicit predecessor/successor contactPoint
                cn_r = roads_by_id[cn_id]
                cn_link = cn_r.find("link")
                in_end: str | None = None
                if cn_link is not None:
                    cn_tag = "predecessor" if cp == "start" else "successor"
                    cn_lk = cn_link.find(cn_tag)
                    if (
                        cn_lk is not None
                        and cn_lk.get("elementType") == "road"
                        and int(cn_lk.get("elementId", "-1")) == in_id
                        and cn_lk.get("contactPoint") in ("start", "end")
                    ):
                        in_end = cn_lk.get("contactPoint")
                # 2) Fallback: incomingRoad's <link> pointing to this junction
                if in_end is None:
                    in_r = roads_by_id[in_id]
                    in_link = in_r.find("link")
                    if in_link is not None:
                        pr = in_link.find("predecessor")
                        su = in_link.find("successor")
                        pr_j = pr is not None and pr.get("elementType") == "junction" and pr.get("elementId") == jid_str
                        su_j = su is not None and su.get("elementType") == "junction" and su.get("elementId") == jid_str
                        if pr_j and not su_j:
                            in_end = "start"
                        elif su_j and not pr_j:
                            in_end = "end"
                # 3) Final fallback: pick whichever end of incomingRoad is geometrically closer
                if in_end is None:
                    len_in = road_meta[in_id]["length"]
                    len_cn = road_meta[cn_id]["length"]
                    s_cn = 1e-3 if cp == "start" else max(len_cn - 1e-3, 0.0)
                    first_ll = conn.find("laneLink")
                    fl0 = int(first_ll.get("from", "0")) if first_ll is not None else 0
                    tl0 = int(first_ll.get("to", "0")) if first_ll is not None else 0
                    wp_cn = carla_map.get_waypoint_xodr(cn_id, tl0, s_cn) if tl0 != 0 else None
                    wp_in_s = carla_map.get_waypoint_xodr(in_id, fl0, 1e-3) if fl0 != 0 else None
                    wp_in_e = carla_map.get_waypoint_xodr(in_id, fl0, max(len_in - 1e-3, 0.0)) if fl0 != 0 else None
                    if wp_cn is not None and wp_in_s is not None and wp_in_e is not None:
                        ds = math.hypot(
                            wp_cn.transform.location.x - wp_in_s.transform.location.x,
                            wp_cn.transform.location.y - wp_in_s.transform.location.y,
                        )
                        de = math.hypot(
                            wp_cn.transform.location.x - wp_in_e.transform.location.x,
                            wp_cn.transform.location.y - wp_in_e.transform.location.y,
                        )
                        in_end = "start" if ds <= de else "end"
                    else:
                        in_end = "end"
                # Check driving laneLinks
                cn_lsec = cn_r.find("lanes/laneSection")
                cn_drv = set()
                if cn_lsec is not None:
                    for side in ("left", "right"):
                        for ln in cn_lsec.findall(f"{side}/lane"):
                            if ln.get("type") == "driving":
                                cn_drv.add(int(ln.get("id", "0")))
                for ll in conn.findall("laneLink"):
                    fl = int(ll.get("from", "0"))
                    tl = int(ll.get("to", "0"))
                    if fl != 0 and tl in cn_drv:
                        _check_lane_seam(in_id, fl, in_end, cn_id, tl, cp)

    tight_lanes.sort(key=lambda x: x["min_radius_m"])
    folded_roads.sort(key=lambda x: x["min_fold_factor"])
    micro_arcs.sort(key=lambda x: -abs(x["curvature"]))
    seam_defects.sort(key=lambda x: -(x["gap_m"] + 0.05 * x["heading_deg"]))

    hd_tight = [x for x in tight_lanes if x["source"] == "HD"]
    sd_tight = [x for x in tight_lanes if x["source"] == "SD"]
    hd_folds = [x for x in folded_roads if x["source"] == "HD"]
    sd_folds = [x for x in folded_roads if x["source"] == "SD"]
    hd_seams = [x for x in seam_defects if x["source"] == "HD"]
    sd_seams = [x for x in seam_defects if x["source"] == "SD"]

    return {
        "thresholds": {
            "min_turn_radius_m": min_turn_radius,
            "max_seam_gap_m": max_seam_gap,
            "max_seam_heading_deg": max_seam_heading_deg,
        },
        "counts": {
            "hd_driving_lanes": hd_driving_lanes,
            "sd_driving_lanes": sd_driving_lanes,
            "hd_tight_lanes": len(hd_tight),
            "sd_tight_lanes": len(sd_tight),
            "hd_folded_roads": len(hd_folds),
            "sd_folded_roads": len(sd_folds),
            "micro_arcs": len(micro_arcs),
            "hd_seam_defects": len(hd_seams),
            "sd_seam_defects": len(sd_seams),
        },
        "tight_lanes": tight_lanes,
        "folded_roads": folded_roads,
        "micro_arcs": micro_arcs,
        "seam_defects": seam_defects,
        "has_hd_issues": bool(hd_tight or hd_folds or hd_seams or any(m["source"] == "HD" for m in micro_arcs)),
        "has_any_issues": bool(tight_lanes or folded_roads or seam_defects or micro_arcs),
    }


def format_drivability_report(
    report: dict[str, Any],
    max_hd_tight: int = 8,
    max_sd_tight: int = 4,
    max_seams: int = 5,
    prefix: str = "[carla-map]",
) -> list[str]:
    """Formats a `validate_xodr_drivability` result into concise, actionable log lines."""
    c = report["counts"]
    th = report["thresholds"]
    r_min = th["min_turn_radius_m"]
    lines: list[str] = []

    if not report["has_any_issues"]:
        lines.append(
            f"{prefix} Drivability check passed: {c['hd_driving_lanes']} HD + {c['sd_driving_lanes']} SD "
            f"driving lanes (all R_lc >= {r_min:.2f} m, 0 folds, 0 seam defects)."
        )
        return lines

    lines.append(
        f"{prefix} Drivability audit (R_min={r_min:.2f} m, seam<={th['max_seam_gap_m']:.2f} m / "
        f"{th['max_seam_heading_deg']:.1f} deg): "
        f"HD tight={c['hd_tight_lanes']}/{c['hd_driving_lanes']}, folds={c['hd_folded_roads']}, "
        f"seams={c['hd_seam_defects']} | "
        f"SD tight={c['sd_tight_lanes']}/{c['sd_driving_lanes']}, folds={c['sd_folded_roads']}, "
        f"seams={c['sd_seam_defects']} | micro-arcs={c['micro_arcs']}"
    )

    hd_tight = [x for x in report["tight_lanes"] if x["source"] == "HD"]
    if hd_tight:
        lines.append(f"{prefix}   Tightest HD driving lanes (R_lc < {r_min:.2f} m):")
        for x in hd_tight[:max_hd_tight]:
            here_s = f" HERE_LG={x['here_lane_group']}" if x["here_lane_group"] else ""
            osm_s = f" OSM_way={x['osm_way_id']}" if x["osm_way_id"] else ""
            kind = "junc" if x["is_junction"] else "corr"
            lines.append(
                f"{prefix}     - road {x['road_id']} lane {x['lane_id']} ({kind}, '{x['road_name']}'):"
                f" R_lc={x['min_radius_m']:.2f} m at s={x['s']:.2f} m{here_s}{osm_s}"
            )
        if len(hd_tight) > max_hd_tight:
            lines.append(f"{prefix}     ... and {len(hd_tight) - max_hd_tight} more HD tight lanes.")

    sd_tight = [x for x in report["tight_lanes"] if x["source"] == "SD"]
    if sd_tight:
        lines.append(f"{prefix}   Tightest SD fallback driving lanes (R_lc < {r_min:.2f} m):")
        for x in sd_tight[:max_sd_tight]:
            kind = "junc" if x["is_junction"] else "corr"
            lines.append(
                f"{prefix}     - road {x['road_id']} lane {x['lane_id']} ({kind}, '{x['road_name']}'):"
                f" R_lc={x['min_radius_m']:.2f} m at s={x['s']:.2f} m"
            )
        if len(sd_tight) > max_sd_tight:
            lines.append(f"{prefix}     ... and {len(sd_tight) - max_sd_tight} more SD tight lanes.")

    if report["folded_roads"]:
        lines.append(f"{prefix}   Offset-folded roads (1 - t*k <= 0):")
        for f in report["folded_roads"][:5]:
            here_s = f" HERE_LG={f['here_lane_group']}" if f["here_lane_group"] else ""
            lines.append(
                f"{prefix}     - [{f['source']}] road {f['road_id']} ('{f['road_name']}'):"
                f" min(1-t*k)={f['min_fold_factor']:.3f} at s={f['s']:.2f} m{here_s}"
            )

    if report["seam_defects"]:
        lines.append(f"{prefix}   Seam continuity warnings:")
        for s in report["seam_defects"][:max_seams]:
            lg_s = f" HERE_LG={s['from_here_lg']}->{s['to_here_lg']}" if (s["from_here_lg"] or s["to_here_lg"]) else ""
            lines.append(
                f"{prefix}     - [{s['source']}] road {s['from_road']}/{s['from_lane']} -> "
                f"road {s['to_road']}/{s['to_lane']}: gap={s['gap_m']:.3f} m, d_yaw={s['heading_deg']:.2f} deg{lg_s}"
            )
        if len(report["seam_defects"]) > max_seams:
            lines.append(f"{prefix}     ... and {len(report['seam_defects']) - max_seams} more seam warnings.")

    return lines
