#!/usr/bin/env python3
"""
Geographic Traffic Sign Region Resolver for CARLA Map Maker.

Resolves the traffic sign convention (`vienna`, `mutcd`, `gb`, `uk`, `jp`),
ISO-2 country code, and speed-limit unit (`km/h` vs `mph`) from a map's
geographic coordinates `(lat, lon)` (extracted from OSM or OpenDRIVE
`<geoReference>`) or an explicit user override (`--sign-region`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import xml.etree.ElementTree as ET


SUPPORTED_SIGN_REGIONS: tuple[str, ...] = ("auto", "vienna", "mutcd", "gb", "uk", "jp")


@dataclass(frozen=True)
class SignRegionSpec:
    """Resolved regional traffic sign convention for a CARLA map."""

    style: str          # "vienna" | "mutcd" | "gb" | "uk" | "jp"
    country: str        # OpenDRIVE / ISO-2 country code ("DE", "EU", "US", "CA", "AU", "CN", "GB", "JP")
    speed_unit: str     # "km/h" | "mph"
    display_name: str   # Human-readable label for logs and manifests


_EXPLICIT_ALIASES: dict[str, SignRegionSpec] = {
    "vienna": SignRegionSpec("vienna", "DE", "km/h", "Vienna Convention (Europe, km/h)"),
    "eu": SignRegionSpec("vienna", "EU", "km/h", "Vienna Convention (Europe, km/h)"),
    "europe": SignRegionSpec("vienna", "EU", "km/h", "Vienna Convention (Europe, km/h)"),
    "stvo": SignRegionSpec("vienna", "DE", "km/h", "German StVO / Vienna Convention (DE, km/h)"),
    "de": SignRegionSpec("vienna", "DE", "km/h", "German StVO / Vienna Convention (DE, km/h)"),
    "germany": SignRegionSpec("vienna", "DE", "km/h", "German StVO / Vienna Convention (DE, km/h)"),
    "mutcd": SignRegionSpec("mutcd", "US", "mph", "MUTCD (United States, mph)"),
    "us": SignRegionSpec("mutcd", "US", "mph", "MUTCD (United States, mph)"),
    "usa": SignRegionSpec("mutcd", "US", "mph", "MUTCD (United States, mph)"),
    "ca": SignRegionSpec("mutcd", "CA", "km/h", "MUTCD Metric (Canada, km/h)"),
    "canada": SignRegionSpec("mutcd", "CA", "km/h", "MUTCD Metric (Canada, km/h)"),
    "au": SignRegionSpec("mutcd", "AU", "km/h", "MUTCD / AS 1742 (Australia, km/h)"),
    "australia": SignRegionSpec("mutcd", "AU", "km/h", "MUTCD / AS 1742 (Australia, km/h)"),
    "gb": SignRegionSpec("gb", "CN", "km/h", "GB 5768 (China, km/h)"),
    "cn": SignRegionSpec("gb", "CN", "km/h", "GB 5768 (China, km/h)"),
    "china": SignRegionSpec("gb", "CN", "km/h", "GB 5768 (China, km/h)"),
    "uk": SignRegionSpec("uk", "GB", "mph", "UK TSRGD (United Kingdom, mph)"),
    "jp": SignRegionSpec("jp", "JP", "km/h", "Japan Road Signs (JP, km/h)"),
    "japan": SignRegionSpec("jp", "JP", "km/h", "Japan Road Signs (JP, km/h)"),
}


def extract_map_lat_lon_from_xodr(xodr_xml: str | None) -> tuple[float, float] | None:
    """Extracts `(lat, lon)` origin from an OpenDRIVE `<geoReference>` PROJ string."""
    if not xodr_xml:
        return None
    m_lat = re.search(r"\+lat_0=([+-]?\d+(?:\.\d+)?)", xodr_xml)
    m_lon = re.search(r"\+lon_0=([+-]?\d+(?:\.\d+)?)", xodr_xml)
    if m_lat and m_lon:
        try:
            lat = float(m_lat.group(1))
            lon = float(m_lon.group(1))
            if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0 and (abs(lat) > 1e-6 or abs(lon) > 1e-6):
                return (lat, lon)
        except ValueError:
            return None
    return None


def extract_map_lat_lon_from_osm(osm_path: str | Path | None) -> tuple[float, float] | None:
    """Computes the geographic centroid `(lat, lon)` from an OSM file (`<bounds>` or nodes)."""
    if not osm_path:
        return None
    path = Path(osm_path)
    if not path.is_file():
        return None

    lat_sum = 0.0
    lon_sum = 0.0
    count = 0
    try:
        for _ev, elem in ET.iterparse(str(path), events=("end",)):
            if elem.tag == "bounds":
                try:
                    minlat = float(elem.attrib["minlat"])
                    maxlat = float(elem.attrib["maxlat"])
                    minlon = float(elem.attrib["minlon"])
                    maxlon = float(elem.attrib["maxlon"])
                    return (0.5 * (minlat + maxlat), 0.5 * (minlon + maxlon))
                except (KeyError, ValueError):
                    pass
            elif elem.tag == "node":
                lat_s = elem.attrib.get("lat")
                lon_s = elem.attrib.get("lon")
                if lat_s and lon_s:
                    try:
                        lat_sum += float(lat_s)
                        lon_sum += float(lon_s)
                        count += 1
                    except ValueError:
                        pass
                elem.clear()
                if count >= 2000:
                    break
            elif elem.tag in ("way", "relation"):
                elem.clear()
                if count > 0:
                    break
    except Exception:
        return None

    if count > 0:
        return (lat_sum / count, lon_sum / count)
    return None


def resolve_region_from_lat_lon(lat: float, lon: float) -> SignRegionSpec:
    """
    Infers the road-sign convention from geographic `(lat, lon)` coordinates.

    Uses offline geographic bounds (zero network calls) ordered from specific
    national regions to broader continental zones:
      - United Kingdom -> `uk` (GB, mph)
      - Ireland -> `vienna` (IE, km/h)
      - Japan -> `jp` (JP, km/h)
      - China (Mainland) -> `gb` (CN, km/h)
      - United States (CONUS, Alaska, Hawaii) -> `mutcd` (US, mph)
      - Canada -> `mutcd` (CA, km/h)
      - Australia / New Zealand -> `mutcd` (AU / NZ, km/h)
      - Germany -> `vienna` (DE, km/h)
      - Continental Europe & Rest of World -> `vienna` (EU, km/h)
    """
    # 1. United Kingdom vs Ireland (check Ireland west box first so Dublin/Cork -> Vienna km/h)
    if 51.3 <= lat <= 55.4 and -10.6 <= lon <= -6.0:
        return SignRegionSpec("vienna", "IE", "km/h", "Vienna Convention (Ireland, km/h)")
    if 49.8 <= lat <= 60.9 and -8.2 <= lon <= 1.8:
        return SignRegionSpec("uk", "GB", "mph", "UK TSRGD (United Kingdom, mph)")

    # 2. Japan (Honshu, Hokkaido, Kyushu, Shikoku, Okinawa)
    if 24.0 <= lat <= 45.6 and 122.9 <= lon <= 146.0:
        # Exclude Korean peninsula and Taiwan from Japan's bounding box
        if not (33.0 <= lat <= 43.0 and 124.0 <= lon <= 130.5) and not (21.8 <= lat <= 25.4 and 119.5 <= lon <= 122.5):
            return SignRegionSpec("jp", "JP", "km/h", "Japan Road Signs (JP, km/h)")

    # 3. Mainland China (GB 5768)
    if 18.0 <= lat <= 53.6 and 73.5 <= lon <= 135.1:
        # Exclude Korean peninsula, Taiwan, and Southeast Asia south of Yunnan/Guangxi
        if not (33.0 <= lat <= 43.0 and 124.5 <= lon <= 131.0) and not (21.8 <= lat <= 25.4 and 119.5 <= lon <= 122.5):
            if not (lat < 21.5 and lon < 108.0):
                return SignRegionSpec("gb", "CN", "km/h", "GB 5768 (China, km/h)")

    # 4. United States (CONUS, Alaska, Hawaii) vs Canada
    # Southern Ontario / Quebec dip below 49°N (e.g., Toronto 43.65°N, -79.38°W; Montreal 45.5°N, -73.6°W)
    in_southern_canada = (
        (42.0 <= lat <= 49.0 and -83.1 <= lon <= -71.0 and lat > (42.0 + (lon + 83.0) * 0.25))
        or (45.0 <= lat <= 49.0 and -71.0 <= lon <= -59.5)
    )
    if in_southern_canada:
        return SignRegionSpec("mutcd", "CA", "km/h", "MUTCD Metric (Canada, km/h)")

    # CONUS
    if 24.4 <= lat <= 49.0 and -125.0 <= lon <= -66.9:
        return SignRegionSpec("mutcd", "US", "mph", "MUTCD (United States, mph)")
    # Alaska
    if 51.2 <= lat <= 71.5 and -179.2 <= lon <= -129.9:
        return SignRegionSpec("mutcd", "US", "mph", "MUTCD (United States / Alaska, mph)")
    # Hawaii
    if 18.8 <= lat <= 22.4 and -160.3 <= lon <= -154.7:
        return SignRegionSpec("mutcd", "US", "mph", "MUTCD (United States / Hawaii, mph)")
    # Rest of Canada
    if 49.0 < lat <= 83.2 and -141.0 <= lon <= -52.5:
        return SignRegionSpec("mutcd", "CA", "km/h", "MUTCD Metric (Canada, km/h)")

    # 5. Australia & New Zealand
    if -44.0 <= lat <= -10.0 and 112.0 <= lon <= 154.0:
        return SignRegionSpec("mutcd", "AU", "km/h", "MUTCD / AS 1742 (Australia, km/h)")
    if -47.5 <= lat <= -34.0 and 166.0 <= lon <= 179.0:
        return SignRegionSpec("mutcd", "NZ", "km/h", "MUTCD Metric (New Zealand, km/h)")

    # 6. Germany (explicit DE country tag)
    if 47.25 <= lat <= 55.1 and 5.85 <= lon <= 15.05:
        return SignRegionSpec("vienna", "DE", "km/h", "German StVO / Vienna Convention (DE, km/h)")

    # 7. France
    if 42.3 <= lat <= 51.1 and -4.9 <= lon <= 8.2:
        return SignRegionSpec("vienna", "FR", "km/h", "Vienna Convention (France, km/h)")

    # 8. Continental Europe & Rest of World default (Vienna Convention)
    return SignRegionSpec("vienna", "EU", "km/h", "Vienna Convention (EU / International, km/h)")


def resolve_sign_region(
    requested: str = "auto",
    lat: float | None = None,
    lon: float | None = None,
    xodr_xml: str | None = None,
    osm_path: str | Path | None = None,
) -> SignRegionSpec:
    """
    Resolves the traffic sign region from an explicit override or map coordinates.

    Priority:
      1. Explicit non-`"auto"` `requested` value (`vienna`, `mutcd`, `gb`, `uk`, `jp`, or country alias)
      2. Explicit `(lat, lon)` arguments
      3. OpenDRIVE `<geoReference>` `+lat_0`/`+lon_0`
      4. OSM file `<bounds>` / node centroid
      5. Default fallback: Vienna Convention (`DE`, `km/h`)
    """
    key = (requested or "auto").strip().lower()
    if key != "auto":
        if key in _EXPLICIT_ALIASES:
            return _EXPLICIT_ALIASES[key]
        raise ValueError(
            f"Unsupported sign region {requested!r}. "
            f"Choose one of: {', '.join(SUPPORTED_SIGN_REGIONS)} (or country codes US, DE, CN, UK, JP, CA, AU)."
        )

    coords: tuple[float, float] | None = None
    if lat is not None and lon is not None:
        coords = (float(lat), float(lon))
    if coords is None and xodr_xml:
        coords = extract_map_lat_lon_from_xodr(xodr_xml)
    if coords is None and osm_path:
        coords = extract_map_lat_lon_from_osm(osm_path)

    if coords is not None:
        return resolve_region_from_lat_lon(coords[0], coords[1])

    return SignRegionSpec("vienna", "DE", "km/h", "German StVO / Vienna Convention (default, km/h)")
