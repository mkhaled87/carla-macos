#!/usr/bin/env python3
"""
Municipal Utilities & Fire Hydrants Engine for CARLA Map Maker.

Milestone 15 (M15):
  - Ingests OSM nodes and features tagged with:
      * emergency=fire_hydrant (pillar vs. underground, diameter, style, operator)
      * man_made=street_cabinet (telecom, power, traffic_control, postal_service)
      * man_made=manhole (storm drain, sewer, telecom, water, power)
      * utility=* (telecom, power, gas, water)
  - Filters out underground and indoor features (level < 0, indoor=yes).
  - Selects authentic packaged CARLA assets:
      * Pillar Fire Hydrants: /Game/Carla/Static/Static/00_LegacyAssets/SM_FireHdrant.SM_FireHdrant
      * Street Cabinets: /Game/Carla/Static/Static/00_LegacyAssets/SM_LightBox1.SM_LightBox1 and SM_MailBox
      * Ground Utility Covers: High-detail 3D cast-iron surface meshes (circular manhole covers & rectangular DIN 4055 hydrant plates)
  - Synthesizes procedural fire hydrants along road corridors lacking hydrants (DIN 14461 standard: 100m-150m spacing).
  - Rigorous spatial safety & clearance:
      * 0 encroachment into active vehicular driving lanes (minimum 0.35m setback).
      * 0 collision with dedicated cycleway corridors.
      * Zero penetration into building interiors.
      * Roadway-facing orientation for pillar hydrants.
  - NavMesh obstacle registration for standing utilities and walkable surface for flush covers.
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
# Asset Constants
# -----------------------------------------------------------------------------

ASSET_PILLAR_HYDRANT = "/Game/Carla/Static/Static/00_LegacyAssets/SM_FireHdrant.SM_FireHdrant"
ASSET_STREET_CABINET = "/Game/Carla/Static/Static/00_LegacyAssets/SM_LightBox1.SM_LightBox1"
ASSET_POSTAL_CABINET = "/Game/Carla/Static/Static/00_LegacyAssets/SM_MailBox.SM_MailBox"
ASSET_ROAD_MANHOLE = "/Game/Carla/Static/Road/ManholeCover/ManholeCover.ManholeCover"


@dataclass
class UtilityItem:
    """Represents a municipal utility asset, fire hydrant, or surface cover."""
    category: str  # "fire_hydrant_pillar", "fire_hydrant_underground", "street_cabinet", "manhole_cover"
    subtype: str   # "pillar", "underground", "telecom", "power", "sewer", "drain", "postal"
    location: tuple[float, float, float]  # (x, y, z) in CARLA simulation coordinates
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0)  # (pitch, yaw, roll) in degrees
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    asset_path: str | None = None
    source: str = "osm"  # "osm" or "procedural"
    osm_id: int | None = None
    tags: dict[str, str] = field(default_factory=dict)
    diameter_mm: int = 150
    operator: str = ""
    semantic_label: str = "Static"

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "category": self.category,
            "subtype": self.subtype,
            "location": [round(c, 3) for c in self.location],
            "rotation": [round(r, 2) for r in self.rotation],
            "scale": [round(s, 3) for s in self.scale],
            "source": self.source,
            "semantic_label": self.semantic_label,
        }
        if self.asset_path:
            data["asset_path"] = self.asset_path
        if self.osm_id is not None:
            data["osm_id"] = self.osm_id
        if self.diameter_mm:
            data["diameter_mm"] = self.diameter_mm
        if self.operator:
            data["operator"] = self.operator
        if self.tags:
            data["tags"] = self.tags
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UtilityItem:
        loc = tuple(data["location"])
        rot = tuple(data.get("rotation", [0.0, 0.0, 0.0]))
        scale = tuple(data.get("scale", [1.0, 1.0, 1.0]))
        return cls(
            category=data["category"],
            subtype=data.get("subtype", ""),
            location=(loc[0], loc[1], loc[2]),  # type: ignore[arg-type]
            rotation=(rot[0], rot[1], rot[2]),  # type: ignore[arg-type]
            scale=(scale[0], scale[1], scale[2]),  # type: ignore[arg-type]
            asset_path=data.get("asset_path"),
            source=data.get("source", "osm"),
            osm_id=data.get("osm_id"),
            tags=data.get("tags", {}),
            diameter_mm=data.get("diameter_mm", 150),
            operator=data.get("operator", ""),
            semantic_label=data.get("semantic_label", "Static"),
        )


def classify_utility_node(tags: dict[str, str]) -> tuple[str, str, str | None]:
    """
    Classifies an OSM node into utility category, subtype, and default asset path.
    Returns: (category, subtype, asset_path)
    """
    # 1. Fire Hydrants
    if tags.get("emergency") == "fire_hydrant":
        h_type = tags.get("fire_hydrant:type", "").lower()
        if h_type in ("pillar", "wall", "aboveground") or "pillar" in tags.get("fire_hydrant:style", "").lower():
            return "fire_hydrant_pillar", "pillar", ASSET_PILLAR_HYDRANT
        else:
            # Default in Munich / Germany is underground ('unterflurhydrant')
            return "fire_hydrant_underground", "underground", None

    # 2. Street Cabinets
    if tags.get("man_made") == "street_cabinet":
        sc_type = tags.get("street_cabinet", "").lower()
        util = tags.get("utility", "").lower()
        if sc_type == "postal_service" or tags.get("amenity") == "post_box":
            return "street_cabinet", "postal", ASSET_POSTAL_CABINET
        elif "power" in util or "electric" in util:
            return "street_cabinet", "power", ASSET_STREET_CABINET
        elif "traffic" in sc_type or "traffic" in util:
            return "street_cabinet", "traffic_control", ASSET_STREET_CABINET
        else:
            return "street_cabinet", "telecom", ASSET_STREET_CABINET

    # 3. Manholes
    if tags.get("man_made") == "manhole":
        m_type = tags.get("manhole", tags.get("utility", "drain")).lower()
        return "manhole_cover", m_type, None

    # 4. Other utilities
    if "utility" in tags:
        u_type = tags.get("utility", "").lower()
        if "cabinet" in tags.get("man_made", ""):
            return "street_cabinet", u_type, ASSET_STREET_CABINET
        return "manhole_cover", u_type, None

    return "", "", None


# -----------------------------------------------------------------------------
# Spatial Helper Functions
# -----------------------------------------------------------------------------

def point_in_polygon(x: float, y: float, polygon: Sequence[tuple[float, float]]) -> bool:
    """Standard ray-casting algorithm to test if (x, y) is inside a 2D polygon."""
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    p1x, p1y = polygon[0]
    for i in range(1, n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
        p1x, p1y = p2x, p2y
    return inside


def point_near_cycleway(
    x: float, y: float, cycleways: Sequence[Any] | None, clearance: float = 0.4
) -> bool:
    """Checks if point (x, y) is within clearance distance of any cycleway centerline."""
    if not cycleways:
        return False
    for cyc in cycleways:
        nodes = getattr(cyc, "nodes", None)
        width = getattr(cyc, "width_m", 1.8)
        safe_r = (width * 0.5) + clearance
        safe_r_sq = safe_r * safe_r
        if not nodes or len(nodes) < 2:
            continue
        for i in range(len(nodes) - 1):
            x1, y1 = nodes[i][0], nodes[i][1]
            x2, y2 = nodes[i + 1][0], nodes[i + 1][1]
            dx, dy = x2 - x1, y2 - y1
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq < 1e-6:
                d_sq = (x - x1) ** 2 + (y - y1) ** 2
            else:
                t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / seg_len_sq))
                proj_x = x1 + t * dx
                proj_y = y1 + t * dy
                d_sq = (x - proj_x) ** 2 + (y - proj_y) ** 2
            if d_sq < safe_r_sq:
                return True
    return False


def is_on_active_driving_lane(
    x: float, y: float, z: float, carla_map: Any, margin: float = 0.35
) -> bool:
    """
    Checks if a coordinate encroaches upon a CARLA driving lane or sits within margin distance.
    Returns True if unsafe (on or too close to driving lane).
    """
    if carla_map is None:
        return False
    loc = carla.Location(x=x, y=y, z=z)
    wp = carla_map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    if wp is None:
        return False
    wp_loc = wp.transform.location
    dist = math.hypot(x - wp_loc.x, y - wp_loc.y)
    half_w = wp.lane_width * 0.5
    # If inside lane half-width + safety margin
    if dist < (half_w + margin):
        return True
    return False


# -----------------------------------------------------------------------------
# OSM Extraction
# -----------------------------------------------------------------------------

def extract_osm_utilities(
    osm_path: str | Path,
    project_coord_fn: Callable[[float, float], tuple[float, float, float]],
    carla_map: Any = None,
    building_polygons: Sequence[Sequence[tuple[float, float]]] | None = None,
    cycleways: Sequence[Any] | None = None,
) -> list[UtilityItem]:
    """
    Extracts authentic fire hydrants, street cabinets, and manhole utility covers from OSM.
    Validates elevations, road orientations, and safety setbacks.
    """
    osm_file = Path(osm_path)
    if not osm_file.is_file():
        return []

    tree = ET.parse(osm_file)
    root = tree.getroot()

    items: list[UtilityItem] = []

    for node in root.findall("node"):
        tags = {tag.get("k", ""): tag.get("v", "") for tag in node.findall("tag")}
        if not tags:
            continue

        # Check indoor / underground level filtering
        level_str = tags.get("level", "0")
        try:
            if float(level_str) < 0:
                continue
        except ValueError:
            pass

        if tags.get("indoor") == "yes" or tags.get("tunnel") == "yes":
            continue

        category, subtype, asset_path = classify_utility_node(tags)
        if not category:
            continue

        lat = float(node.get("lat", 0.0))
        lon = float(node.get("lon", 0.0))
        node_id = int(node.get("id", 0))

        # Project coordinates to CARLA meters
        proj = project_coord_fn(lat, lon)
        gx, gy, gz = proj[0], proj[1], proj[2]

        # Filter out nodes penetrating buildings
        if building_polygons:
            in_bldg = any(point_in_polygon(gx, gy, poly) for poly in building_polygons)
            if in_bldg:
                continue

        # Filter out nodes right in the middle of cycleways
        if point_near_cycleway(gx, gy, cycleways, clearance=0.3):
            continue

        # Parse diameter
        diameter_str = tags.get("fire_hydrant:diameter") or tags.get("diameter") or "150"
        try:
            dia_mm = int(float(diameter_str.replace("mm", "").strip()))
        except ValueError:
            dia_mm = 150

        operator_name = tags.get("operator", "")

        # Default orientation: facing road or upright
        yaw_deg = 0.0
        pitch_deg = 0.0
        roll_deg = 0.0

        # Snap elevation and compute road-facing orientation using carla_map if available
        if carla_map is not None:
            loc = carla.Location(x=gx, y=gy, z=gz)
            # Find closest road / sidewalk waypoint for elevation
            wp_any = carla_map.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Any)
            if wp_any is not None:
                gz = wp_any.transform.location.z

            # For pillar hydrants and standing cabinets: ensure they NEVER sit on any roadway
            # lane (Driving, Biking, Shoulder, Parking, Restricted, Bidirectional, Stop).
            if category in ("fire_hydrant_pillar", "street_cabinet"):
                roadway_mask = (
                    carla.LaneType.Driving
                    | carla.LaneType.Biking
                    | carla.LaneType.Shoulder
                    | carla.LaneType.Parking
                    | carla.LaneType.Restricted
                    | carla.LaneType.Bidirectional
                    | carla.LaneType.Stop
                )
                wp_drive = carla_map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
                wp_on_road = carla_map.get_waypoint(loc, project_to_road=False, lane_type=roadway_mask)
                needs_push = wp_on_road is not None
                if not needs_push and wp_drive is not None:
                    if math.hypot(wp_drive.transform.location.x - gx, wp_drive.transform.location.y - gy) < (wp_drive.lane_width * 0.5 + 0.45):
                        needs_push = True

                if needs_push and wp_drive is not None:
                    # Walk outward past all non-sidewalk roadway lanes (Driving, Biking, Shoulder, etc.)
                    outer_wp = wp_drive
                    visited_lids = {(outer_wp.road_id, outer_wp.lane_id)}
                    while True:
                        nxt = outer_wp.get_right_lane()
                        if (
                            nxt is None
                            or nxt.road_id != outer_wp.road_id
                            or nxt.lane_id * wp_drive.lane_id <= 0
                            or (nxt.road_id, nxt.lane_id) in visited_lids
                            or nxt.lane_type in (carla.LaneType.Sidewalk, carla.LaneType.NONE)
                        ):
                            break
                        outer_wp = nxt
                        visited_lids.add((outer_wp.road_id, outer_wp.lane_id))

                    rv = outer_wp.transform.get_right_vector()
                    placed_ok = False
                    for extra in (0.55, 1.0, 1.6):
                        cand_x = outer_wp.transform.location.x + rv.x * (outer_wp.lane_width * 0.5 + extra)
                        cand_y = outer_wp.transform.location.y + rv.y * (outer_wp.lane_width * 0.5 + extra)
                        cand_loc = carla.Location(x=cand_x, y=cand_y, z=gz)
                        if carla_map.get_waypoint(cand_loc, project_to_road=False, lane_type=roadway_mask) is None:
                            gx, gy = cand_x, cand_y
                            sw_wp = carla_map.get_waypoint(cand_loc, project_to_road=False, lane_type=carla.LaneType.Sidewalk)
                            if sw_wp is not None:
                                gz = sw_wp.transform.location.z
                            placed_ok = True
                            break
                    if not placed_ok:
                        continue

                if wp_drive is not None:
                    yaw_deg = math.degrees(math.atan2(wp_drive.transform.location.y - gy, wp_drive.transform.location.x - gx))

        # Semantic Label
        if category == "fire_hydrant_pillar":
            sem_label = "Static"
            # Height of SM_FireHdrant is ~0.8m, origin is at base
            scale = (1.0, 1.0, 1.0)
        elif category == "street_cabinet":
            sem_label = "Static"
            scale = (1.0, 1.0, 1.0)
        else:
            sem_label = "Ground"
            scale = (1.0, 1.0, 1.0)

        item = UtilityItem(
            category=category,
            subtype=subtype,
            location=(gx, gy, gz),
            rotation=(pitch_deg, yaw_deg, roll_deg),
            scale=scale,
            asset_path=asset_path,
            source="osm",
            osm_id=node_id,
            tags=tags,
            diameter_mm=dia_mm,
            operator=operator_name,
            semantic_label=sem_label,
        )
        items.append(item)

    return items


# -----------------------------------------------------------------------------
# Procedural Hydrant Synthesis
# -----------------------------------------------------------------------------

def synthesize_procedural_fire_hydrants(
    carla_map: Any,
    existing_hydrants: Sequence[UtilityItem],
    spacing: float = 120.0,
    min_dist_existing: float = 80.0,
    building_polygons: Sequence[Sequence[tuple[float, float]]] | None = None,
    cycleways: Sequence[Any] | None = None,
    occupied_coords: Sequence[tuple[float, float]] | None = None,
    min_prop_clearance: float = 1.6,
) -> list[UtilityItem]:
    """
    Synthesizes procedural pillar fire hydrants along road corridors lacking hydrants
    to meet municipal safety regulations (DIN 14461 spacing: 100m-150m).
    Places hydrants strictly on the sidewalk/verge with a 0.5m curb setback facing the road.
    """
    if carla_map is None:
        return []

    # Collect existing hydrant 2D positions
    existing_coords = [
        (h.location[0], h.location[1])
        for h in existing_hydrants
        if "hydrant" in h.category
    ]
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

    synth_items: list[UtilityItem] = []
    rng = random.Random(42)

    # Sample road network waypoints
    try:
        wps = carla_map.generate_waypoints(distance=spacing)
    except Exception:
        return []

    roadway_mask = (
        carla.LaneType.Driving
        | carla.LaneType.Biking
        | carla.LaneType.Shoulder
        | carla.LaneType.Parking
        | carla.LaneType.Restricted
        | carla.LaneType.Bidirectional
        | carla.LaneType.Stop
    )

    for wp in wps:
        if wp.lane_type != carla.LaneType.Driving or wp.is_junction:
            continue

        # Traverse outward past ALL non-sidewalk roadway lanes (Driving, Biking, Shoulder, Parking, etc.)
        curr_wp = wp
        visited_lids = {(curr_wp.road_id, curr_wp.lane_id)}
        while True:
            nxt = curr_wp.get_right_lane()
            if (
                nxt is None
                or nxt.road_id != curr_wp.road_id
                or nxt.lane_id * wp.lane_id <= 0
                or (nxt.road_id, nxt.lane_id) in visited_lids
                or nxt.lane_type in (carla.LaneType.Sidewalk, carla.LaneType.NONE)
            ):
                break
            curr_wp = nxt
            visited_lids.add((curr_wp.road_id, curr_wp.lane_id))

        loc = curr_wp.transform.location
        rv = curr_wp.transform.get_right_vector()
        fv = curr_wp.transform.get_forward_vector()
        nx, ny = rv.x, rv.y

        # Place 0.55m past the outermost roadway curb onto the sidewalk/verge.
        # Stagger +3.5m along the road tangent (and try alternate nudges if colliding with
        # another prop layer such as a traffic sign or streetlight).
        half_w = curr_wp.lane_width * 0.5
        setback = half_w + 0.45
        chosen = None
        for along in (0.0, -3.5, 3.5, -6.0):
            if along > 0.1:
                nxts = wp.next(along)
                if not nxts or any(n.is_junction for n in nxts):
                    continue
            elif along < -0.1:
                prevs = wp.previous(-along)
                if not prevs or any(p.is_junction for p in prevs):
                    continue
            cand_x = loc.x + setback * nx + along * fv.x
            cand_y = loc.y + setback * ny + along * fv.y
            cand_z = loc.z
            cand_loc = carla.Location(x=cand_x, y=cand_y, z=cand_z)
            if _hits_occupied(cand_x, cand_y):
                continue
            if carla_map.get_waypoint(cand_loc, project_to_road=False, lane_type=roadway_mask) is not None:
                continue
            if is_on_active_driving_lane(cand_x, cand_y, cand_z, carla_map, margin=0.35):
                continue
            near_wp = carla_map.get_waypoint(cand_loc, project_to_road=False, lane_type=carla.LaneType.Sidewalk)
            if near_wp is None:
                wp_drv_h = carla_map.get_waypoint(cand_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
                if wp_drv_h is not None and wp_drv_h.is_junction:
                    d_h = math.hypot(cand_x - wp_drv_h.transform.location.x, cand_y - wp_drv_h.transform.location.y)
                    if d_h < (wp_drv_h.lane_width * 0.5 + 3.5):
                        continue
            if point_near_cycleway(cand_x, cand_y, cycleways, clearance=0.35):
                continue
            if building_polygons and any(point_in_polygon(cand_x, cand_y, poly) for poly in building_polygons):
                continue
            if near_wp is not None:
                cand_z = near_wp.transform.location.z + 0.15
            chosen = (cand_x, cand_y, cand_z)
            break

        if chosen is None:
            continue
        hx, hy, hz = chosen

        # Check distance to existing hydrants
        too_close = False
        for ex, ey in existing_coords:
            if math.hypot(hx - ex, hy - ey) < min_dist_existing:
                too_close = True
                break
        if too_close:
            continue

        # Orientation: face toward the carriageway (facing -nx, -ny)
        face_road_yaw = math.degrees(math.atan2(-ny, -nx))

        item = UtilityItem(
            category="fire_hydrant_pillar",
            subtype="pillar",
            location=(hx, hy, hz),
            rotation=(0.0, face_road_yaw, 0.0),
            scale=(1.0, 1.0, 1.0),
            asset_path=ASSET_PILLAR_HYDRANT,
            source="procedural",
            osm_id=None,
            tags={"emergency": "fire_hydrant", "fire_hydrant:type": "pillar", "source": "procedural_din14461"},
            diameter_mm=100,
            operator="Municipal Fire Service",
            semantic_label="Static",
        )
        synth_items.append(item)
        existing_coords.append((hx, hy))

    return synth_items


# -----------------------------------------------------------------------------
# 3D Mesh Generation for Surface Covers (Manholes & Underground Hydrants)
# -----------------------------------------------------------------------------

def generate_utility_mesh_layers(
    utilities: Sequence[UtilityItem],
) -> dict[str, Any]:
    """
    Generates watertight 3D polygonal CMesh geometry for ground utility covers:
      - Circular manhole covers (16-gon disc with beveled rim, grip pattern, radius 0.32m, height 0.015m)
      - Rectangular DIN 4055 underground hydrant plates (0.36m x 0.26m x 0.015m with beveled rim)
    Sits flush (+0.012m) on pavement to prevent z-fighting and provide photorealistic street detail.
    """
    vertices: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []

    num_circular_manholes = 0
    num_rectangular_hydrants = 0

    for u in utilities:
        cx, cy, cz = u.location
        # Elevation offset +0.020m to rest crisp and visible above road asphalt & markings
        top_z = cz + 0.020
        base_z = cz + 0.005
        yaw_rad = math.radians(u.rotation[1])
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)

        if u.category == "manhole_cover":
            # Circular cast-iron cover (DIN EN 124: 640-760 mm diameter -> 0.32-0.38 m radius)
            num_circular_manholes += 1
            rad = max(0.28, min(0.42, u.diameter_mm * 0.0005)) if (u.diameter_mm and u.diameter_mm >= 400) else 0.34
            num_seg = 16
            center_idx = len(vertices)
            vertices.append((cx, cy, top_z))
            normals.append((0.0, 0.0, 1.0))
            uvs.append((0.5, 0.5))

            # Rim vertices
            rim_start = len(vertices)
            for i in range(num_seg):
                angle = (2.0 * math.pi * i) / num_seg
                rx = rad * math.cos(angle)
                ry = rad * math.sin(angle)
                # Rotate by yaw
                gx = cx + (rx * cos_y - ry * sin_y)
                gy = cy + (rx * sin_y + ry * cos_y)
                vertices.append((gx, gy, top_z))
                normals.append((0.0, 0.0, 1.0))
                uvs.append((0.5 + 0.5 * math.cos(angle), 0.5 + 0.5 * math.sin(angle)))

            # Base rim vertices for solid bevel
            base_start = len(vertices)
            for i in range(num_seg):
                angle = (2.0 * math.pi * i) / num_seg
                rx = (rad + 0.02) * math.cos(angle)
                ry = (rad + 0.02) * math.sin(angle)
                gx = cx + (rx * cos_y - ry * sin_y)
                gy = cy + (rx * sin_y + ry * cos_y)
                vertices.append((gx, gy, base_z))
                # Side normals
                nx = math.cos(angle) * cos_y - math.sin(angle) * sin_y
                ny = math.cos(angle) * sin_y + math.sin(angle) * cos_y
                normals.append((nx, ny, 0.0))
                uvs.append((i / num_seg, 0.0))

            # Top fan triangles (UE skyward CW winding: Cross(v2-v0, v1-v0).z > 0)
            for i in range(num_seg):
                next_i = (i + 1) % num_seg
                triangles.append((center_idx, rim_start + next_i, rim_start + i))

            # Outward-facing skirt / bevel triangles
            for i in range(num_seg):
                next_i = (i + 1) % num_seg
                t0 = rim_start + i
                t1 = rim_start + next_i
                b0 = base_start + i
                b1 = base_start + next_i
                triangles.append((t0, t1, b0))
                triangles.append((t1, b1, b0))

        elif u.category == "fire_hydrant_underground":
            # Rectangular cast-iron plate per DIN 4055 (approx 0.36m x 0.26m)
            num_rectangular_hydrants += 1
            hw = 0.18
            hl = 0.13

            # 4 local corners
            corners_local = [
                (-hw, -hl),
                (hw, -hl),
                (hw, hl),
                (-hw, hl),
            ]

            c_start = len(vertices)
            for lx, ly in corners_local:
                gx = cx + (lx * cos_y - ly * sin_y)
                gy = cy + (lx * sin_y + ly * cos_y)
                vertices.append((gx, gy, top_z))
                normals.append((0.0, 0.0, 1.0))
                uvs.append((lx / (2 * hw) + 0.5, ly / (2 * hl) + 0.5))

            # Top surface (UE skyward CW winding)
            triangles.append((c_start, c_start + 2, c_start + 1))
            triangles.append((c_start, c_start + 3, c_start + 2))

            # Skirt vertices for chamfered edge
            b_start = len(vertices)
            for lx, ly in corners_local:
                bx = lx * 1.08
                by = ly * 1.08
                gx = cx + (bx * cos_y - by * sin_y)
                gy = cy + (bx * sin_y + by * cos_y)
                vertices.append((gx, gy, base_z))
                normals.append((0.0, 0.0, -1.0))
                uvs.append((0.0, 0.0))

            # Outward-facing side quads
            for i in range(4):
                next_i = (i + 1) % 4
                t0 = c_start + i
                t1 = c_start + next_i
                b0 = b_start + i
                b1 = b_start + next_i
                triangles.append((t0, t1, b0))
                triangles.append((t1, b1, b0))

    return {
        "name": "OSM_Utility_Covers",
        "semantic_label": "Ground",
        "material_preset": "/Game/Carla/Static/GenericMaterials/Metal/M_Metal_Steel.M_Metal_Steel",
        "vertices": vertices,
        "triangles": triangles,
        "normals": normals,
        "uvs": uvs,
        "num_circular_manholes": num_circular_manholes,
        "num_rectangular_hydrants": num_rectangular_hydrants,
    }


# -----------------------------------------------------------------------------
# Procedural Curb-Side Rain/Storm Drains & Random Road Manholes
# -----------------------------------------------------------------------------

def synthesize_procedural_road_details(
    carla_map: Any,
    existing_utilities: Sequence[UtilityItem] = (),
    enable_storm_drains: bool = True,
    enable_manholes: bool = True,
    drain_spacing: float = 25.0,
    manhole_spacing: float = 42.0,
) -> list[UtilityItem]:
    """
    Synthesizes realistic procedural street-level drainage & manhole features along
    non-junction OpenDRIVE corridors:
      - `storm_drain`: DIN 4052 curb-side rain/storm drain grates nestled in the
        outermost roadway gutter immediately beside the sidewalk curb.
      - `manhole_cover`: random circular cast-iron sewer/utility manhole covers
        distributed along driving lanes lacking OSM manholes.

    Placement is fully deterministic (seeded per road/lane) so repeated builds are
    reproducible.
    """
    if carla_map is None or not (enable_storm_drains or enable_manholes):
        return []

    raw_wps = carla_map.generate_waypoints(5.0)
    if not raw_wps:
        return []

    roadway_mask = (
        carla.LaneType.Driving
        | carla.LaneType.Biking
        | carla.LaneType.Shoulder
        | carla.LaneType.Parking
    )

    # Group non-junction driving waypoints by (road_id, lane_id) ordered along travel direction
    lane_chains: dict[tuple[int, int], list[Any]] = {}
    for wp in raw_wps:
        if wp.is_junction or wp.lane_type != carla.LaneType.Driving:
            continue
        lane_chains.setdefault((wp.road_id, wp.lane_id), []).append(wp)

    placed_drains: list[tuple[float, float]] = []
    placed_manholes: list[tuple[float, float]] = [
        (u.location[0], u.location[1])
        for u in existing_utilities
        if u.category == "manhole_cover"
    ]

    def _too_close(pts: list[tuple[float, float]], x: float, y: float, min_d: float) -> bool:
        d2 = min_d * min_d
        for px, py in pts:
            dx = px - x
            dy = py - y
            if dx * dx + dy * dy < d2:
                return True
        return False

    results: list[UtilityItem] = []

    for (road_id, lane_id) in sorted(lane_chains.keys()):
        chain = lane_chains[(road_id, lane_id)]
        chain.sort(key=lambda w: w.s, reverse=(lane_id > 0))
        if len(chain) < 2:
            continue

        # Deterministic per-lane PRNG
        seed = ((road_id * 73856093) ^ (lane_id * 19349663)) & 0xFFFFFFFF
        rng = random.Random(seed)

        dist_traveled = 0.0
        prev_loc = chain[0].transform.location
        next_drain_s = rng.uniform(4.0, min(drain_spacing, 15.0))
        next_manhole_s = rng.uniform(6.0, min(manhole_spacing, 24.0))

        for curr in chain:
            loc = curr.transform.location
            dist_traveled += math.hypot(loc.x - prev_loc.x, loc.y - prev_loc.y)
            prev_loc = loc
            yaw = curr.transform.rotation.yaw
            rv = curr.transform.get_right_vector()
            lw = max(curr.lane_width, 2.4)

            # 1. Curb-side rain / storm drain grate in outer gutter beside sidewalk
            if enable_storm_drains and dist_traveled >= next_drain_s:
                outer_wp = curr
                seen_lids = {outer_wp.lane_id}
                has_curb_edge = False
                while True:
                    rnxt = outer_wp.get_right_lane()
                    if rnxt is None or rnxt.road_id != outer_wp.road_id or rnxt.lane_id in seen_lids:
                        has_curb_edge = True
                        break
                    if rnxt.lane_type == carla.LaneType.Sidewalk:
                        has_curb_edge = True
                        break
                    if rnxt.lane_id * curr.lane_id <= 0 or rnxt.lane_type == carla.LaneType.NONE:
                        break
                    if rnxt.lane_type in (
                        carla.LaneType.Driving,
                        carla.LaneType.Biking,
                        carla.LaneType.Shoulder,
                        carla.LaneType.Parking,
                    ):
                        outer_wp = rnxt
                        seen_lids.add(outer_wp.lane_id)
                    else:
                        has_curb_edge = True
                        break

                if has_curb_edge and not outer_wp.is_junction:
                    o_loc = outer_wp.transform.location
                    o_rv = outer_wp.transform.get_right_vector()
                    o_yaw = outer_wp.transform.rotation.yaw
                    # On narrow curb-gutter shoulders (e.g. 0.38 m), center the grate right
                    # inside the gutter; on wider lanes, inset 0.22 m from the curb edge.
                    lat_off = max(0.0, outer_wp.lane_width * 0.5 - 0.22)
                    dx = o_loc.x + o_rv.x * lat_off
                    dy = o_loc.y + o_rv.y * lat_off
                    dz = o_loc.z
                    if not _too_close(placed_drains, dx, dy, min_d=max(10.0, drain_spacing * 0.50)):
                        chk = carla_map.get_waypoint(
                            carla.Location(x=dx, y=dy, z=dz),
                            project_to_road=False,
                            lane_type=roadway_mask,
                        )
                        if chk is not None and not chk.is_junction:
                            placed_drains.append((dx, dy))
                            results.append(UtilityItem(
                                category="storm_drain",
                                subtype="gutter_grate",
                                location=(dx, dy, chk.transform.location.z),
                                rotation=(0.0, o_yaw, 0.0),
                                scale=(1.0, 1.0, 1.0),
                                source="procedural",
                                diameter_mm=400,
                                semantic_label="Ground",
                            ))
                next_drain_s = dist_traveled + drain_spacing * rng.uniform(0.75, 1.25)

            # 2. Random cast-iron circular road manhole
            if enable_manholes and dist_traveled >= next_manhole_s:
                lat_m = rng.uniform(-0.28, 0.28) * lw
                mx = loc.x + rv.x * lat_m
                my = loc.y + rv.y * lat_m
                mz = loc.z
                if (
                    not _too_close(placed_manholes, mx, my, min_d=max(16.0, manhole_spacing * 0.45))
                    and not _too_close(placed_drains, mx, my, min_d=2.5)
                ):
                    placed_manholes.append((mx, my))
                    results.append(UtilityItem(
                        category="manhole_cover",
                        subtype="sewer",
                        location=(mx, my, mz),
                        rotation=(0.0, yaw + rng.uniform(0.0, 360.0), 0.0),
                        scale=(1.0, 1.0, 1.0),
                        source="procedural",
                        diameter_mm=rng.choice((640, 700, 760)),
                        semantic_label="Ground",
                    ))
                next_manhole_s = dist_traveled + manhole_spacing * rng.uniform(0.65, 1.45)

    return results


def generate_storm_drain_mesh_layer(
    utilities: Sequence[UtilityItem],
) -> dict[str, Any]:
    """
    Generates a detailed 3D cast-iron curb-side storm drain grate mesh layer
    (DIN 4052 frame + recessed dark sump + 6 raised transverse iron bars per drain)
    with guaranteed UE skyward CW front-face triangle winding.
    """
    vertices: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    count = 0

    def _add_box_top_and_sides(
        cx: float, cy: float, cos_y: float, sin_y: float,
        lx0: float, lx1: float, ly0: float, ly1: float,
        z_bot: float, z_top: float,
        u0: float, u1: float, v0: float, v1: float,
    ) -> None:
        corners = [(lx0, ly0), (lx1, ly0), (lx1, ly1), (lx0, ly1)]
        uv_c = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        b0 = len(vertices)
        for (lx, ly), (uu, vv) in zip(corners, uv_c):
            gx = cx + (lx * cos_y - ly * sin_y)
            gy = cy + (lx * sin_y + ly * cos_y)
            vertices.append((gx, gy, z_top))
            normals.append((0.0, 0.0, 1.0))
            uvs.append((uu, vv))
        # UE skyward CW front-face winding: Cross(v2 - v0, v1 - v0).z > 0
        triangles.append((b0, b0 + 2, b0 + 1))
        triangles.append((b0, b0 + 3, b0 + 2))
        if z_top - z_bot > 0.001:
            s0 = len(vertices)
            for (lx, ly), (uu, vv) in zip(corners, uv_c):
                gx = cx + (lx * cos_y - ly * sin_y)
                gy = cy + (lx * sin_y + ly * cos_y)
                vertices.append((gx, gy, z_bot))
                normals.append((0.0, 0.0, 0.5))
                uvs.append((uu, vv))
            for i in range(4):
                ni = (i + 1) % 4
                triangles.append((b0 + i, b0 + ni, s0 + i))
                triangles.append((b0 + ni, s0 + ni, s0 + i))

    for u in utilities:
        if u.category != "storm_drain":
            continue
        count += 1
        cx, cy, cz = u.location
        yaw_rad = math.radians(u.rotation[1])
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)

        # Standard German curb-side gully grate: 0.54 m along road x 0.36 m across gutter
        hl = 0.27
        hw = 0.18
        rim = 0.035

        # 1. Recessed dark sump plate (UV mapped to dark center region; above road & bike tint)
        _add_box_top_and_sides(
            cx, cy, cos_y, sin_y,
            -hl, hl, -hw, hw,
            cz + 0.008, cz + 0.016,
            0.0, 1.0, 0.0, 1.0,
        )
        # 2. Outer cast-iron frame rails (4 raised border strips around the grate)
        z_fr_bot = cz + 0.016
        z_fr_top = cz + 0.025
        _add_box_top_and_sides(cx, cy, cos_y, sin_y, -hl, hl, -hw, -hw + rim, z_fr_bot, z_fr_top, 0.0, 1.0, 0.0, 0.12)
        _add_box_top_and_sides(cx, cy, cos_y, sin_y, -hl, hl, hw - rim, hw, z_fr_bot, z_fr_top, 0.0, 1.0, 0.88, 1.0)
        _add_box_top_and_sides(cx, cy, cos_y, sin_y, -hl, -hl + rim, -hw + rim, hw - rim, z_fr_bot, z_fr_top, 0.0, 0.12, 0.12, 0.88)
        _add_box_top_and_sides(cx, cy, cos_y, sin_y, hl - rim, hl, -hw + rim, hw - rim, z_fr_bot, z_fr_top, 0.88, 1.0, 0.12, 0.88)

        # 3. 6 transverse cast-iron grate slats spanning the sump
        n_bars = 6
        inner_span = 2.0 * (hl - rim)
        bar_half_w = 0.013
        for bi in range(n_bars):
            bx = -(hl - rim) + inner_span * ((bi + 0.5) / n_bars)
            _add_box_top_and_sides(
                cx, cy, cos_y, sin_y,
                bx - bar_half_w, bx + bar_half_w, -hw + rim, hw - rim,
                z_fr_bot, z_fr_top,
                0.02, 0.10, 0.12, 0.88,
            )

    return {
        "name": "OSM_Storm_Drains",
        "semantic_label": "Ground",
        "vertices": vertices,
        "triangles": triangles,
        "normals": normals,
        "uvs": uvs,
        "count": count,
    }


def generate_road_detail_textures(textures_dir: Path) -> dict[str, str]:
    """
    Procedurally generates crisp 256x256 PBR albedo PNG textures for curb-side storm drain
    grates and ribbed cast-iron manhole covers.
    Returns dict mapping key ('storm_drain', 'manhole') -> relative texture path.
    """
    textures_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, str] = {}
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return out

    sz = 256
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32) / float(sz - 1)
    rng = np.random.default_rng(4242)

    # 1. Storm drain grate texture (dark iron frame + deep black drainage sump slots + metallic wear)
    grate_noise = rng.normal(0.0, 7.0, (sz, sz)).astype(np.float32)
    g_rgb = np.zeros((sz, sz, 3), dtype=np.float32)
    # Dark wet sump background
    g_rgb[:, :, 0] = 14.0 + grate_noise * 0.3
    g_rgb[:, :, 1] = 16.0 + grate_noise * 0.3
    g_rgb[:, :, 2] = 18.0 + grate_noise * 0.3
    # Cast-iron border & slat metal tint (UV border [0..0.13] and [0.87..1.0])
    is_iron = (xx < 0.13) | (xx > 0.87) | (yy < 0.13) | (yy > 0.87)
    g_rgb[is_iron, 0] = 86.0 + grate_noise[is_iron]
    g_rgb[is_iron, 1] = 84.0 + grate_noise[is_iron]
    g_rgb[is_iron, 2] = 82.0 + grate_noise[is_iron]
    rust_mask = is_iron & (rng.random((sz, sz)) < 0.14)
    g_rgb[rust_mask, 0] += 24.0
    g_rgb[rust_mask, 1] += 8.0
    g_rgb[rust_mask, 2] -= 6.0
    drain_path = textures_dir / "storm_drain_grate.png"
    Image.fromarray(np.clip(g_rgb, 0, 255).astype(np.uint8), mode="RGB").save(drain_path)
    out["storm_drain"] = "Textures/storm_drain_grate.png"

    # 2. Cast-iron manhole cover texture (concentric rings + waffle ribs + dark iron rim)
    dx = (xx - 0.5) * 2.0
    dy = (yy - 0.5) * 2.0
    rad = np.sqrt(dx * dx + dy * dy)
    m_rgb = np.zeros((sz, sz, 3), dtype=np.float32)
    m_noise = rng.normal(0.0, 6.0, (sz, sz)).astype(np.float32)
    waffle = ((np.sin(xx * 36.0 * math.pi) * np.sin(yy * 36.0 * math.pi)) > 0.15).astype(np.float32)
    rings = ((np.abs(rad - 0.88) < 0.045) | (np.abs(rad - 0.58) < 0.035) | (np.abs(rad - 0.24) < 0.035))
    base_iron = 68.0 + 22.0 * waffle + m_noise
    m_rgb[:, :, 0] = base_iron + 5.0
    m_rgb[:, :, 1] = base_iron + 2.0
    m_rgb[:, :, 2] = base_iron - 2.0
    m_rgb[rings] = np.clip(m_rgb[rings] + 28.0, 0, 255)
    outer_gap = rad > 0.94
    m_rgb[outer_gap] = 18.0
    manhole_path = textures_dir / "manhole_cover.png"
    Image.fromarray(np.clip(m_rgb, 0, 255).astype(np.uint8), mode="RGB").save(manhole_path)
    out["manhole"] = "Textures/manhole_cover.png"

    return out


# -----------------------------------------------------------------------------
# HISM Placements & NavMesh Obstacles
# -----------------------------------------------------------------------------

def generate_utility_hism_placements(
    utilities: Sequence[UtilityItem],
) -> list[dict[str, Any]]:
    """
    Groups upright standing utility assets (pillar hydrants, street cabinets)
    into Hierarchical Instanced Static Mesh (HISM) entries for manifest["placements"].
    """
    grouped: dict[str, list[dict[str, Any]]] = {}

    for u in utilities:
        if not u.asset_path or u.category not in ("fire_hydrant_pillar", "street_cabinet"):
            continue

        asset = u.asset_path
        if asset not in grouped:
            grouped[asset] = []

        gx, gy, gz = u.location
        pitch, yaw, roll = u.rotation
        sx, sy, sz = u.scale

        grouped[asset].append({
            "location": [round(gx, 3), round(gy, 3), round(gz, 3)],
            "rotation": [round(pitch, 2), round(yaw, 2), round(roll, 2)],
            "scale": [round(sx, 3), round(sy, 3), round(sz, 3)],
        })

    placements_list = [
        {"asset_path": asset, "transforms": trans_list}
        for asset, trans_list in grouped.items()
        if trans_list
    ]
    return placements_list


def generate_utility_obstacle_geometry(
    utilities: Sequence[UtilityItem],
) -> list[tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]]:
    """
    Generates 3D bounding box obstacle geometry for standing pillar hydrants and street cabinets
    so the Recast NavMesh compiler carves walkable space around them for pedestrian AI.
    """
    obstacles: list[tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]] = []

    for u in utilities:
        if u.category not in ("fire_hydrant_pillar", "street_cabinet"):
            continue

        cx, cy, cz = u.location
        if u.category == "fire_hydrant_pillar":
            # Fire hydrant bounding box: ~0.5m x 0.5m x 0.85m
            hw, hl, h_top = 0.25, 0.25, 0.85
        else:
            # Street cabinet bounding box: ~0.5m x 0.35m x 1.1m
            hw, hl, h_top = 0.35, 0.25, 1.1

        yaw_rad = math.radians(u.rotation[1])
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)

        corners_local = [
            (-hw, -hl),
            (hw, -hl),
            (hw, hl),
            (-hw, hl),
        ]

        verts: list[tuple[float, float, float]] = []
        # 4 bottom vertices
        for lx, ly in corners_local:
            gx = cx + (lx * cos_y - ly * sin_y)
            gy = cy + (lx * sin_y + ly * cos_y)
            verts.append((gx, gy, cz))
        # 4 top vertices
        for lx, ly in corners_local:
            gx = cx + (lx * cos_y - ly * sin_y)
            gy = cy + (lx * sin_y + ly * cos_y)
            verts.append((gx, gy, cz + h_top))

        # 12 triangles forming the watertight cube
        tris = [
            # Bottom
            (0, 2, 1), (0, 3, 2),
            # Top
            (4, 5, 6), (4, 6, 7),
            # Sides
            (0, 1, 5), (0, 5, 4),
            (1, 2, 6), (1, 6, 5),
            (2, 3, 7), (2, 7, 6),
            (3, 0, 4), (3, 4, 7),
        ]
        obstacles.append((verts, tris))

    return obstacles


# -----------------------------------------------------------------------------
# Manifest & Audit Metrics
# -----------------------------------------------------------------------------

def audit_utility_metrics(
    utilities: Sequence[UtilityItem],
    mesh_layers: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audits and produces metrics for utilities manifest and verification."""
    pillar_hydrants = [u for u in utilities if u.category == "fire_hydrant_pillar"]
    underground_hydrants = [u for u in utilities if u.category == "fire_hydrant_underground"]
    street_cabinets = [u for u in utilities if u.category == "street_cabinet"]
    manholes = [u for u in utilities if u.category == "manhole_cover"]
    storm_drains = [u for u in utilities if u.category == "storm_drain"]

    osm_count = sum(1 for u in utilities if u.source == "osm")
    procedural_count = sum(1 for u in utilities if u.source == "procedural")

    operators: set[str] = set()
    for u in utilities:
        if u.operator:
            operators.add(u.operator)

    return {
        "counts": {
            "total_utilities": len(utilities),
            "pillar_hydrants": len(pillar_hydrants),
            "underground_hydrants": len(underground_hydrants),
            "street_cabinets": len(street_cabinets),
            "manhole_covers": len(manholes),
            "storm_drains": len(storm_drains),
            "osm_sourced": osm_count,
            "procedurally_synthesized": procedural_count,
        },
        "operators": sorted(list(operators)),
        "mesh": {
            "vertices": len(mesh_layers["vertices"]) if mesh_layers else 0,
            "triangles": len(mesh_layers["triangles"]) if mesh_layers else 0,
            "circular_manholes": mesh_layers.get("num_circular_manholes", 0) if mesh_layers else 0,
            "rectangular_hydrants": mesh_layers.get("num_rectangular_hydrants", 0) if mesh_layers else 0,
        },
        "utilities": [u.to_dict() for u in utilities],
    }


def save_utilities_manifest(
    utilities: Sequence[UtilityItem],
    output_path: str | Path,
    mesh_layers: dict[str, Any] | None = None,
) -> None:
    """Serializes the utilities manifest JSON."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    meta = audit_utility_metrics(utilities, mesh_layers)
    out_file.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

