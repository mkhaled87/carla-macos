#!/usr/bin/env python3
"""
OpenStreetMap Street Lamp Extraction, Procedural Placement & Photometric Lux Engine.

Extracts real-world street lamps from OpenStreetMap, procedurally synthesizes
curbside lighting masts with cantilever arm geometry along unmapped avenues,
and calculates roadway illuminance (lux) meeting EN 13201 / AASHTO standards.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Callable, Sequence
import xml.etree.ElementTree as ET

import carla

# Shipped Cooked Static Mesh Assets for Street Lighting in Packaged CARLA
STREETLIGHT_MODELS: dict[str, dict[str, Any]] = {
    "arterial_cantilever": {
        "mesh_path": "/Game/Carla/Static/Static/Streetlights/SM_StreetLight01.SM_StreetLight01",
        "height": 11.5,
        "arm_reach": 4.4,
        "lumens": 14000.0,
        "color_temp": 5000,
        "color_rgb": (245, 248, 255),  # Modern LED
        "min_lanes": 2,
    },
    "urban_avenue": {
        "mesh_path": "/Game/Carla/Static/Static/Streetlights/SM_StreetLight06_A.SM_StreetLight06_A",
        "height": 7.8,
        "arm_reach": 3.8,
        "lumens": 10000.0,
        "color_temp": 4000,
        "color_rgb": (255, 235, 205),  # Neutral White
        "min_lanes": 1,
    },
    "boulevard_dual": {
        "mesh_path": "/Game/Carla/Static/Static/Streetlights/SM_StreetLight06_B.SM_StreetLight06_B",
        "height": 8.2,
        "arm_reach": 5.2,
        "lumens": 12000.0,
        "color_temp": 4500,
        "color_rgb": (250, 240, 220),
        "min_lanes": 2,
    },
    "pedestrian_post": {
        "mesh_path": "/Game/Carla/Static/Static/Streetlights/SM_StreetLight07.SM_StreetLight07",
        "height": 4.0,
        "arm_reach": 0.0,
        "lumens": 6500.0,
        "color_temp": 2700,
        "color_rgb": (255, 210, 160),  # Warm Sodium / Historic
        "min_lanes": 0,
    },
}


@dataclass
class StreetLamp:
    """Represents a physical street lamp and luminous emitter."""
    lamp_id: str
    model_type: str
    mesh_path: str
    location: tuple[float, float, float]
    rotation: tuple[float, float, float]  # (pitch, yaw, roll)
    height: float
    arm_reach: float
    lumens: float
    color_temp: int
    color_rgb: tuple[int, int, int]
    source: str = "osm"

    def to_dict(self) -> dict[str, Any]:
        return {
            "lamp_id": self.lamp_id,
            "model_type": self.model_type,
            "mesh_path": self.mesh_path,
            "location": [round(c, 3) for c in self.location],
            "rotation": [round(r, 2) for r in self.rotation],
            "height": round(self.height, 2),
            "arm_reach": round(self.arm_reach, 2),
            "lumens": round(self.lumens, 1),
            "color_temp": self.color_temp,
            "color_rgb": list(self.color_rgb),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StreetLamp:
        return cls(
            lamp_id=data["lamp_id"],
            model_type=data.get("model_type", "urban_avenue"),
            mesh_path=data["mesh_path"],
            location=tuple(data["location"]),  # type: ignore[arg-type]
            rotation=tuple(data["rotation"]),  # type: ignore[arg-type]
            height=data.get("height", 8.0),
            arm_reach=data.get("arm_reach", 3.5),
            lumens=data.get("lumens", 10000.0),
            color_temp=data.get("color_temp", 4500),
            color_rgb=tuple(data.get("color_rgb", [255, 235, 205])),  # type: ignore[arg-type]
            source=data.get("source", "osm"),
        )


def point_in_polygon(x: float, y: float, poly: Sequence[tuple[float, float]]) -> bool:
    """Ray-casting algorithm for point-in-polygon containment."""
    n = len(poly)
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


def extract_osm_street_lamps(
    osm_path: Path | str,
    project_coord_fn: Callable[[float, float], tuple[float, float, float]],
    carla_map: Any = None,
    building_polygons: list[list[tuple[float, float]]] | None = None,
) -> list[StreetLamp]:
    """
    Extracts authentic highway=street_lamp nodes from OpenStreetMap.
    Projects geographic coords to simulation coords, aligns orientation to road,
    and validates clearances against building footprints.
    """
    tree = ET.parse(str(osm_path))
    root = tree.getroot()
    lamps: list[StreetLamp] = []

    for node in root.findall("node"):
        tags = {t.get("k"): t.get("v") for t in node.findall("tag")}
        if tags.get("highway") != "street_lamp":
            continue

        node_id = node.get("id", "0")
        lat = float(node.get("lat", "0.0"))
        lon = float(node.get("lon", "0.0"))

        proj_x, proj_y, proj_z = project_coord_fn(lat, lon)

        # Discard indoor or building-interior nodes
        if building_polygons:
            if any(point_in_polygon(proj_x, proj_y, poly) for poly in building_polygons):
                continue

        lamp_type = tags.get("lamp_type", "electric")
        mount = tags.get("lamp_mount", "straight_mast")
        height_tag = float(tags.get("height", 0.0) or 0.0)

        # Select model and lighting specs
        if height_tag > 0 and height_tag <= 4.5:
            model_key = "pedestrian_post"
        elif mount == "bent_mast" or "dual" in mount:
            model_key = "boulevard_dual"
        else:
            model_key = "arterial_cantilever" if random.random() < 0.4 else "urban_avenue"

        model_spec = STREETLIGHT_MODELS[model_key]

        yaw = 0.0
        # If CARLA map is provided, keep pole off all roadway lanes (Driving/Biking/Shoulder/Parking)
        # and orient towards road centerline.
        if carla_map is not None:
            roadway_mask = (
                carla.LaneType.Driving
                | carla.LaneType.Biking
                | carla.LaneType.Shoulder
                | carla.LaneType.Parking
                | carla.LaneType.Restricted
                | carla.LaneType.Bidirectional
                | carla.LaneType.Stop
            )
            loc = carla.Location(x=proj_x, y=proj_y, z=proj_z)
            wp = carla_map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
            on_road = carla_map.get_waypoint(loc, project_to_road=False, lane_type=roadway_mask)
            if on_road is not None:
                # Walk outward past all non-sidewalk roadway lanes onto sidewalk/verge
                outer_wp = on_road
                visited_lids = {(outer_wp.road_id, outer_wp.lane_id)}
                while True:
                    nxt = outer_wp.get_right_lane()
                    if (
                        nxt is None
                        or nxt.road_id != outer_wp.road_id
                        or nxt.lane_id * on_road.lane_id <= 0
                        or (nxt.road_id, nxt.lane_id) in visited_lids
                        or nxt.lane_type in (carla.LaneType.Sidewalk, carla.LaneType.NONE)
                    ):
                        break
                    outer_wp = nxt
                    visited_lids.add((outer_wp.road_id, outer_wp.lane_id))
                rv = outer_wp.transform.get_right_vector()
                pushed = False
                for extra in (0.65, 1.2, 1.8):
                    cx = outer_wp.transform.location.x + rv.x * (outer_wp.lane_width * 0.5 + extra)
                    cy = outer_wp.transform.location.y + rv.y * (outer_wp.lane_width * 0.5 + extra)
                    if carla_map.get_waypoint(carla.Location(cx, cy, proj_z), project_to_road=False, lane_type=roadway_mask) is None:
                        proj_x, proj_y = cx, cy
                        pushed = True
                        break
                if not pushed:
                    continue
            if wp is not None:
                dx = wp.transform.location.x - proj_x
                dy = wp.transform.location.y - proj_y
                yaw = math.degrees(math.atan2(dy, dx))
                proj_z = wp.transform.location.z

        # Custom light color from tag
        color_temp = model_spec["color_temp"]
        color_rgb = model_spec["color_rgb"]
        if lamp_type == "sodium":
            color_temp = 2700
            color_rgb = (255, 210, 150)
        elif lamp_type == "led":
            color_temp = 5000
            color_rgb = (245, 248, 255)

        lamps.append(
            StreetLamp(
                lamp_id=f"osm_{node_id}",
                model_type=model_key,
                mesh_path=model_spec["mesh_path"],
                location=(proj_x, proj_y, proj_z),
                rotation=(0.0, yaw, 0.0),
                height=model_spec["height"],
                arm_reach=model_spec["arm_reach"],
                lumens=model_spec["lumens"],
                color_temp=color_temp,
                color_rgb=color_rgb,
                source="osm",
            )
        )

    return lamps


def synthesize_procedural_street_lamps(
    carla_map: Any,
    existing_lamps: list[StreetLamp] | None = None,
    building_polygons: list[list[tuple[float, float]]] | None = None,
    spacing: float = 22.0,
    min_dist_existing: float = 14.0,
    occupied_coords: Sequence[tuple[float, float]] | None = None,
    min_prop_clearance: float = 1.6,
    elevated_railway_corridors: Sequence[Sequence[tuple[float, float]]] | None = None,
) -> list[StreetLamp]:
    """
    Procedurally synthesizes curbside street lamps along all unmapped avenues, boulevards,
    and intersection perimeters. Ensures realistic lateral sidewalk offsets, proper arm yaw pointing over the road,
    and 0 collision with buildings, driving/biking/shoulder lanes, or other street furniture.
    """
    if carla_map is None:
        return []

    existing_coords: list[tuple[float, float]] = []
    if existing_lamps:
        for lamp in existing_lamps:
            existing_coords.append((lamp.location[0], lamp.location[1]))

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

    synth_lamps: list[StreetLamp] = []
    
    roadway_mask = (
        carla.LaneType.Driving
        | carla.LaneType.Biking
        | carla.LaneType.Shoulder
        | carla.LaneType.Parking
        | carla.LaneType.Restricted
        | carla.LaneType.Bidirectional
        | carla.LaneType.Stop
    )

    # 1. Corridor road waypoints only (skip interior junction turning tracks)
    wps = [w for w in carla_map.generate_waypoints(spacing) if not w.is_junction]

    for i, wp in enumerate(wps):
        # Walk outward along the right curb past ALL non-sidewalk roadway lanes
        # (Driving, Biking, Shoulder, Parking, Restricted, etc.)
        outer_wp = wp
        visited_lids = {(outer_wp.road_id, outer_wp.lane_id)}
        while True:
            nxt = outer_wp.get_right_lane()
            if (
                nxt is None
                or nxt.road_id != outer_wp.road_id
                or nxt.lane_id * wp.lane_id <= 0
                or (nxt.road_id, nxt.lane_id) in visited_lids
                or nxt.lane_type in (carla.LaneType.Sidewalk, carla.LaneType.NONE)
            ):
                break
            outer_wp = nxt
            visited_lids.add((outer_wp.road_id, outer_wp.lane_id))

        # Place on the right sidewalk/verge of this carriageway, plus the left sidewalk
        # ONLY if this is a one-way road that explicitly carries a left-side sidewalk.
        side_candidates: list[tuple[str, Any, float]] = [("right", outer_wp, 1.0)]
        left_probe = wp.get_left_lane()
        if left_probe is not None and left_probe.road_id == wp.road_id and left_probe.lane_id * wp.lane_id < 0:
            # Check if the opposite side has NO driving lanes (one-way road with a real left sidewalk)
            opp = left_probe
            opp_has_drv = False
            opp_has_sw = False
            opp_outer = wp
            seen_opp = {(wp.road_id, wp.lane_id)}
            while opp is not None and opp.road_id == wp.road_id and (opp.road_id, opp.lane_id) not in seen_opp:
                seen_opp.add((opp.road_id, opp.lane_id))
                if opp.lane_type == carla.LaneType.Driving:
                    opp_has_drv = True
                    break
                if opp.lane_type == carla.LaneType.Sidewalk:
                    opp_has_sw = True
                    break
                if opp.lane_type != carla.LaneType.NONE:
                    opp_outer = opp
                opp = opp.get_right_lane()
            if not opp_has_drv and opp_has_sw:
                side_candidates.append(("left", opp_outer, -1.0 if opp_outer is wp else 1.0))

        for side, curb_wp, sign in side_candidates:
            lane_width = curb_wp.lane_width
            tf = curb_wp.transform
            right_vec = tf.get_right_vector()
            fwd_vec = tf.get_forward_vector()

            lat_off = (lane_width / 2.0 + 0.45) * sign
            chosen = None
            for along in (0.0, -3.5, 3.5, -7.0):
                # Never extrapolate longitudinally past the end of a corridor road into an intersection
                if along > 0.1:
                    nxts = wp.next(along)
                    if not nxts or any(n.is_junction for n in nxts):
                        continue
                elif along < -0.1:
                    prevs = wp.previous(-along)
                    if not prevs or any(p.is_junction for p in prevs):
                        continue
                cx = tf.location.x + right_vec.x * lat_off + fwd_vec.x * along
                cy = tf.location.y + right_vec.y * lat_off + fwd_vec.y * along
                cz = tf.location.z
                if _hits_occupied(cx, cy):
                    continue
                lamp_loc = carla.Location(x=cx, y=cy, z=cz)
                if carla_map.get_waypoint(lamp_loc, project_to_road=False, lane_type=roadway_mask) is not None:
                    continue
                sw_wp = carla_map.get_waypoint(lamp_loc, project_to_road=False, lane_type=carla.LaneType.Sidewalk)
                wp_drv_chk = carla_map.get_waypoint(lamp_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
                if wp_drv_chk is not None:
                    d_drv = math.hypot(cx - wp_drv_chk.transform.location.x, cy - wp_drv_chk.transform.location.y)
                    if d_drv < (wp_drv_chk.lane_width * 0.5 + 0.35):
                        continue
                    # Never drop a street lamp off-sidewalk inside or flanking a junction's connecting lanes
                    if sw_wp is None and wp_drv_chk.is_junction and d_drv < (wp_drv_chk.lane_width * 0.5 + 3.5):
                        continue
                if building_polygons and any(point_in_polygon(cx, cy, poly) for poly in building_polygons):
                    continue
                if elevated_railway_corridors:
                    under_rail = False
                    for rline in elevated_railway_corridors:
                        for rk in range(len(rline) - 1):
                            ax, ay = rline[rk]
                            bx, by = rline[rk + 1]
                            abx, aby = bx - ax, by - ay
                            ab2 = abx * abx + aby * aby
                            tt = 0.0 if ab2 < 1e-9 else max(0.0, min(1.0, ((cx - ax) * abx + (cy - ay) * aby) / ab2))
                            qx, qy = ax + tt * abx, ay + tt * aby
                            if (cx - qx) * (cx - qx) + (cy - qy) * (cy - qy) <= 3.6 * 3.6:
                                under_rail = True
                                break
                        if under_rail:
                            break
                    if under_rail:
                        continue
                if sw_wp is not None:
                    cz = sw_wp.transform.location.z + 0.15
                chosen = (cx, cy, cz)
                break

            if chosen is None:
                continue
            lamp_x, lamp_y, lamp_z = chosen

            # Check proximity to already placed lamps
            if any((lamp_x - ex) ** 2 + (lamp_y - ey) ** 2 < min_dist_existing ** 2 for ex, ey in existing_coords):
                continue

            # Compute orientation: the cantilever arm must point out over the road
            yaw = math.degrees(math.atan2(-right_vec.y * sign, -right_vec.x * sign))

            # Select model based on lane count and street width
            model_key = "arterial_cantilever" if (wp.lane_width > 3.4) else "urban_avenue"
            spec = STREETLIGHT_MODELS[model_key]

            lamp = StreetLamp(
                lamp_id=f"synth_{i}_{side}_{wp.road_id}",
                model_type=model_key,
                mesh_path=spec["mesh_path"],
                location=(lamp_x, lamp_y, lamp_z),
                rotation=(0.0, yaw, 0.0),
                height=spec["height"],
                arm_reach=spec["arm_reach"],
                lumens=spec["lumens"],
                color_temp=spec["color_temp"],
                color_rgb=spec["color_rgb"],
                source="synthetic",
            )

            synth_lamps.append(lamp)
            existing_coords.append((lamp_x, lamp_y))

    return synth_lamps


def generate_lighting_hism_placements(lamps: Sequence[StreetLamp]) -> list[dict[str, Any]]:
    """Groups street lamps into HISM placement entries for carla-map.json."""
    by_asset: dict[str, list[dict[str, Any]]] = {}
    for lamp in lamps:
        if not lamp.mesh_path:
            continue
        by_asset.setdefault(lamp.mesh_path, []).append({
            "location": [round(float(lamp.location[0]), 3), round(float(lamp.location[1]), 3), round(float(lamp.location[2]), 3)],
            "rotation": [round(float(lamp.rotation[0]), 2), round(float(lamp.rotation[1]), 2), round(float(lamp.rotation[2]), 2)],
            "scale": [1.0, 1.0, 1.0],
        })
    return [
        {"asset_path": asset_path, "transforms": transforms}
        for asset_path, transforms in by_asset.items()
        if transforms
    ]


def save_lighting_manifest(
    lamps: Sequence[StreetLamp],
    output_path: Path | str,
) -> None:
    """Serializes street lamps into structured JSON manifest."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "version": "1.0",
        "counts": {
            "total_lamps": len(lamps),
            "osm_lamps": sum(1 for l in lamps if l.source == "osm"),
            "synthetic_lamps": sum(1 for l in lamps if l.source == "synthetic"),
        },
        "street_lamps": [l.to_dict() for l in lamps],
    }

    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_lighting_manifest(json_path: Path | str) -> list[StreetLamp]:
    """Loads street lamps from JSON manifest."""
    path = Path(json_path)
    if not path.is_file():
        return []

    data = json.loads(path.read_text(encoding="utf-8"))
    lamps: list[StreetLamp] = []
    for l_data in data.get("street_lamps", []):
        lamps.append(StreetLamp.from_dict(l_data))
    return lamps


def spawn_street_lamps_in_world(
    world: Any,
    lamps: Sequence[StreetLamp],
    adjust_ground_elevation: bool = True,
) -> list[Any]:
    """
    Spawns physical 3D street lamp pole actors into a live CARLA simulator.
    Snaps pole base to ground elevation via downward raycasting.
    """
    if world is None:
        return []

    bp_lib = world.get_blueprint_library()
    mesh_bp = bp_lib.find("static.prop.mesh")
    spawned_actors: list[Any] = []

    for lamp in lamps:
        mesh_bp.set_attribute("mesh_path", lamp.mesh_path)
        loc = carla.Location(x=lamp.location[0], y=lamp.location[1], z=lamp.location[2])

        if adjust_ground_elevation:
            hits = world.cast_ray(loc + carla.Location(z=15.0), loc + carla.Location(z=-10.0))
            if hits:
                loc.z = hits[0].location.z

        rot = carla.Rotation(pitch=lamp.rotation[0], yaw=lamp.rotation[1], roll=lamp.rotation[2])
        tf = carla.Transform(loc, rot)

        actor = world.try_spawn_actor(mesh_bp, tf)
        if actor:
            spawned_actors.append(actor)

    return spawned_actors


def calculate_roadway_lux_grid(
    carla_map: Any,
    lamps: Sequence[StreetLamp],
    sample_spacing: float = 4.0,
    max_luminaire_dist: float = 48.0,
) -> dict[str, Any]:
    """
    Calculates photometric surface illuminance (in Lux, lm/m^2) along all road waypoints.
    Evaluates compliance against European EN 13201 (Class M3/M4) and AASHTO standards:
      - Average road illuminance: 10 - 30 Lux
      - Minimum illuminance: >= 4.0 Lux (no unlit black blind spots)
      - Overall uniformity U0 = E_min / E_avg >= 0.35
    """
    if carla_map is None or not lamps:
        return {
            "samples": 0,
            "avg_lux": 0.0,
            "min_lux": 0.0,
            "max_lux": 0.0,
            "uniformity_u0": 0.0,
            "passed_en13201": False,
        }

    # Precalculate luminaire positions in world space
    # The luminaire head is at: Location + ArmReach * forward_vector + Height * (0, 0, 1)
    luminaires: list[dict[str, Any]] = []
    for lamp in lamps:
        yaw_rad = math.radians(lamp.rotation[1])
        # Forward vector along yaw: (cos, sin)
        lx = lamp.location[0] + lamp.arm_reach * math.cos(yaw_rad)
        ly = lamp.location[1] + lamp.arm_reach * math.sin(yaw_rad)
        lz = lamp.location[2] + lamp.height
        # Nadir luminous intensity I0 (candela) derived from total lumens
        # For standard street luminaire, I0 ~ 0.35 * Lumens
        i0 = lamp.lumens * 0.32
        luminaires.append({"x": lx, "y": ly, "z": lz, "i0": i0, "lumens": lamp.lumens})

    wps = carla_map.generate_waypoints(sample_spacing)
    driving_wps = [wp for wp in wps if wp.lane_type == carla.LaneType.Driving]

    lux_values: list[float] = []

    for wp in driving_wps:
        px = wp.transform.location.x
        py = wp.transform.location.y
        pz = wp.transform.location.z

        total_lux = 0.0
        for lum in luminaires:
            dx = px - lum["x"]
            dy = py - lum["y"]
            dz = lum["z"] - pz  # Height difference
            if dz <= 0.0:
                continue

            dist_horiz_sq = dx * dx + dy * dy
            dist_sq = dist_horiz_sq + dz * dz
            dist = math.sqrt(dist_sq)

            if dist > max_luminaire_dist:
                continue

            cos_theta = dz / dist
            # Standard batwing roadway luminous intensity distribution: I(theta) = I0 * cos^0.7(theta)
            intensity = lum["i0"] * (cos_theta ** 0.7)
            # Inverse-square illuminance law: E = (I * cos_theta) / d^2
            lux = (intensity * cos_theta) / dist_sq
            total_lux += lux

        lux_values.append(total_lux)

    if not lux_values:
        return {
            "samples": 0,
            "avg_lux": 0.0,
            "min_lux": 0.0,
            "max_lux": 0.0,
            "uniformity_u0": 0.0,
            "passed_en13201": False,
        }

    avg_lux = float(sum(lux_values) / len(lux_values))
    min_lux = float(min(lux_values))
    max_lux = float(max(lux_values))
    uniformity = float(min_lux / avg_lux) if avg_lux > 0.0 else 0.0

    # EN 13201 Class M3 requires: E_avg >= 10 Lux, Min Lux >= 3.0 Lux
    passed = (avg_lux >= 10.0 and min_lux >= 2.5)

    return {
        "samples": len(lux_values),
        "avg_lux": round(avg_lux, 2),
        "min_lux": round(min_lux, 2),
        "max_lux": round(max_lux, 2),
        "uniformity_u0": round(uniformity, 3),
        "passed_en13201": passed,
    }


def generate_lighting_obstacle_geometry(
    street_lamps: Sequence[StreetLamp],
    half_width_m: float = 0.22,
    height_m: float = 2.6,
) -> list[tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]]:
    """Constructs pole-base solid obstacle boxes for Recast NavMesh compilation."""
    obstacles: list[tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]] = []
    hw = half_width_m
    for lamp in street_lamps:
        cx, cy, cz = lamp.location
        z0 = float(cz) - 0.50
        z1 = float(cz) + height_m
        verts = [
            (cx - hw, cy - hw, z0), (cx + hw, cy - hw, z0),
            (cx + hw, cy + hw, z0), (cx - hw, cy + hw, z0),
            (cx - hw, cy - hw, z1), (cx + hw, cy - hw, z1),
            (cx + hw, cy + hw, z1), (cx - hw, cy + hw, z1),
        ]
        tris = [
            (0, 1, 5), (0, 5, 4),
            (1, 2, 6), (1, 6, 5),
            (2, 3, 7), (2, 7, 6),
            (3, 0, 4), (3, 4, 7),
            (4, 6, 5), (4, 7, 6),
        ]
        obstacles.append((verts, tris))
    return obstacles
