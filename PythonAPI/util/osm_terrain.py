#!/usr/bin/env python3
"""
OpenStreetMap (OSM) Urban Terrain, Landuse Ground & Sub-Base Generator for CARLA Map Maker.

Parses OSM polygons and multipolygon relations for:
  - Green spaces, parks, lawns, flowerbeds (landuse=grass, leisure=park, natural=wood)
  - Water basins, canals, fountains (natural=water, waterway=*, amenity=fountain)
  - Urban pedestrian plazas, squares, traffic islands (highway=pedestrian, place=square)
  - Sub-base ground plane spanning the entire map bounding box

Triangulates 2D polygons with support for inner holes, downward perimeter foundation
skirts (preventing light leaks and edge abysses), seamless UV coordinates, and ground-truth
CityObjectLabel semantic tags.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Sequence
import xml.etree.ElementTree as ET

import numpy as np

try:
    import matplotlib.tri as mtri
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    import carla  # type: ignore
except ImportError:
    carla = None  # type: ignore

try:
    from Util.MapBuilder.osm_buildings import triangulate_polygon_2d
except ImportError:
    from osm_buildings import triangulate_polygon_2d


# =============================================================================
# Category Definitions & Material Mappings
# =============================================================================

TERRAIN_CATEGORIES = {
    "grass": {
        "material_preset": "grass",
        "semantic_label": "Vegetation",
        "default_z_offset": -0.02,
        "skirt_depth": 0.6,
        "uv_scale": 8.0,
    },
    "water": {
        "material_preset": "water",
        "semantic_label": "Water",
        "default_z_offset": -0.15,
        "skirt_depth": 0.5,
        "uv_scale": 10.0,
    },
    "plaza": {
        "material_preset": "sidewalk_tiles",
        "semantic_label": "Ground",
        "default_z_offset": 0.012,
        "skirt_depth": 0.35,
        "uv_scale": 4.5,
    },
    "walkways": {
        "material_preset": "sidewalk_tiles",
        "semantic_label": "Sidewalks",
        "default_z_offset": 0.025,
        "skirt_depth": 0.15,
        "uv_scale": 2.5,
    },
    "unpaved_walkways": {
        "material_preset": "gravel",
        "semantic_label": "Sidewalks",
        "default_z_offset": 0.020,
        "skirt_depth": 0.15,
        "uv_scale": 2.8,
    },
    "subbase": {
        "material_preset": "dirt",
        "semantic_label": "Terrain",
        "default_z_offset": -0.10,
        "skirt_depth": 1.0,
        "uv_scale": 12.0,
    },
}


def classify_terrain_tags(tags: dict[str, str]) -> str | None:
    """Classifies an OSM feature's tags into a terrain category (grass, water, plaza), or None."""
    # 1. Water features
    if tags.get("natural") in ("water", "wetland"):
        return "water"
    if "waterway" in tags or tags.get("water") in ("lake", "pond", "basin", "fountain"):
        return "water"
    if tags.get("amenity") == "fountain":
        return "water"

    # 2. Vegetation / Grass / Parks
    if tags.get("landuse") in ("grass", "flowerbed", "meadow", "forest", "village_green", "recreation_ground"):
        return "grass"
    if tags.get("leisure") in ("park", "garden", "pitch", "playground"):
        return "grass"
    if tags.get("natural") in ("wood", "grassland", "scrub", "tree_row"):
        return "grass"

    # 3. Plazas / Pedestrian Squares / Paved urban grounds
    if tags.get("place") == "square":
        return "plaza"
    if tags.get("highway") in ("pedestrian", "footway") and tags.get("area") == "yes":
        return "plaza"
    if tags.get("landuse") in ("traffic_island", "commercial", "retail", "plaza"):
        return "plaza"
    if tags.get("amenity") in ("parking", "marketplace"):
        return "plaza"

    return None


# =============================================================================
# OSM Terrain Polygon Extraction
# =============================================================================

class TerrainPolygon:
    """Represents a classified 2D terrain polygon with outer perimeter and optional inner holes."""

    def __init__(
        self,
        osm_id: str,
        category: str,
        tags: dict[str, str],
        outer_nodes: list[tuple[float, float]],
        inner_holes: list[list[tuple[float, float]]] | None = None,
    ):
        self.osm_id = osm_id
        self.category = category
        self.tags = tags
        self.outer_nodes = outer_nodes  # list of (lat, lon)
        self.inner_holes = inner_holes or []  # list of lists of (lat, lon)


def assemble_way_rings(
    member_way_ids: list[str],
    ways_dict: dict[str, list[str]],
    nodes_dict: dict[str, tuple[float, float]],
) -> list[list[tuple[float, float]]]:
    """Assembles unordered way member references into continuous closed coordinate loops."""
    segments = [
        [nodes_dict[ref] for ref in ways_dict[wid] if ref in nodes_dict]
        for wid in member_way_ids
        if wid in ways_dict and len(ways_dict[wid]) >= 2
    ]
    segments = [s for s in segments if len(s) >= 2]

    rings: list[list[tuple[float, float]]] = []
    while segments:
        current = segments.pop(0)
        extended = True
        while extended and len(current) >= 2:
            if current[0] == current[-1]:
                break
            extended = False
            for i, seg in enumerate(segments):
                if seg[0] == current[-1]:
                    current.extend(seg[1:])
                    segments.pop(i)
                    extended = True
                    break
                elif seg[-1] == current[-1]:
                    current.extend(reversed(seg[:-1]))
                    segments.pop(i)
                    extended = True
                    break
                elif seg[-1] == current[0]:
                    current = seg[:-1] + current
                    segments.pop(i)
                    extended = True
                    break
                elif seg[0] == current[0]:
                    current = list(reversed(seg[1:])) + current
                    segments.pop(i)
                    extended = True
                    break

        if len(current) >= 4 and current[0] == current[-1]:
            current.pop()  # remove duplicate closing point
        if len(current) >= 3:
            rings.append(current)

    return rings


def extract_osm_terrain_polygons(osm_xml_or_path: str | Path) -> list[TerrainPolygon]:
    """Parses OSM XML and extracts all landuse, park, water, and plaza terrain polygons."""
    if isinstance(osm_xml_or_path, Path) or (
        isinstance(osm_xml_or_path, str) and not osm_xml_or_path.strip().startswith("<")
    ):
        root = ET.parse(str(osm_xml_or_path)).getroot()
    else:
        root = ET.fromstring(osm_xml_or_path)

    # 1. Collect all node coordinates: id -> (lat, lon)
    nodes: dict[str, tuple[float, float]] = {}
    for node in root.findall("node"):
        node_id = node.get("id")
        lat = node.get("lat")
        lon = node.get("lon")
        if node_id and lat and lon:
            nodes[node_id] = (float(lat), float(lon))

    # 2. Collect ways
    ways: dict[str, list[str]] = {}
    way_tags_dict: dict[str, dict[str, str]] = {}
    for way in root.findall("way"):
        wid = way.get("id")
        if not wid:
            continue
        nd_refs = [nd.get("ref", "") for nd in way.findall("nd") if nd.get("ref", "") in nodes]
        ways[wid] = nd_refs
        tags = {t.get("k", ""): t.get("v", "") for t in way.findall("tag")}
        way_tags_dict[wid] = tags

    terrain_polygons: list[TerrainPolygon] = []

    # 3. Collect multipolygon relations first
    handled_way_ids: set[str] = set()
    for rel in root.findall("relation"):
        tags = {t.get("k", ""): t.get("v", "") for t in rel.findall("tag")}
        cat = classify_terrain_tags(tags)
        if not cat:
            continue

        outers = [
            m.get("ref", "")
            for m in rel.findall("member")
            if m.get("type") == "way" and m.get("role") in ("outer", "")
        ]
        inners = [
            m.get("ref", "")
            for m in rel.findall("member")
            if m.get("type") == "way" and m.get("role") == "inner"
        ]

        outer_rings = assemble_way_rings(outers, ways, nodes)
        inner_rings = assemble_way_rings(inners, ways, nodes)

        for ring in outer_rings:
            terrain_polygons.append(TerrainPolygon(rel.get("id", ""), cat, tags, ring, inner_rings))

        handled_way_ids.update(outers)

    # 4. Collect standalone closed ways
    for wid, nd_refs in ways.items():
        if wid in handled_way_ids:
            continue
        if len(nd_refs) < 4 or nd_refs[0] != nd_refs[-1]:
            continue

        tags = way_tags_dict.get(wid, {})
        # Skip buildings here as they are handled by building extrusion
        if "building" in tags:
            continue

        cat = classify_terrain_tags(tags)
        if not cat:
            continue

        coords = [nodes[ref] for ref in nd_refs[:-1]]
        if len(coords) >= 3:
            terrain_polygons.append(TerrainPolygon(wid, cat, tags, coords))

    return terrain_polygons


# =============================================================================
# Pedestrian Walkway Ribbon Extraction & Extrusion (footway / pedestrian / path)
# =============================================================================

_UNPAVED_SURFACES = frozenset({
    "unpaved",
    "gravel",
    "fine_gravel",
    "compacted",
    "pebblestone",
    "dirt",
    "ground",
    "earth",
    "sand",
    "woodchips",
    "grass",
})


class PedestrianWalkway:
    """Represents a linear OSM pedestrian walkway (footway, pedestrian street, or park path)."""

    def __init__(
        self,
        osm_id: str,
        category: str,
        width_m: float,
        tags: dict[str, str],
        nodes: list[tuple[float, float]],
        is_closed: bool = False,
    ):
        self.osm_id = osm_id
        self.category = category  # "walkways" or "unpaved_walkways"
        self.width_m = width_m
        self.tags = tags
        self.nodes = nodes  # list of (lat, lon)
        self.is_closed = is_closed


def _parse_walkway_width(tags: dict[str, str], highway: str) -> float:
    raw = tags.get("width", "").strip().lower()
    if raw:
        m = re.match(r"^([\d.]+)\s*(cm|m)?$", raw)
        if m:
            try:
                val = float(m.group(1))
                if m.group(2) == "cm":
                    val /= 100.0
                if val > 0.2:
                    return max(1.2, min(12.0, val))
            except ValueError:
                pass
    if highway == "pedestrian":
        return 4.5
    if highway in ("footway", "steps"):
        return 2.6
    return 2.0


def extract_osm_pedestrian_walkways(osm_xml_or_path: str | Path) -> list[PedestrianWalkway]:
    """
    Extracts standalone linear pedestrian walkways (highway=footway/pedestrian/path/steps)
    from OSM XML. Excludes road-attached sidewalks (footway=sidewalk), crosswalks
    (footway=crossing), and closed area=yes plazas (handled by extract_osm_terrain_polygons).
    """
    if isinstance(osm_xml_or_path, Path) or (
        isinstance(osm_xml_or_path, str) and not osm_xml_or_path.strip().startswith("<")
    ):
        root = ET.parse(str(osm_xml_or_path)).getroot()
    else:
        root = ET.fromstring(osm_xml_or_path)

    nodes: dict[str, tuple[float, float]] = {}
    for node in root.findall("node"):
        nid = node.get("id")
        lat = node.get("lat")
        lon = node.get("lon")
        if nid and lat and lon:
            nodes[nid] = (float(lat), float(lon))

    walkways: list[PedestrianWalkway] = []
    for way in root.findall("way"):
        wid = way.get("id", "")
        tags = {t.get("k", ""): t.get("v", "") for t in way.findall("tag")}
        hw = tags.get("highway", "").strip().lower()
        if hw not in ("footway", "pedestrian", "path", "steps"):
            continue
        if "building" in tags or "building:part" in tags:
            continue
        # Skip synthesized road sidewalks and crossings (handled separately)
        fw_sub = tags.get("footway", "").strip().lower()
        if fw_sub in ("sidewalk", "crossing"):
            continue
        # Skip footbridges (rendered as 3D arched bridges by osm_bridges.py) and underground tunnels
        br_val = tags.get("bridge", "").strip().lower()
        if br_val and br_val not in ("no", "false"):
            continue
        tun_val = tags.get("tunnel", "").strip().lower()
        if tun_val in ("yes", "building_passage"):
            continue
        try:
            if int(float(tags.get("layer", "0"))) < 0:
                continue
        except ValueError:
            pass
        # Skip area=yes plazas (handled as polygons)
        if tags.get("area", "").strip().lower() == "yes":
            continue

        nd_refs = [nd.get("ref", "") for nd in way.findall("nd") if nd.get("ref", "") in nodes]
        if len(nd_refs) < 2:
            continue

        is_closed = len(nd_refs) >= 4 and nd_refs[0] == nd_refs[-1]
        coords = [nodes[ref] for ref in (nd_refs[:-1] if is_closed else nd_refs)]
        if len(coords) < 2:
            continue

        surface = tags.get("surface", "").strip().lower()
        cat = "unpaved_walkways" if surface in _UNPAVED_SURFACES else "walkways"
        width_m = _parse_walkway_width(tags, hw)
        walkways.append(PedestrianWalkway(wid, cat, width_m, tags, coords, is_closed=is_closed))

    return walkways


def extrude_walkway_ribbon(
    pts_2d: Sequence[tuple[float, float]],
    width_m: float = 2.6,
    base_z: float = 0.025,
    skirt_depth: float = 0.15,
    uv_scale: float = 2.5,
    is_closed: bool = False,
    elevation_fn: Callable[[float, float], float] | None = None,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    list[tuple[float, float, float]],
    list[tuple[float, float]],
]:
    """
    Extrudes a 2D polyline (open or closed loop) into a flat 3D pedestrian walkway ribbon
    with mitered corners (clamped against spikes), skyward UE CW top faces, and downward
    perimeter skirts.
    """
    # Deduplicate consecutive near-identical points
    clean: list[tuple[float, float]] = []
    for p in pts_2d:
        if not clean or math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1e-3:
            clean.append(p)
    if is_closed and len(clean) >= 3 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) <= 1e-3:
        clean.pop()

    n = len(clean)
    if n < 2 or (is_closed and n < 3):
        return [], [], [], []

    half_w = max(0.4, float(width_m) * 0.5)
    miter_limit = half_w * 2.0

    # Compute left/right offset points for each centerline vertex
    left_pts: list[tuple[float, float]] = []
    right_pts: list[tuple[float, float]] = []

    def _seg_left_normal(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        L = math.hypot(dx, dy)
        if L < 1e-6:
            return (0.0, 1.0)
        return (-dy / L, dx / L)

    for i in range(n):
        if is_closed:
            p_prev = clean[(i - 1) % n]
            p_curr = clean[i]
            p_next = clean[(i + 1) % n]
            n0 = _seg_left_normal(p_prev, p_curr)
            n1 = _seg_left_normal(p_curr, p_next)
            mx = n0[0] + n1[0]
            my = n0[1] + n1[1]
            mlen = math.hypot(mx, my)
            if mlen < 1e-4:
                nx, ny, offset = n0[0], n0[1], half_w
            else:
                nx, ny = mx / mlen, my / mlen
                cos_half = max(0.35, nx * n0[0] + ny * n0[1])
                offset = min(miter_limit, half_w / cos_half)
        elif i == 0:
            nx, ny = _seg_left_normal(clean[0], clean[1])
            offset = half_w
        elif i == n - 1:
            nx, ny = _seg_left_normal(clean[-2], clean[-1])
            offset = half_w
        else:
            n0 = _seg_left_normal(clean[i - 1], clean[i])
            n1 = _seg_left_normal(clean[i], clean[i + 1])
            mx = n0[0] + n1[0]
            my = n0[1] + n1[1]
            mlen = math.hypot(mx, my)
            if mlen < 1e-4:
                nx, ny, offset = n0[0], n0[1], half_w
            else:
                nx, ny = mx / mlen, my / mlen
                cos_half = max(0.35, nx * n0[0] + ny * n0[1])
                offset = min(miter_limit, half_w / cos_half)

        cx, cy = clean[i]
        left_pts.append((cx + nx * offset, cy + ny * offset))
        right_pts.append((cx - nx * offset, cy - ny * offset))

    vertices: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []

    def _emit_skyward_tri(i0: int, i1: int, i2: int) -> None:
        v0, v1, v2 = vertices[i0], vertices[i1], vertices[i2]
        cross = (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0])
        if cross > 0:
            triangles.append((i0, i2, i1))
        else:
            triangles.append((i0, i1, i2))

    # 1. Top walkway surface quads
    seg_count = n if is_closed else n - 1
    u_cum = 0.0
    v_width = (2.0 * half_w) / uv_scale

    for s in range(seg_count):
        i0 = s
        i1 = (s + 1) % n
        seg_len = math.hypot(clean[i1][0] - clean[i0][0], clean[i1][1] - clean[i0][1])
        if seg_len < 1e-4:
            continue

        u0 = u_cum / uv_scale
        u1 = (u_cum + seg_len) / uv_scale
        u_cum += seg_len

        l0, r0 = left_pts[i0], right_pts[i0]
        l1, r1 = left_pts[i1], right_pts[i1]
        z_l0 = (float(elevation_fn(l0[0], l0[1])) if elevation_fn is not None else 0.0) + base_z
        z_r0 = (float(elevation_fn(r0[0], r0[1])) if elevation_fn is not None else 0.0) + base_z
        z_r1 = (float(elevation_fn(r1[0], r1[1])) if elevation_fn is not None else 0.0) + base_z
        z_l1 = (float(elevation_fn(l1[0], l1[1])) if elevation_fn is not None else 0.0) + base_z

        vb = len(vertices)
        vertices.extend([
            (l0[0], l0[1], z_l0),
            (r0[0], r0[1], z_r0),
            (r1[0], r1[1], z_r1),
            (l1[0], l1[1], z_l1),
        ])
        normals.extend([(0.0, 0.0, 1.0)] * 4)
        uvs.extend([(u0, 0.0), (u0, v_width), (u1, v_width), (u1, 0.0)])

        _emit_skyward_tri(vb, vb + 1, vb + 2)
        _emit_skyward_tri(vb, vb + 2, vb + 3)

        # 2. Left & right downward edge skirts
        if skirt_depth > 0.01:
            # Left edge skirt: l1 -> l0 so outward normal points left
            for (p_a, z_a), (p_b, z_b) in (((l1, z_l1), (l0, z_l0)), ((r0, z_r0), (r1, z_r1))):
                edx = p_b[0] - p_a[0]
                edy = p_b[1] - p_a[1]
                elen = math.hypot(edx, edy)
                if elen < 1e-4:
                    continue
                enx = edy / elen
                eny = -edx / elen
                vs = len(vertices)
                vertices.extend([
                    (p_a[0], p_a[1], z_a),
                    (p_b[0], p_b[1], z_b),
                    (p_b[0], p_b[1], z_b - skirt_depth),
                    (p_a[0], p_a[1], z_a - skirt_depth),
                ])
                normals.extend([(enx, eny, 0.0)] * 4)
                uvs.extend([(u0, 0.0), (u1, 0.0), (u1, skirt_depth / uv_scale), (u0, skirt_depth / uv_scale)])
                triangles.append((vs, vs + 1, vs + 2))
                triangles.append((vs, vs + 2, vs + 3))

    return vertices, triangles, normals, uvs


# =============================================================================
# Road-Corridor Carving for Landuse Polygons (Grass / Parks / Plazas)
# =============================================================================

def _build_road_corridor_grid_for_terrain(
    carla_map: Any,
    cell_size: float = 25.0,
) -> dict[tuple[int, int], list[tuple[bool, bool, tuple[float, float, float, float], list[tuple[float, float]]]]]:
    """
    Samples ALL OpenDRIVE road corridor lanes (Driving, Biking, Shoulder, Parking,
    Sidewalk, Border, Median, Bidirectional) into 4-corner quads indexed by a 2D spatial grid.
    Each entry is `(is_sidewalk, is_junction, bbox, quad)`.
    """
    from collections import defaultdict

    grid: dict[tuple[int, int], list[tuple[bool, bool, tuple[float, float, float, float], list[tuple[float, float]]]]] = defaultdict(list)
    if carla_map is None:
        return grid

    try:
        wps = carla_map.generate_waypoints(2.0)
    except Exception:
        return grid

    by_lane: dict[tuple[int, int], list[Any]] = defaultdict(list)
    lane_meta: dict[tuple[int, int], tuple[bool, bool]] = {}

    def _lane_info(w: Any) -> tuple[bool, bool] | None:
        lt = getattr(w, "lane_type", None)
        if lt is None:
            return None
        name = str(lt).split(".")[-1].lower()
        if name not in (
            "driving", "sidewalk", "shoulder", "parking",
            "biking", "border", "stop", "median", "bidirectional",
        ):
            return None
        if float(getattr(w, "lane_width", 0.0)) <= 0.05:
            return None
        return (name == "sidewalk", bool(getattr(w, "is_junction", False)))

    for wp in wps:
        rid = int(wp.road_id)
        visited: set[int] = set()
        queue = [wp]
        while queue:
            cur = queue.pop()
            if cur is None:
                continue
            try:
                c_rid = int(cur.road_id)
                c_lid = int(cur.lane_id)
            except Exception:
                continue
            if c_rid != rid or c_lid in visited:
                continue
            visited.add(c_lid)
            info = _lane_info(cur)
            if info is None:
                continue
            key = (rid, c_lid)
            by_lane[key].append(cur)
            if key not in lane_meta:
                lane_meta[key] = info
            for nav_name in ("get_left_lane", "get_right_lane"):
                nav = getattr(cur, nav_name, None)
                if nav is None:
                    continue
                try:
                    nxt = nav()
                except Exception:
                    nxt = None
                if nxt is not None and int(nxt.road_id) == rid and int(nxt.lane_id) not in visited:
                    queue.append(nxt)

    for (rid, lid), lane_wps in by_lane.items():
        lane_wps.sort(key=lambda w: w.s)
        dedup: list[Any] = []
        for w in lane_wps:
            if not dedup or abs(float(w.s) - float(dedup[-1].s)) > 0.05:
                dedup.append(w)
        # March the final waypoint up to the exact physical end of the road (generate_waypoints(2.0)
        # stops up to 1.99 m before s = road_length, which otherwise leaves uncarved road tails!).
        if dedup:
            tail = dedup[-1]
            for step_m in (1.0, 0.5, 0.25):
                for _ in range(4):
                    try:
                        nxts = tail.next(step_m) if lid < 0 else tail.previous(step_m)
                    except Exception:
                        nxts = []
                    same = [nw for nw in nxts if int(nw.road_id) == rid and int(nw.lane_id) == lid and float(nw.s) > float(tail.s) + 0.05]
                    if not same:
                        break
                    tail = same[0]
                    dedup.append(tail)
        lane_wps = dedup
        n = len(lane_wps)
        if n == 0:
            continue
        is_sw, is_junc = lane_meta.get((rid, lid), (False, False))

        for i in range(n):
            w0 = lane_wps[i]
            loc0 = w0.transform.location
            yaw0 = math.radians(w0.transform.rotation.yaw)
            fx0, fy0 = math.cos(yaw0), math.sin(yaw0)
            px0, py0 = -fy0, fx0
            hw0 = 0.5 * float(w0.lane_width)

            if i + 1 < n and (lane_wps[i + 1].s - w0.s) <= 4.5:
                w1 = lane_wps[i + 1]
                loc1 = w1.transform.location
                yaw1 = math.radians(w1.transform.rotation.yaw)
                fx1, fy1 = math.cos(yaw1), math.sin(yaw1)
                px1, py1 = -fy1, fx1
                hw1 = 0.5 * float(w1.lane_width)
                cdx, cdy = loc1.x - loc0.x, loc1.y - loc0.y
                if cdx * fx0 + cdy * fy0 < 0.0:
                    fx0, fy0 = -fx0, -fy0
                    px0, py0 = -px0, -py0
                if cdx * fx1 + cdy * fy1 < 0.0:
                    fx1, fy1 = -fx1, -fy1
                    px1, py1 = -px1, -py1
                ext0 = 0.35 if i == 0 else 0.10
                ext1 = 0.35 if i + 1 == n - 1 else 0.10
                p0x, p0y = loc0.x - ext0 * fx0, loc0.y - ext0 * fy0
                p1x, p1y = loc1.x + ext1 * fx1, loc1.y + ext1 * fy1
                quad = [
                    (p0x - hw0 * px0, p0y - hw0 * py0),
                    (p0x + hw0 * px0, p0y + hw0 * py0),
                    (p1x + hw1 * px1, p1y + hw1 * py1),
                    (p1x - hw1 * px1, p1y - hw1 * py1),
                ]
            elif n == 1:
                quad = [
                    (loc0.x - 1.2 * fx0 - hw0 * px0, loc0.y - 1.2 * fy0 - hw0 * py0),
                    (loc0.x - 1.2 * fx0 + hw0 * px0, loc0.y - 1.2 * fy0 + hw0 * py0),
                    (loc0.x + 1.2 * fx0 + hw0 * px0, loc0.y + 1.2 * fy0 + hw0 * py0),
                    (loc0.x + 1.2 * fx0 - hw0 * px0, loc0.y + 1.2 * fy0 - hw0 * py0),
                ]
            else:
                continue

            xs = [q[0] for q in quad]
            ys = [q[1] for q in quad]
            bb = (min(xs), min(ys), max(xs), max(ys))
            for gx in range(int(math.floor(bb[0] / cell_size)), int(math.floor(bb[2] / cell_size)) + 1):
                for gy in range(int(math.floor(bb[1] / cell_size)), int(math.floor(bb[3] / cell_size)) + 1):
                    grid[(gx, gy)].append((is_sw, is_junc, bb, quad))

    return grid


# Public alias for cross-module reuse (e.g. osm_satellite boolean road carving)
build_road_corridor_grid_for_terrain = _build_road_corridor_grid_for_terrain


def carve_and_triangulate_landuse_polygon(
    outer_pts: Sequence[tuple[float, float]],
    inner_holes: Sequence[Sequence[tuple[float, float]]] = (),
    road_grid: dict[tuple[int, int], list[Any]] | None = None,
    water_polys: Sequence[Sequence[tuple[float, float]]] = (),
    base_z: float = -0.02,
    skirt_depth: float = 0.40,
    uv_scale: float = 10.0,
    elevation_fn: Callable[[float, float], float] | None = None,
    cell_size: float = 25.0,
    road_margin_m: float = 0.55,
    sidewalk_margin_m: float = 0.02,
    steiner_step_m: float = 8.0,
    exclude_polys: Sequence[Sequence[tuple[float, float]]] = (),
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    list[tuple[float, float, float]],
    list[tuple[float, float]],
]:
    """
    Boolean-carves a landuse polygon (`grass` / `park` / `plaza`) against all OpenDRIVE
    road lanes, sidewalks, junction interiors, water polygons, and optional extra exclusion
    polygons (e.g. buildings or existing OSM terrain) so road lanes and sidewalks
    always have strict priority with zero overlap and zero Z-fighting.

    Uses crisp simplified contour boundaries + interior Steiner vertices draped over the
    3D elevation surface (`elevation_fn`) with downward perimeter skirts.
    """
    if len(outer_pts) < 3:
        return [], [], [], []

    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Missing required Python package 'opencv-python' (import 'cv2') needed for "
            "boolean road carving on grass/park/plaza terrain. Without it, green polygons "
            "cover roads and intersections. Install with: pip install opencv-python"
        ) from exc

    xs = [p[0] for p in outer_pts]
    ys = [p[1] for p in outer_pts]
    bx0, bx1, by0, by1 = min(xs), max(xs), min(ys), max(ys)
    pad = max(road_margin_m, 2.0) + 2.0
    span_x = (bx1 - bx0) + 2.0 * pad
    span_y = (by1 - by0) + 2.0 * pad

    res_m = 0.25
    W = int(math.ceil(span_x / res_m)) + 1
    H = int(math.ceil(span_y / res_m)) + 1
    if W * H > 4_000_000:
        res_m = math.sqrt((span_x * span_y) / 3_500_000.0)
        W = int(math.ceil(span_x / res_m)) + 1
        H = int(math.ceil(span_y / res_m)) + 1
    if W < 4 or H < 4:
        return [], [], [], []

    x0 = bx0 - pad
    y0 = by0 - pad

    def _to_px(pts: Sequence[tuple[float, float]]) -> np.ndarray:
        return np.array(
            [[int(round((px - x0) / res_m)), int(round((py - y0) / res_m))] for px, py in pts],
            dtype=np.int32,
        )

    mask_poly = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mask_poly, [_to_px(outer_pts)], 1)
    for h_pts in inner_holes:
        if len(h_pts) >= 3:
            cv2.fillPoly(mask_poly, [_to_px(h_pts)], 0)

    # Rasterize overlapping OpenDRIVE roads, sidewalks, and junction interiors
    mask_exclude = np.zeros((H, W), dtype=np.uint8)
    if road_grid:
        mask_drv = np.zeros((H, W), dtype=np.uint8)
        mask_sw = np.zeros((H, W), dtype=np.uint8)
        mask_junc = np.zeros((H, W), dtype=np.uint8)
        seen_q: set[int] = set()
        pad_q = 8.0
        for gx in range(int(math.floor((bx0 - pad_q) / cell_size)), int(math.floor((bx1 + pad_q) / cell_size)) + 1):
            for gy in range(int(math.floor((by0 - pad_q) / cell_size)), int(math.floor((by1 + pad_q) / cell_size)) + 1):
                for is_sw, is_junc, bb, quad in road_grid.get((gx, gy), ()):
                    qid = id(quad)
                    if qid in seen_q:
                        continue
                    seen_q.add(qid)
                    if bb[2] < bx0 - pad_q or bb[0] > bx1 + pad_q or bb[3] < by0 - pad_q or bb[1] > by1 + pad_q:
                        continue
                    q_arr = _to_px(quad)
                    if is_sw:
                        cv2.fillConvexPoly(mask_sw, q_arr, 1)
                    else:
                        cv2.fillConvexPoly(mask_drv, q_arr, 1)
                    if is_junc:
                        cv2.fillConvexPoly(mask_junc, q_arr, 1)

        if np.any(mask_drv):
            k_drv = max(1, int(round(road_margin_m / res_m)))
            dil_drv = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_drv + 1, 2 * k_drv + 1))
            mask_exclude |= cv2.dilate(mask_drv, dil_drv)
        if np.any(mask_sw):
            k_sw = max(0, int(round(sidewalk_margin_m / res_m)))
            if k_sw > 0:
                dil_sw = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_sw + 1, 2 * k_sw + 1))
                mask_exclude |= cv2.dilate(mask_sw, dil_sw)
            else:
                mask_exclude |= mask_sw
        if np.any(mask_junc):
            # Gently seal narrow interior wedges between crossing junction lanes without chewing into outer park corners
            k_jc = max(1, int(round(1.5 / res_m)))
            kern_jc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_jc + 1, 2 * k_jc + 1))
            mask_exclude |= cv2.morphologyEx(mask_junc, cv2.MORPH_CLOSE, kern_jc)

    # Also exclude water polygons so parks stop crisply at river edges (bbox-culled)
    for w_poly in water_polys:
        if len(w_poly) >= 3:
            wxs = [p[0] for p in w_poly]
            wys = [p[1] for p in w_poly]
            if max(wxs) < x0 or min(wxs) > bx1 + pad or max(wys) < y0 or min(wys) > by1 + pad:
                continue
            cv2.fillPoly(mask_exclude, [_to_px(w_poly)], 1)

    # Also exclude any additional polygons (e.g. buildings or existing OSM grass/plazas), bbox-culled
    for ex_poly in exclude_polys:
        if len(ex_poly) >= 3:
            exs = [p[0] for p in ex_poly]
            eys = [p[1] for p in ex_poly]
            if max(exs) < x0 or min(exs) > bx1 + pad or max(eys) < y0 or min(eys) > by1 + pad:
                continue
            cv2.fillPoly(mask_exclude, [_to_px(ex_poly)], 1)

    mask_clean = mask_poly & (1 - mask_exclude)
    if not np.any(mask_clean):
        return [], [], [], []

    # Remove tiny isolated slivers (< 1.5 m^2)
    contours, hierarchy = cv2.findContours(mask_clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [], [], [], []

    eps_px = max(0.5, 0.12 / res_m)
    clean_loops: list[list[tuple[float, float]]] = []
    # Re-render filtered clean mask so Steiner triangulation only fills surviving regions
    mask_final = np.zeros((H, W), dtype=np.uint8)
    for idx_c, cnt in enumerate(contours):
        area_m2 = cv2.contourArea(cnt) * (res_m * res_m)
        if area_m2 < 1.5:
            continue
        approx = cv2.approxPolyDP(cnt, eps_px, True)
        if len(approx) < 3:
            continue
        loop = [(x0 + float(pt[0][0]) * res_m, y0 + float(pt[0][1]) * res_m) for pt in approx]
        clean_loops.append(loop)
        is_hole = hierarchy is not None and hierarchy[0][idx_c][3] != -1
        cv2.fillPoly(mask_final, [approx], 0 if is_hole else 1)

    if not clean_loops or not np.any(mask_final):
        return [], [], [], []

    # Collect boundary vertices + interior 3D Steiner grid points strictly inside mask_final
    all_pts_2d: list[tuple[float, float]] = []
    for loop in clean_loops:
        all_pts_2d.extend(loop)

    if HAS_MATPLOTLIB:
        step_px = max(2, int(round(steiner_step_m / res_m)))
        # Only place interior Steiner points at least 1.5 m inside the clean boundary to avoid sliver tris
        k_er = max(1, int(round(1.5 / res_m)))
        eroded = cv2.erode(mask_final, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_er + 1, 2 * k_er + 1)))
        for gy in range(step_px, H - step_px, step_px):
            for gx in range(step_px, W - step_px, step_px):
                if eroded[gy, gx]:
                    all_pts_2d.append((x0 + gx * res_m, y0 + gy * res_m))

    vertices: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []

    def _eval_z(px: float, py: float) -> float:
        return (float(elevation_fn(px, py)) if elevation_fn is not None else 0.0) + base_z

    def _in_mask(px: float, py: float) -> bool:
        ix = int(round((px - x0) / res_m))
        iy = int(round((py - y0) / res_m))
        return 0 <= ix < W and 0 <= iy < H and bool(mask_final[iy, ix])

    tri_ok = False
    if HAS_MATPLOTLIB and len(all_pts_2d) >= 3:
        try:
            x_arr = np.array([p[0] for p in all_pts_2d], dtype=np.float64)
            y_arr = np.array([p[1] for p in all_pts_2d], dtype=np.float64)
            delaunay = mtri.Triangulation(x_arr, y_arr)

            for p in all_pts_2d:
                pz = _eval_z(p[0], p[1])
                vertices.append((p[0], p[1], pz))
                normals.append((0.0, 0.0, 1.0))
                uvs.append((p[0] / uv_scale, p[1] / uv_scale))

            for t in delaunay.triangles:
                i0, i1, i2 = int(t[0]), int(t[1]), int(t[2])
                p0, p1, p2 = all_pts_2d[i0], all_pts_2d[i1], all_pts_2d[i2]
                cx = (p0[0] + p1[0] + p2[0]) / 3.0
                cy = (p0[1] + p1[1] + p2[1]) / 3.0
                if not _in_mask(cx, cy):
                    continue
                # Verify all 3 edge midpoints also stay inside clean mask (prevents bridging across roads!)
                if not (
                    _in_mask(0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
                    and _in_mask(0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
                    and _in_mask(0.5 * (p2[0] + p0[0]), 0.5 * (p2[1] + p0[1]))
                ):
                    continue
                cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
                if abs(cross) < 1e-6:
                    continue
                if cross > 0:
                    triangles.append((i0, i2, i1))
                else:
                    triangles.append((i0, i1, i2))
            tri_ok = bool(triangles)
        except Exception:
            tri_ok = False
            vertices.clear()
            triangles.clear()
            normals.clear()
            uvs.clear()

    if not tri_ok:
        for loop in clean_loops:
            lv, lt, ln, luv = triangulate_terrain_polygon(
                loop, base_z=base_z, skirt_depth=0.0, uv_scale=uv_scale, elevation_fn=elevation_fn,
            )
            off = len(vertices)
            vertices.extend(lv)
            normals.extend(ln)
            uvs.extend(luv)
            for tri in lt:
                triangles.append((off + tri[0], off + tri[1], off + tri[2]))

    # Perimeter downward foundation skirts along every carved contour
    if skirt_depth > 0.01 and vertices:
        for loop in clean_loops:
            # Ensure CCW for outward normal
            area = sum(
                loop[i][0] * loop[(i + 1) % len(loop)][1] - loop[(i + 1) % len(loop)][0] * loop[i][1]
                for i in range(len(loop))
            )
            ring = list(reversed(loop)) if area < 0 else loop
            m = len(ring)
            u_cum = 0.0
            for i in range(m):
                p0 = ring[i]
                p1 = ring[(i + 1) % m]
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                seg_len = math.hypot(dx, dy)
                if seg_len < 1e-4:
                    continue
                nx, ny = dy / seg_len, -dx / seg_len
                z0 = _eval_z(p0[0], p0[1])
                z1 = _eval_z(p1[0], p1[1])
                vs = len(vertices)
                vertices.extend([
                    (p0[0], p0[1], z0),
                    (p1[0], p1[1], z1),
                    (p1[0], p1[1], z1 - skirt_depth),
                    (p0[0], p0[1], z0 - skirt_depth),
                ])
                normals.extend([(nx, ny, 0.0)] * 4)
                u0 = u_cum / uv_scale
                u1 = (u_cum + seg_len) / uv_scale
                u_cum += seg_len
                uvs.extend([(u0, 0.0), (u1, 0.0), (u1, skirt_depth / uv_scale), (u0, skirt_depth / uv_scale)])
                triangles.append((vs, vs + 1, vs + 2))
                triangles.append((vs, vs + 2, vs + 3))

    return vertices, triangles, normals, uvs


def _stage_terrain_texture(filename: str, textures_dir: Path | None) -> str | None:
    if textures_dir is None:
        return None
    here = Path(__file__).resolve().parent
    for cand in (
        here / "assets" / "facades" / filename,
        here.parent.parent / "Util" / "MapBuilder" / "assets" / "facades" / filename,
    ):
        if cand.exists():
            textures_dir.mkdir(parents=True, exist_ok=True)
            dst = textures_dir / filename
            shutil.copy2(cand, dst)
            return str(dst.resolve())
    return None


def synthesize_pedestrian_plazas_from_ways(
    ped_lines: Sequence[Sequence[tuple[float, float]]],
    road_grid: dict[tuple[int, int], list[Any]] | None = None,
    water_polys: Sequence[Sequence[tuple[float, float]]] = (),
    grass_polys: Sequence[Sequence[tuple[float, float]]] = (),
    base_z: float = 0.012,
    skirt_depth: float = 0.35,
    uv_scale: float = 4.5,
    elevation_fn: Callable[[float, float], float] | None = None,
    cell_size: float = 25.0,
    ped_names: Sequence[str] | None = None,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    list[tuple[float, float, float]],
    list[tuple[float, float]],
]:
    """
    Synthesizes realistic, 3D-draped stone pedestrian plazas (`OSM_Terrain_Plaza`) from
    OSM `highway=pedestrian` polyline networks (even when the OSM source omitted `area=yes`
    square polygons). Groups spatially connected pedestrian ways into local clusters,
    fills compact plaza squares framed by U-loops or parallel square sides (e.g. Pariser
    Platz, Bebelplatz, Nikolaikirchplatz), and strictly boolean-carves outside all
    OpenDRIVE roads, sidewalks, water, and park lawns.
    """
    if not ped_lines:
        return [], [], [], []
    try:
        import cv2  # type: ignore
    except ImportError:
        return [], [], [], []

    n_p = len(ped_lines)
    bboxes: list[tuple[float, float, float, float]] = []
    for line in ped_lines:
        xs = [p[0] for p in line]
        ys = [p[1] for p in line]
        bboxes.append((min(xs), min(ys), max(xs), max(ys)))

    parent = list(range(n_p))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n_p):
        b0 = bboxes[i]
        nm0 = (ped_names[i].strip().lower() if (ped_names and i < len(ped_names) and ped_names[i]) else "")
        for j in range(i + 1, n_p):
            b1 = bboxes[j]
            nm1 = (ped_names[j].strip().lower() if (ped_names and j < len(ped_names) and ped_names[j]) else "")
            # Merge nearby pedestrian ways (<=24m), or same-named square sides within 65m
            pad_m = 65.0 if (nm0 and nm0 == nm1) else 24.0
            if (
                b0[2] + pad_m >= b1[0]
                and b0[0] - pad_m <= b1[2]
                and b0[3] + pad_m >= b1[1]
                and b0[1] - pad_m <= b1[3]
            ):
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[ri] = rj

    clusters: dict[int, list[int]] = {}
    for i in range(n_p):
        clusters.setdefault(_find(i), []).append(i)

    out_v: list[tuple[float, float, float]] = []
    out_t: list[tuple[int, int, int]] = []
    out_n: list[tuple[float, float, float]] = []
    out_uv: list[tuple[float, float]] = []

    for idxs in clusters.values():
        c_lines = [ped_lines[i] for i in idxs if len(ped_lines[i]) >= 2]
        if not c_lines:
            continue
        bx0 = min(bboxes[i][0] for i in idxs)
        by0 = min(bboxes[i][1] for i in idxs)
        bx1 = max(bboxes[i][2] for i in idxs)
        by1 = max(bboxes[i][3] for i in idxs)
        pad = 16.0
        span_x = (bx1 - bx0) + 2.0 * pad
        span_y = (by1 - by0) + 2.0 * pad
        res_m = 0.35
        W = int(math.ceil(span_x / res_m)) + 1
        H = int(math.ceil(span_y / res_m)) + 1
        if W * H > 3_000_000:
            res_m = math.sqrt((span_x * span_y) / 2_600_000.0)
            W = int(math.ceil(span_x / res_m)) + 1
            H = int(math.ceil(span_y / res_m)) + 1
        if W < 6 or H < 6:
            continue
        x0 = bx0 - pad
        y0 = by0 - pad

        def _to_px(pts: Sequence[tuple[float, float]]) -> np.ndarray:
            return np.array(
                [[int(round((px - x0) / res_m)), int(round((py - y0) / res_m))] for px, py in pts],
                dtype=np.int32,
            )

        # 1. Rasterize pedestrian ways into a plaza apron
        mask_plaza = np.zeros((H, W), dtype=np.uint8)
        is_square_cluster = len(c_lines) >= 2 or (span_x > 35.0 and span_y > 35.0)
        # Fill compact urban squares framed by U-loops (Pariser Platz) or opposing square sides (Bebelplatz)
        any_square_filled = False
        sub_groups: dict[str, list[Sequence[tuple[float, float]]]] = {}
        for idx_l in idxs:
            nm = (ped_names[idx_l].strip().lower() if (ped_names and idx_l < len(ped_names) and ped_names[idx_l]) else f"_anon_{idx_l}")
            sub_groups.setdefault(nm, []).append(ped_lines[idx_l])
        for sg_lines in sub_groups.values():
            all_sg_pts = [p for ln in sg_lines for p in ln]
            if len(all_sg_pts) < 3:
                continue
            sg_len = sum(
                math.hypot(ln[k + 1][0] - ln[k][0], ln[k + 1][1] - ln[k][1])
                for ln in sg_lines
                for k in range(len(ln) - 1)
            )
            hull = cv2.convexHull(_to_px(all_sg_pts))
            hull_area_m2 = cv2.contourArea(hull) * (res_m * res_m)
            fill_square = False
            if 400.0 <= hull_area_m2 <= 16000.0:
                if len(sg_lines) == 1:
                    ln = sg_lines[0]
                    d_end = math.hypot(ln[-1][0] - ln[0][0], ln[-1][1] - ln[0][1])
                    if sg_len >= max(60.0, 1.65 * d_end):
                        fill_square = True
                elif sg_len / math.sqrt(hull_area_m2) >= 1.65:
                    fill_square = True
            if fill_square:
                cv2.fillPoly(mask_plaza, [hull], 1)
                any_square_filled = True

        # Use crisp width (6.5m) when a square hull already filled the courtyard so aprons don't spill
        # across perimeter roads leaving tiny slivers outside the road loop!
        line_thick_px = max(3, int(round((6.5 if any_square_filled else (9.5 if is_square_cluster else 7.0)) / res_m)))
        for line in c_lines:
            cv2.polylines(mask_plaza, [_to_px(line)], False, 1, thickness=line_thick_px)

        if is_square_cluster and not any_square_filled:
            k_close = max(3, int(round(10.0 / res_m)))
            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_close + 1, 2 * k_close + 1))
            mask_plaza = cv2.morphologyEx(mask_plaza, cv2.MORPH_CLOSE, kern)

        # 2. Strictly carve out roads, sidewalks, junctions, water, and park grass
        mask_exclude = np.zeros((H, W), dtype=np.uint8)
        if road_grid:
            mask_drv = np.zeros((H, W), dtype=np.uint8)
            mask_sw = np.zeros((H, W), dtype=np.uint8)
            mask_junc = np.zeros((H, W), dtype=np.uint8)
            seen_q: set[int] = set()
            pad_q = 10.0
            for gx in range(int(math.floor((x0 - pad_q) / cell_size)), int(math.floor((x0 + span_x + pad_q) / cell_size)) + 1):
                for gy in range(int(math.floor((y0 - pad_q) / cell_size)), int(math.floor((y0 + span_y + pad_q) / cell_size)) + 1):
                    for is_sw, is_junc, bb, quad in road_grid.get((gx, gy), ()):
                        qid = id(quad)
                        if qid in seen_q:
                            continue
                        seen_q.add(qid)
                        if bb[2] < x0 - pad_q or bb[0] > x0 + span_x + pad_q or bb[3] < y0 - pad_q or bb[1] > y0 + span_y + pad_q:
                            continue
                        q_arr = _to_px(quad)
                        if is_sw:
                            cv2.fillConvexPoly(mask_sw, q_arr, 1)
                        else:
                            cv2.fillConvexPoly(mask_drv, q_arr, 1)
                        if is_junc:
                            cv2.fillConvexPoly(mask_junc, q_arr, 1)
            if np.any(mask_drv):
                k_d = max(1, int(round(0.65 / res_m)))
                mask_exclude |= cv2.dilate(mask_drv, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_d + 1, 2 * k_d + 1)))
            if np.any(mask_sw):
                mask_exclude |= mask_sw
            if np.any(mask_junc):
                k_j = max(1, int(round(1.6 / res_m)))
                mask_exclude |= cv2.morphologyEx(mask_junc, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_j + 1, 2 * k_j + 1)))

        if water_polys:
            mask_w = np.zeros((H, W), dtype=np.uint8)
            for wp in water_polys:
                if len(wp) >= 3:
                    cv2.fillPoly(mask_w, [_to_px(wp)], 1)
            if np.any(mask_w):
                k_w = max(1, int(round(1.0 / res_m)))
                mask_exclude |= cv2.dilate(mask_w, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_w + 1, 2 * k_w + 1)))

        if grass_polys:
            for gp in grass_polys:
                if len(gp) >= 3:
                    cv2.fillPoly(mask_exclude, [_to_px(gp)], 1)

        mask_clean = mask_plaza & (1 - mask_exclude)
        if not np.any(mask_clean):
            continue

        contours, hierarchy = cv2.findContours(mask_clean, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        eps_px = max(0.4, 0.14 / res_m)
        clean_loops: list[list[tuple[float, float]]] = []
        mask_final = np.zeros((H, W), dtype=np.uint8)
        for idx_c, cnt in enumerate(contours):
            if cv2.contourArea(cnt) * (res_m * res_m) < 18.0:
                continue
            approx = cv2.approxPolyDP(cnt, eps_px, True)
            if len(approx) < 3:
                continue
            clean_loops.append([(x0 + float(pt[0][0]) * res_m, y0 + float(pt[0][1]) * res_m) for pt in approx])
            is_hole = hierarchy is not None and hierarchy[0][idx_c][3] != -1
            cv2.fillPoly(mask_final, [approx], 0 if is_hole else 1)

        if not clean_loops or not np.any(mask_final):
            continue

        all_pts_2d: list[tuple[float, float]] = []
        for loop in clean_loops:
            all_pts_2d.extend(loop)

        if HAS_MATPLOTLIB:
            step_px = max(2, int(round(7.0 / res_m)))
            k_er = max(1, int(round(1.6 / res_m)))
            eroded = cv2.erode(mask_final, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_er + 1, 2 * k_er + 1)))
            for gy in range(step_px, H - step_px, step_px):
                for gx in range(step_px, W - step_px, step_px):
                    if eroded[gy, gx]:
                        all_pts_2d.append((x0 + gx * res_m, y0 + gy * res_m))

        def _eval_z(px: float, py: float) -> float:
            return (float(elevation_fn(px, py)) if elevation_fn is not None else 0.0) + base_z

        def _in_mask(px: float, py: float) -> bool:
            ix = int(round((px - x0) / res_m))
            iy = int(round((py - y0) / res_m))
            return 0 <= ix < W and 0 <= iy < H and bool(mask_final[iy, ix])

        lv: list[tuple[float, float, float]] = []
        lt: list[tuple[int, int, int]] = []
        ln: list[tuple[float, float, float]] = []
        luv: list[tuple[float, float]] = []

        if HAS_MATPLOTLIB and len(all_pts_2d) >= 3:
            try:
                delaunay = mtri.Triangulation(
                    np.array([p[0] for p in all_pts_2d], dtype=np.float64),
                    np.array([p[1] for p in all_pts_2d], dtype=np.float64),
                )
                for p in all_pts_2d:
                    lv.append((p[0], p[1], _eval_z(p[0], p[1])))
                    ln.append((0.0, 0.0, 1.0))
                    luv.append((p[0] / uv_scale, p[1] / uv_scale))
                for tri in delaunay.triangles:
                    i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
                    p0, p1, p2 = all_pts_2d[i0], all_pts_2d[i1], all_pts_2d[i2]
                    if not (
                        _in_mask((p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0)
                        and _in_mask(0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
                        and _in_mask(0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
                        and _in_mask(0.5 * (p2[0] + p0[0]), 0.5 * (p2[1] + p0[1]))
                    ):
                        continue
                    cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
                    if abs(cross) < 1e-6:
                        continue
                    lt.append((i0, i2, i1) if cross > 0 else (i0, i1, i2))
            except Exception:
                lv.clear(); lt.clear(); ln.clear(); luv.clear()

        if not lt:
            continue

        # Perimeter downward foundation skirts
        if skirt_depth > 0.01:
            for loop in clean_loops:
                area = sum(loop[k][0] * loop[(k + 1) % len(loop)][1] - loop[(k + 1) % len(loop)][0] * loop[k][1] for k in range(len(loop)))
                ring = list(reversed(loop)) if area < 0 else loop
                m_r = len(ring)
                u_cum = 0.0
                for k in range(m_r):
                    p0, p1 = ring[k], ring[(k + 1) % m_r]
                    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                    sl = math.hypot(dx, dy)
                    if sl < 1e-4:
                        continue
                    nx, ny = dy / sl, -dx / sl
                    z0, z1 = _eval_z(p0[0], p0[1]), _eval_z(p1[0], p1[1])
                    vs = len(lv)
                    lv.extend([(p0[0], p0[1], z0), (p1[0], p1[1], z1), (p1[0], p1[1], z1 - skirt_depth), (p0[0], p0[1], z0 - skirt_depth)])
                    ln.extend([(nx, ny, 0.0)] * 4)
                    u0, u1 = u_cum / uv_scale, (u_cum + sl) / uv_scale
                    u_cum += sl
                    luv.extend([(u0, 0.0), (u1, 0.0), (u1, skirt_depth / uv_scale), (u0, skirt_depth / uv_scale)])
                    lt.append((vs, vs + 1, vs + 2))
                    lt.append((vs, vs + 2, vs + 3))

        v_off = len(out_v)
        out_v.extend(lv)
        out_n.extend(ln)
        out_uv.extend(luv)
        for tri in lt:
            out_t.append((v_off + tri[0], v_off + tri[1], v_off + tri[2]))

    return out_v, out_t, out_n, out_uv


# =============================================================================
# Geometric Triangulation & Foundation Skirts
# =============================================================================

def point_in_polygon_2d(p: tuple[float, float], poly: Sequence[tuple[float, float]]) -> bool:
    """Ray casting point-in-polygon algorithm."""
    x, y = p
    n = len(poly)
    inside = False
    p1x, p1y = poly[0]
    for i in range(n + 1):
        p2x, p2y = poly[i % n]
        if y > min(p1y, p2y) and y <= max(p1y, p2y):
            if x <= max(p1x, p2x):
                if p1y != p2y:
                    xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                if p1x == p2x or x <= xinters:
                    inside = not inside
        p1x, p1y = p2x, p2y
    return inside


def triangulate_terrain_polygon(
    outer_pts: Sequence[tuple[float, float]],
    inner_holes: Sequence[Sequence[tuple[float, float]]] = (),
    base_z: float = 0.0,
    skirt_depth: float = 0.6,
    uv_scale: float = 10.0,
    elevation_fn: Callable[[float, float], float] | None = None,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    list[tuple[float, float, float]],
    list[tuple[float, float]],
]:
    """
    Triangulates a 2D terrain polygon with inner holes and generates perimeter downward foundation skirts.
    Returns (vertices, triangles, normals, uvs).
    """
    n = len(outer_pts)
    if n < 3:
        return [], [], [], []

    # Ensure outer polygon is CCW (positive signed area)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += outer_pts[i][0] * outer_pts[j][1] - outer_pts[j][0] * outer_pts[i][1]
    if area < 0:
        outer_pts = list(reversed(outer_pts))

    vertices: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []

    # -------------------------------------------------------------------------
    # 1. Top Surface Triangulation
    # -------------------------------------------------------------------------
    all_pts_2d: list[tuple[float, float]] = list(outer_pts)
    hole_ranges: list[list[tuple[float, float]]] = []

    for hole in inner_holes:
        if len(hole) >= 3:
            hole_pts = list(hole)
            hole_ranges.append(hole_pts)
            all_pts_2d.extend(hole_pts)

    top_base_idx = len(vertices)

    # Use Delaunay triangulation if holes are present or matplotlib is available
    triangulation_success = False
    if hole_ranges and HAS_MATPLOTLIB and len(all_pts_2d) >= 3:
        try:
            x_arr = np.array([p[0] for p in all_pts_2d], dtype=np.float64)
            y_arr = np.array([p[1] for p in all_pts_2d], dtype=np.float64)
            delaunay = mtri.Triangulation(x_arr, y_arr)

            for p in all_pts_2d:
                pz = (float(elevation_fn(p[0], p[1])) if elevation_fn is not None else 0.0) + base_z
                vertices.append((p[0], p[1], pz))
                normals.append((0.0, 0.0, 1.0))
                uvs.append((p[0] / uv_scale, p[1] / uv_scale))

            for t in delaunay.triangles:
                i0, i1, i2 = int(t[0]), int(t[1]), int(t[2])
                cx = (all_pts_2d[i0][0] + all_pts_2d[i1][0] + all_pts_2d[i2][0]) / 3.0
                cy = (all_pts_2d[i0][1] + all_pts_2d[i1][1] + all_pts_2d[i2][1]) / 3.0

                # Must be inside outer polygon and outside all holes
                if not point_in_polygon_2d((cx, cy), outer_pts):
                    continue
                in_any_hole = any(point_in_polygon_2d((cx, cy), h) for h in hole_ranges)
                if in_any_hole:
                    continue

                # Ensure Unreal Engine clockwise skyward face
                cross = (all_pts_2d[i1][0] - all_pts_2d[i0][0]) * (all_pts_2d[i2][1] - all_pts_2d[i0][1]) - (
                    all_pts_2d[i1][1] - all_pts_2d[i0][1]
                ) * (all_pts_2d[i2][0] - all_pts_2d[i0][0])
                if cross > 0:
                    triangles.append((top_base_idx + i0, top_base_idx + i2, top_base_idx + i1))
                else:
                    triangles.append((top_base_idx + i0, top_base_idx + i1, top_base_idx + i2))

            triangulation_success = True
        except Exception:
            triangulation_success = False

    if not triangulation_success:
        # Fallback to simple ear-clipping without holes
        tris_2d = triangulate_polygon_2d(outer_pts)
        for p in outer_pts:
            pz = (float(elevation_fn(p[0], p[1])) if elevation_fn is not None else 0.0) + base_z
            vertices.append((p[0], p[1], pz))
            normals.append((0.0, 0.0, 1.0))
            uvs.append((p[0] / uv_scale, p[1] / uv_scale))

        for tri in tris_2d:
            triangles.append((top_base_idx + tri[0], top_base_idx + tri[2], top_base_idx + tri[1]))

    # -------------------------------------------------------------------------
    # 2. Perimeter Downward Foundation Skirt
    # -------------------------------------------------------------------------
    if skirt_depth > 0.01:
        u_cum = 0.0
        for i in range(n):
            j = (i + 1) % n
            p0 = outer_pts[i]
            p1 = outer_pts[j]

            dx = p1[0] - p0[0]
            dy = p1[1] - p0[1]
            seg_len = math.hypot(dx, dy)
            if seg_len < 1e-4:
                continue

            # Outward normal
            nx = dy / seg_len
            ny = -dx / seg_len

            z0 = (float(elevation_fn(p0[0], p0[1])) if elevation_fn is not None else 0.0) + base_z
            z1 = (float(elevation_fn(p1[0], p1[1])) if elevation_fn is not None else 0.0) + base_z
            v_skirt = len(vertices)
            # 4 vertices for vertical quad
            v_tl = (p0[0], p0[1], z0)
            v_tr = (p1[0], p1[1], z1)
            v_br = (p1[0], p1[1], z1 - skirt_depth)
            v_bl = (p0[0], p0[1], z0 - skirt_depth)

            vertices.extend([v_tl, v_tr, v_br, v_bl])
            normals.extend([(nx, ny, 0.0)] * 4)

            u0 = u_cum / uv_scale
            u1 = (u_cum + seg_len) / uv_scale
            uvs.extend([(u0, 0.0), (u1, 0.0), (u1, skirt_depth / uv_scale), (u0, skirt_depth / uv_scale)])
            u_cum += seg_len

            # UE clockwise outward faces
            triangles.append((v_skirt, v_skirt + 1, v_skirt + 2))
            triangles.append((v_skirt, v_skirt + 2, v_skirt + 3))

    return vertices, triangles, normals, uvs


# =============================================================================
# Continuous Sub-Base Ground Plane
# =============================================================================

def generate_subbase_grid(
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
    base_z: float = -0.10,
    margin: float = 50.0,
    cell_size: float = 25.0,
    uv_scale: float = 12.0,
    elevation_model: Any = None,
    carla_map: Any = None,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    list[tuple[float, float, float]],
    list[tuple[float, float]],
]:
    """
    Generates a regular 2D/3D grid sub-base ground mesh covering the map extent plus margin.
    When `elevation_model` carries real 3D elevation, drapes vertices smoothly over the DEM
    with riverbed depression under water polygons and road-clearance clamping.
    """
    x0 = min_x - margin
    x1 = max_x + margin
    y0 = min_y - margin
    y1 = max_y + margin

    nx = max(2, int(math.ceil((x1 - x0) / cell_size)) + 1)
    ny = max(2, int(math.ceil((y1 - y0) / cell_size)) + 1)

    xs = np.linspace(x0, x1, nx)
    ys = np.linspace(y0, y1, ny)

    has_3d = elevation_model is not None and getattr(elevation_model, "has_elevation", False)
    road_clear_grid: dict[tuple[int, int], list[tuple[float, float, float, float]]] = {}
    if has_3d:
        if carla_map is not None and hasattr(elevation_model, "build_road_clearance_grid"):
            road_clear_grid = elevation_model.build_road_clearance_grid(carla_map)
        z_grid = elevation_model.sample_subbase_z_grid(
            xs, ys, base_offset=base_z, carla_map=carla_map, road_grid=road_clear_grid
        )
        dx_step = float(xs[1] - xs[0]) if nx > 1 else cell_size
        dy_step = float(ys[1] - ys[0]) if ny > 1 else cell_size
        dz_dy, dz_dx = np.gradient(z_grid, dy_step, dx_step)
    else:
        z_grid = None
        dz_dx = None
        dz_dy = None
        dx_step = cell_size
        dy_step = cell_size

    vertices: list[tuple[float, float, float]] = []
    triangles: list[tuple[int, int, int]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []

    for iy in range(ny):
        for ix in range(nx):
            x_val = float(xs[ix])
            y_val = float(ys[iy])
            if z_grid is not None and dz_dx is not None and dz_dy is not None:
                z_val = float(z_grid[iy, ix])
                gx = float(dz_dx[iy, ix])
                gy = float(dz_dy[iy, ix])
                nlen = math.sqrt(gx * gx + gy * gy + 1.0)
                normals.append((-gx / nlen, -gy / nlen, 1.0 / nlen))
            else:
                z_val = base_z
                normals.append((0.0, 0.0, 1.0))
            vertices.append((x_val, y_val, z_val))
            uvs.append((x_val / uv_scale, y_val / uv_scale))

    # Pre-classify coarse cells in 3D mode:
    # - 0 = normal coarse cell
    # - 1 = all-water cell (omit; water surface + quay walls cover it)
    # - 2 = adaptive 4x4 (2.5m) subdivided cell (riverbank boundary OR steep road embankment)
    cell_mode = np.zeros((ny - 1, nx - 1), dtype=np.uint8)
    if has_3d:
        water_cut = float(elevation_model.water_z) - 0.8
        for iy in range(ny - 1):
            qy0, qy1 = float(ys[iy]), float(ys[iy + 1])
            for ix in range(nx - 1):
                i0 = iy * nx + ix
                i1 = iy * nx + (ix + 1)
                i2 = (iy + 1) * nx + (ix + 1)
                i3 = (iy + 1) * nx + ix
                zs_c = (vertices[i0][2], vertices[i1][2], vertices[i2][2], vertices[i3][2])
                in_w = [zc < water_cut for zc in zs_c]
                if all(in_w):
                    cell_mode[iy, ix] = 1
                elif any(in_w):
                    cell_mode[iy, ix] = 2
                elif road_clear_grid:
                    # Check if a road crosses this cell while any corner stands higher than the road
                    z_max_c = max(zs_c)
                    qx0, qx1 = float(xs[ix]), float(xs[ix + 1])
                    gx0 = int(math.floor((qx0 - 4.0) / 15.0))
                    gx1 = int(math.floor((qx1 + 4.0) / 15.0))
                    gy0 = int(math.floor((qy0 - 4.0) / 15.0))
                    gy1 = int(math.floor((qy1 + 4.0) / 15.0))
                    needs_sub = False
                    for gx in range(gx0, gx1 + 1):
                        for gy in range(gy0, gy1 + 1):
                            for rx, ry, z_cap, hw in road_clear_grid.get((gx, gy), ()):
                                if z_max_c <= z_cap + 0.04:
                                    continue
                                if (qx0 - hw - 1.0) <= rx <= (qx1 + hw + 1.0) and (qy0 - hw - 1.0) <= ry <= (qy1 + hw + 1.0):
                                    needs_sub = True
                                    break
                            if needs_sub:
                                break
                        if needs_sub:
                            break
                    if needs_sub:
                        cell_mode[iy, ix] = 2

    sub_n = 4
    sub_diag_pad = math.hypot(dx_step / sub_n, dy_step / sub_n) + 0.65

    for iy in range(ny - 1):
        for ix in range(nx - 1):
            i0 = iy * nx + ix
            i1 = iy * nx + (ix + 1)
            i2 = (iy + 1) * nx + (ix + 1)
            i3 = (iy + 1) * nx + ix

            if has_3d:
                mode = int(cell_mode[iy, ix])
                if mode == 1:
                    continue
                if mode == 2:
                    # Adaptive 4x4 (2.5m) micro-cell subdivision with full road-clearance clamping
                    # and watertight edge stitching to non-subdivided neighbors!
                    qx0, qx1 = float(xs[ix]), float(xs[ix + 1])
                    qy0, qy1 = float(ys[iy]), float(ys[iy + 1])
                    z00, z10, z11, z01 = vertices[i0][2], vertices[i1][2], vertices[i2][2], vertices[i3][2]
                    stitch_top = (iy > 0 and cell_mode[iy - 1, ix] == 0)
                    stitch_bot = (iy < ny - 2 and cell_mode[iy + 1, ix] == 0)
                    stitch_left = (ix > 0 and cell_mode[iy, ix - 1] == 0)
                    stitch_right = (ix < nx - 2 and cell_mode[iy, ix + 1] == 0)

                    sub_idx: list[list[int]] = []
                    sub_in_w: list[list[bool]] = []
                    for sy in range(sub_n + 1):
                        row_i: list[int] = []
                        row_w: list[bool] = []
                        ty = sy / sub_n
                        vy = qy0 + (qy1 - qy0) * ty
                        for sx in range(sub_n + 1):
                            tx = sx / sub_n
                            vx = qx0 + (qx1 - qx0) * tx
                            w_flag = bool(elevation_model.is_in_water(vx, vy))
                            if w_flag:
                                vz = float(elevation_model.water_z) - 1.6
                            elif sy == 0 and stitch_top:
                                vz = (1.0 - tx) * z00 + tx * z10
                            elif sy == sub_n and stitch_bot:
                                vz = (1.0 - tx) * z01 + tx * z11
                            elif sx == 0 and stitch_left:
                                vz = (1.0 - ty) * z00 + ty * z01
                            elif sx == sub_n and stitch_right:
                                vz = (1.0 - ty) * z10 + ty * z11
                            else:
                                vz = float(elevation_model.sample_ground_z(vx, vy)) + base_z
                                if road_clear_grid:
                                    vz = elevation_model.clamp_z_to_roads(
                                        vx, vy, vz, road_clear_grid, radius_pad=sub_diag_pad
                                    )
                            vi = len(vertices)
                            vertices.append((vx, vy, vz))
                            normals.append((0.0, 0.0, 1.0))
                            uvs.append((vx / uv_scale, vy / uv_scale))
                            row_i.append(vi)
                            row_w.append(w_flag)
                        sub_idx.append(row_i)
                        sub_in_w.append(row_w)
                    for sy in range(sub_n):
                        for sx in range(sub_n):
                            a = sub_idx[sy][sx]
                            b = sub_idx[sy][sx + 1]
                            c = sub_idx[sy + 1][sx + 1]
                            d = sub_idx[sy + 1][sx]
                            wa = sub_in_w[sy][sx]
                            wb = sub_in_w[sy][sx + 1]
                            wc = sub_in_w[sy + 1][sx + 1]
                            wd = sub_in_w[sy + 1][sx]
                            if not (wa or wc or wb):
                                triangles.append((a, c, b))
                            if not (wa or wd or wc):
                                triangles.append((a, d, c))
                    continue
                triangles.append((i0, i2, i1))
                triangles.append((i0, i3, i2))
            else:
                # Clockwise UE skyward faces
                triangles.append((i0, i2, i1))
                triangles.append((i0, i3, i2))

    return vertices, triangles, normals, uvs



def clip_walkway_polyline_outside_roads(
    pts_2d: Sequence[tuple[float, float]],
    carla_map: Any,
    sample_step: float = 1.0,
    min_run_length: float = 1.5,
    is_closed: bool = False,
    half_width_m: float = 1.3,
    water_polys: Sequence[Sequence[tuple[float, float]]] = (),
) -> list[tuple[list[tuple[float, float]], bool]]:
    """
    Clips a 2D pedestrian walkway polyline against all OpenDRIVE road surfaces
    (Driving, Biking, Shoulder, Border, Sidewalk, and junctions) AND water polygons
    so walkways join flush at the outer edge of road sidewalks and NEVER protrude
    onto road asphalt or into water.
    """
    if (carla_map is None or carla is None) and not water_polys:
        return [(list(pts_2d), is_closed)]
    if len(pts_2d) < 2:
        return [(list(pts_2d), is_closed)]

    ring_pts = list(pts_2d) + ([pts_2d[0]] if is_closed else [])
    dense: list[tuple[float, float]] = [ring_pts[0]]
    for i in range(len(ring_pts) - 1):
        x0, y0 = ring_pts[i]
        x1, y1 = ring_pts[i + 1]
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-4:
            continue
        n_sub = max(1, int(math.ceil(L / sample_step)))
        for k in range(1, n_sub + 1):
            t = k / n_sub
            dense.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))

    if len(dense) < 2:
        return []

    water_bbs = [
        (min(p[0] for p in wp), min(p[1] for p in wp), max(p[0] for p in wp), max(p[1] for p in wp))
        for wp in water_polys
        if len(wp) >= 3
    ]
    drv_buf = max(0.55, half_width_m + 0.25)

    def _is_excluded(px: float, py: float) -> bool:
        for wp_poly, (wx0, wy0, wx1, wy1) in zip(water_polys, water_bbs):
            if wx0 - 0.5 <= px <= wx1 + 0.5 and wy0 - 0.5 <= py <= wy1 + 0.5:
                if point_in_polygon_2d((px, py), wp_poly):
                    return True
        if carla_map is not None and carla is not None:
            loc = carla.Location(x=px, y=py, z=0.0)
            if carla_map.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Any) is not None:
                return True
            wp_drv = carla_map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
            if wp_drv is not None:
                d = math.hypot(px - wp_drv.transform.location.x, py - wp_drv.transform.location.y)
                if d < (wp_drv.lane_width * 0.5 + drv_buf):
                    return True
        return False

    inside_flags = [_is_excluded(p[0], p[1]) for p in dense]
    if not any(inside_flags):
        return [(list(pts_2d), is_closed)]
    if all(inside_flags):
        return []

    runs: list[tuple[list[tuple[float, float]], bool]] = []
    n_d = len(dense)
    i = 0
    while i < n_d:
        if inside_flags[i]:
            i += 1
            continue
        start = i
        while i < n_d and not inside_flags[i]:
            i += 1
        end = i - 1
        seg_pts = list(dense[start : end + 1])

        if carla_map is not None and carla is not None:
            if start > 0 and inside_flags[start - 1]:
                p_out, p_in = dense[start], dense[start - 1]
                if carla_map.get_waypoint(carla.Location(x=p_in[0], y=p_in[1], z=0.0), project_to_road=False, lane_type=carla.LaneType.Sidewalk) is not None:
                    dx, dy = p_in[0] - p_out[0], p_in[1] - p_out[1]
                    L = math.hypot(dx, dy)
                    if L > 1e-4:
                        tuck = min(0.18, L * 0.5)
                        seg_pts.insert(0, (p_out[0] + dx / L * tuck, p_out[1] + dy / L * tuck))
            if end < n_d - 1 and inside_flags[end + 1]:
                p_out, p_in = dense[end], dense[end + 1]
                if carla_map.get_waypoint(carla.Location(x=p_in[0], y=p_in[1], z=0.0), project_to_road=False, lane_type=carla.LaneType.Sidewalk) is not None:
                    dx, dy = p_in[0] - p_out[0], p_in[1] - p_out[1]
                    L = math.hypot(dx, dy)
                    if L > 1e-4:
                        tuck = min(0.18, L * 0.5)
                        seg_pts.append((p_out[0] + dx / L * tuck, p_out[1] + dy / L * tuck))

        run_len = sum(math.hypot(seg_pts[k + 1][0] - seg_pts[k][0], seg_pts[k + 1][1] - seg_pts[k][1]) for k in range(len(seg_pts) - 1))
        if len(seg_pts) >= 2 and run_len >= min_run_length:
            runs.append((seg_pts, False))

    return runs


# =============================================================================
# Build Pipeline: Grouped Layers Generation
# =============================================================================

def build_osm_terrain_layers(
    polygons: Sequence[TerrainPolygon],
    project_coord_fn: Callable[[float, float], tuple[float, float, float]],
    map_bounds: tuple[float, float, float, float] | None = None,
    include_subbase: bool = True,
    subbase_margin: float = 50.0,
    walkways: Sequence[PedestrianWalkway] | None = None,
    carla_map: Any = None,
    elevation_model: Any = None,
    textures_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Builds categorized 3D terrain meshes (grass, water, plaza, walkways, unpaved_walkways, subbase).
    When `elevation_model` has real 3D elevation, drapes grass/plaza/walkways/subbase over the DEM
    and keeps water polygons physically level at `elevation_model.water_z`.
    """
    has_elev = elevation_model is not None and getattr(elevation_model, "has_elevation", False)
    ground_fn = elevation_model.sample_ground_z if has_elev else None

    categorized_polys: dict[str, list[TerrainPolygon]] = {
        "grass": [],
        "water": [],
        "plaza": [],
    }

    for poly in polygons:
        cat = poly.category
        if cat in categorized_polys:
            categorized_polys[cat].append(poly)

    has_ped_ways = bool(walkways and any((ww.tags.get("highway") or "").lower() == "pedestrian" for ww in walkways))
    road_grid = (
        _build_road_corridor_grid_for_terrain(carla_map)
        if (carla_map is not None and (categorized_polys["grass"] or categorized_polys["plaza"] or has_ped_ways))
        else None
    )
    projected_water_polys: list[list[tuple[float, float]]] = []
    for wpoly in categorized_polys["water"]:
        wpts = [project_coord_fn(lat, lon)[:2] for lat, lon in wpoly.outer_nodes]
        if len(wpts) >= 3:
            projected_water_polys.append(wpts)
    projected_grass_polys: list[list[tuple[float, float]]] = []
    for gpoly in categorized_polys["grass"]:
        gpts = [project_coord_fn(lat, lon)[:2] for lat, lon in gpoly.outer_nodes]
        if len(gpts) >= 3:
            projected_grass_polys.append(gpts)

    all_x: list[float] = []
    all_y: list[float] = []
    output_layers: dict[str, dict[str, Any]] = {}

    for cat, polys in categorized_polys.items():
        if not polys:
            continue

        cfg = TERRAIN_CATEGORIES[cat]
        z_offset = cfg["default_z_offset"]
        skirt_depth = cfg["skirt_depth"]
        uv_scale = cfg["uv_scale"]

        layer_verts: list[tuple[float, float, float]] = []
        layer_tris: list[tuple[int, int, int]] = []
        layer_norms: list[tuple[float, float, float]] = []
        layer_uvs: list[tuple[float, float]] = []

        for poly in polys:
            # Project outer nodes
            outer_projected: list[tuple[float, float]] = []
            base_z = 0.0
            for lat, lon in poly.outer_nodes:
                xyz = project_coord_fn(lat, lon)
                outer_projected.append((xyz[0], xyz[1]))
                base_z = xyz[2]
                all_x.append(xyz[0])
                all_y.append(xyz[1])

            # Project inner holes
            inner_projected: list[list[tuple[float, float]]] = []
            for hole in poly.inner_holes:
                h_proj: list[tuple[float, float]] = []
                for lat, lon in hole:
                    xyz = project_coord_fn(lat, lon)
                    h_proj.append((xyz[0], xyz[1]))
                    all_x.append(xyz[0])
                    all_y.append(xyz[1])
                if len(h_proj) >= 3:
                    inner_projected.append(h_proj)

            if cat == "water" and has_elev:
                poly_base_z = float(elevation_model.water_z)
                poly_elev_fn = None
            elif has_elev and ground_fn is not None:
                poly_base_z = z_offset
                poly_elev_fn = ground_fn
            else:
                poly_base_z = base_z + z_offset
                poly_elev_fn = None

            if cat in ("grass", "plaza") and road_grid is not None:
                verts, tris, norms, uvs = carve_and_triangulate_landuse_polygon(
                    outer_projected,
                    inner_holes=inner_projected,
                    road_grid=road_grid,
                    water_polys=projected_water_polys,
                    base_z=poly_base_z,
                    skirt_depth=skirt_depth,
                    uv_scale=uv_scale,
                    elevation_fn=poly_elev_fn,
                )
            else:
                verts, tris, norms, uvs = triangulate_terrain_polygon(
                    outer_projected,
                    inner_holes=inner_projected,
                    base_z=poly_base_z,
                    skirt_depth=skirt_depth,
                    uv_scale=uv_scale,
                    elevation_fn=poly_elev_fn,
                )

            if not verts:
                continue

            v_offset = len(layer_verts)
            layer_verts.extend(verts)
            layer_norms.extend(norms)
            layer_uvs.extend(uvs)
            for tri in tris:
                layer_tris.append((v_offset + tri[0], v_offset + tri[1], v_offset + tri[2]))

        if layer_verts:
            entry_cat: dict[str, Any] = {
                "name": f"OSM_Terrain_{cat.capitalize()}",
                "vertices": layer_verts,
                "triangles": layer_tris,
                "normals": layer_norms,
                "uvs": layer_uvs,
                "material_preset": cfg["material_preset"],
                "semantic_label": cfg["semantic_label"],
                "enable_collision": True,
            }
            if cat == "plaza":
                plaza_tex = _stage_terrain_texture("plaza_granite_pavers.png", textures_dir)
                if plaza_tex:
                    entry_cat["material_preset"] = "custom_pbr"
                    entry_cat["material_params"] = {
                        "albedo_texture_path": plaza_tex,
                        "base_color": [255, 255, 255],
                        "roughness": 0.84,
                        "metallic": 0.02,
                    }
            output_layers[cat] = entry_cat

    # Synthesize carved 3D granite plazas from `highway=pedestrian` networks (e.g. Pariser Platz,
    # Bebelplatz, Nikolaikirchplatz) when explicit `area=yes` polygons weren't exported
    ped_plaza_consumed: set[str] = set()
    if walkways and has_ped_ways:
        ped_lines_2d: list[list[tuple[float, float]]] = []
        ped_ids: list[str] = []
        ped_names: list[str] = []
        for ww in walkways:
            if (ww.tags.get("highway") or "").strip().lower() == "pedestrian":
                pts_p = [project_coord_fn(lat, lon)[:2] for lat, lon in ww.nodes]
                if len(pts_p) >= 2:
                    ped_lines_2d.append(pts_p)
                    ped_ids.append(ww.osm_id)
                    ped_names.append(ww.tags.get("name", ""))
        if ped_lines_2d:
            pl_cfg = TERRAIN_CATEGORIES["plaza"]
            pv, pt, pn, puv = synthesize_pedestrian_plazas_from_ways(
                ped_lines_2d,
                road_grid=road_grid,
                water_polys=projected_water_polys,
                grass_polys=projected_grass_polys,
                base_z=pl_cfg["default_z_offset"],
                skirt_depth=pl_cfg["skirt_depth"],
                uv_scale=pl_cfg["uv_scale"],
                elevation_fn=ground_fn,
                ped_names=ped_names,
            )
            if pv and pt:
                ped_plaza_consumed.update(ped_ids)
                if "plaza" in output_layers:
                    ex = output_layers["plaza"]
                    v_off = len(ex["vertices"])
                    ex["vertices"].extend(pv)
                    ex["normals"].extend(pn)
                    ex["uvs"].extend(puv)
                    ex["triangles"].extend((v_off + t[0], v_off + t[1], v_off + t[2]) for t in pt)
                else:
                    plaza_tex = _stage_terrain_texture("plaza_granite_pavers.png", textures_dir)
                    pl_entry: dict[str, Any] = {
                        "name": "OSM_Terrain_Plaza",
                        "vertices": pv,
                        "triangles": pt,
                        "normals": pn,
                        "uvs": puv,
                        "material_preset": "custom_pbr" if plaza_tex else pl_cfg["material_preset"],
                        "semantic_label": pl_cfg["semantic_label"],
                        "enable_collision": True,
                    }
                    if plaza_tex:
                        pl_entry["material_params"] = {
                            "albedo_texture_path": plaza_tex,
                            "base_color": [255, 255, 255],
                            "roughness": 0.84,
                            "metallic": 0.02,
                        }
                    output_layers["plaza"] = pl_entry

    # Build linear pedestrian walkway ribbon layers (paved & unpaved)
    if walkways:
        categorized_walkways: dict[str, list[PedestrianWalkway]] = {
            "walkways": [],
            "unpaved_walkways": [],
        }
        for ww in walkways:
            if ww.osm_id in ped_plaza_consumed:
                continue
            if ww.category in categorized_walkways:
                categorized_walkways[ww.category].append(ww)

        layer_display_names = {
            "walkways": "OSM_Terrain_Walkways",
            "unpaved_walkways": "OSM_Terrain_Walkways_Unpaved",
        }
        for w_cat, w_list in categorized_walkways.items():
            if not w_list:
                continue
            cfg = TERRAIN_CATEGORIES[w_cat]
            z_offset = cfg["default_z_offset"]
            skirt_depth = cfg["skirt_depth"]
            uv_scale = cfg["uv_scale"]

            w_verts: list[tuple[float, float, float]] = []
            w_tris: list[tuple[int, int, int]] = []
            w_norms: list[tuple[float, float, float]] = []
            w_uvs: list[tuple[float, float]] = []

            for ww in w_list:
                pts_2d: list[tuple[float, float]] = []
                base_z = 0.0
                for lat, lon in ww.nodes:
                    xyz = project_coord_fn(lat, lon)
                    pts_2d.append((xyz[0], xyz[1]))
                    base_z = xyz[2]
                    all_x.append(xyz[0])
                    all_y.append(xyz[1])

                clipped_runs = clip_walkway_polyline_outside_roads(
                    pts_2d,
                    carla_map=carla_map,
                    is_closed=ww.is_closed,
                    half_width_m=0.5 * ww.width_m,
                    water_polys=projected_water_polys,
                )
                for run_pts, run_closed in clipped_runs:
                    rv, rt, rn, ruv = extrude_walkway_ribbon(
                        run_pts,
                        width_m=ww.width_m,
                        base_z=(z_offset if has_elev else base_z + z_offset),
                        skirt_depth=skirt_depth,
                        uv_scale=uv_scale,
                        is_closed=run_closed,
                        elevation_fn=ground_fn,
                    )
                    if not rv:
                        continue
                    v_off = len(w_verts)
                    w_verts.extend(rv)
                    w_norms.extend(rn)
                    w_uvs.extend(ruv)
                    for tri in rt:
                        w_tris.append((v_off + tri[0], v_off + tri[1], v_off + tri[2]))

            if w_verts:
                w_entry: dict[str, Any] = {
                    "name": layer_display_names[w_cat],
                    "vertices": w_verts,
                    "triangles": w_tris,
                    "normals": w_norms,
                    "uvs": w_uvs,
                    "material_preset": cfg["material_preset"],
                    "semantic_label": cfg["semantic_label"],
                    "enable_collision": True,
                }
                if w_cat == "unpaved_walkways":
                    grav_tex = _stage_terrain_texture("park_gravel_path.png", textures_dir)
                    if grav_tex:
                        w_entry["material_preset"] = "custom_pbr"
                        w_entry["material_params"] = {
                            "albedo_texture_path": grav_tex,
                            "base_color": [255, 255, 255],
                            "roughness": 0.94,
                            "metallic": 0.02,
                        }
                output_layers[w_cat] = w_entry

    # Generate continuous Sub-Base Ground Plane
    if include_subbase:
        if map_bounds is not None:
            min_x, max_x, min_y, max_y = map_bounds
        elif all_x and all_y:
            min_x, max_x = min(all_x), max(all_x)
            min_y, max_y = min(all_y), max(all_y)
        else:
            min_x, max_x = -200.0, 200.0
            min_y, max_y = -200.0, 200.0

        sb_cfg = TERRAIN_CATEGORIES["subbase"]
        sb_verts, sb_tris, sb_norms, sb_uvs = generate_subbase_grid(
            min_x=min_x,
            max_x=max_x,
            min_y=min_y,
            max_y=max_y,
            base_z=sb_cfg["default_z_offset"],
            margin=subbase_margin,
            cell_size=(10.0 if has_elev else 25.0),
            uv_scale=sb_cfg["uv_scale"],
            elevation_model=elevation_model,
            carla_map=carla_map,
        )

        output_layers["subbase"] = {
            "name": "OSM_Terrain_Subbase",
            "vertices": sb_verts,
            "triangles": sb_tris,
            "normals": sb_norms,
            "uvs": sb_uvs,
            "material_preset": sb_cfg["material_preset"],
            "semantic_label": sb_cfg["semantic_label"],
            "enable_collision": True,
        }

    return output_layers
