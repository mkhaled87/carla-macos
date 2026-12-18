#!/usr/bin/env python3
"""
OpenStreetMap (OSM) 3D Building Extrusion Engine for CARLA Map Maker.

Extracts building footprints from OSM XML, projects geographic coordinates
(lat, lon) into CARLA Cartesian coordinates (meters) matching the map's
OpenDRIVE projection, and extrudes watertight 3D wall and roof meshes with
UV coordinates and ground-truth semantic labels (CityObjectLabel.Buildings).
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Callable, Sequence
import xml.etree.ElementTree as ET


def triangulate_polygon_2d(pts: Sequence[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """
    Ear-clipping triangulation algorithm for arbitrary simple 2D polygons (including non-convex).
    Returns a list of 0-based vertex index triples [(i0, i1, i2), ...].
    """
    n = len(pts)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]

    # Compute signed area to determine vertex winding order (positive = counter-clockwise)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1]

    # Maintain vertex indices; ensure counter-clockwise orientation
    indices = list(range(n))
    if area < 0:
        indices.reverse()

    def is_convex(i0: int, i1: int, i2: int) -> bool:
        p0, p1, p2 = pts[i0], pts[i1], pts[i2]
        cross = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        return cross > 1e-7

    def point_in_triangle(p: tuple[float, float], p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float]) -> bool:
        def sign(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
            return (a[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (a[1] - c[1])

        d1 = sign(p, p0, p1)
        d2 = sign(p, p1, p2)
        d3 = sign(p, p2, p0)

        has_neg = (d1 < -1e-7) or (d2 < -1e-7) or (d3 < -1e-7)
        has_pos = (d1 > 1e-7) or (d2 > 1e-7) or (d3 > 1e-7)
        return not (has_neg and has_pos)

    triangles: list[tuple[int, int, int]] = []
    max_iterations = len(indices) * 4
    iters = 0

    while len(indices) > 2 and iters < max_iterations:
        iters += 1
        m = len(indices)
        ear_found = False

        for k in range(m):
            i0 = indices[(k - 1) % m]
            i1 = indices[k]
            i2 = indices[(k + 1) % m]

            if not is_convex(i0, i1, i2):
                continue

            p0, p1, p2 = pts[i0], pts[i1], pts[i2]
            any_inside = False
            for j in range(m):
                if j in ((k - 1) % m, k, (k + 1) % m):
                    continue
                pj = pts[indices[j]]
                # Skip bridge-duplicated vertices sharing coordinates with ear corners
                if pj == p0 or pj == p1 or pj == p2:
                    continue
                if point_in_triangle(pj, p0, p1, p2):
                    any_inside = True
                    break

            if not any_inside:
                triangles.append((i0, i1, i2))
                indices.pop(k)
                ear_found = True
                break

        if not ear_found and len(indices) > 2:
            # Fallback clipping for degenerate self-intersecting polygons
            triangles.append((indices[0], indices[1], indices[2]))
            indices.pop(1)

    return triangles


def triangulate_polygon_with_holes_2d(
    outer_ccw: Sequence[tuple[float, float]],
    holes_cw: Sequence[Sequence[tuple[float, float]]],
) -> tuple[list[tuple[float, float]], list[tuple[int, int, int]]]:
    """
    Triangulates a simple 2D CCW outer polygon containing zero or more CW courtyard holes.
    Uses Eberly's horizontal-ray bridge stitching (rightmost hole first) to merge all holes
    into a single weakly-simple CCW ring, then ear-clips and filters any degenerate zero-area
    or hole-interior triangles. Returns `(verts_2d, triangles)`.
    """
    if not holes_cw:
        pts = list(outer_ccw)
        return pts, triangulate_polygon_2d(pts)

    def _pt_in_ring(pt: tuple[float, float], ring: Sequence[tuple[float, float]]) -> bool:
        x, y = pt
        inside = False
        n_r = len(ring)
        for i in range(n_r):
            x1, y1 = ring[i]
            x2, y2 = ring[(i + 1) % n_r]
            if (y1 > y) != (y2 > y):
                x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                if x < x_int:
                    inside = not inside
        return inside

    def _pt_in_tri_strict(
        p: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
        c: tuple[float, float],
    ) -> bool:
        def _cross(o: tuple[float, float], u: tuple[float, float], v: tuple[float, float]) -> float:
            return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])

        c1 = _cross(a, b, p)
        c2 = _cross(b, c, p)
        c3 = _cross(c, a, p)
        has_neg = (c1 < -1e-9) or (c2 < -1e-9) or (c3 < -1e-9)
        has_pos = (c1 > 1e-9) or (c2 > 1e-9) or (c3 > 1e-9)
        return not (has_neg and has_pos)

    def _is_reflex(poly: Sequence[tuple[float, float]], idx: int) -> bool:
        n_p = len(poly)
        p_prev = poly[(idx - 1) % n_p]
        p_cur = poly[idx]
        p_next = poly[(idx + 1) % n_p]
        cross = (p_cur[0] - p_prev[0]) * (p_next[1] - p_cur[1]) - (p_cur[1] - p_prev[1]) * (p_next[0] - p_cur[0])
        return cross < -1e-9

    # Keep only valid holes whose centroid lies inside outer_ccw, sorted by rightmost vertex X descending
    valid_holes: list[list[tuple[float, float]]] = []
    for h in holes_cw:
        if len(h) < 3:
            continue
        valid_holes.append(list(h))
    valid_holes.sort(key=lambda h: max(p[0] for p in h), reverse=True)

    merged: list[tuple[float, float]] = list(outer_ccw)

    for hole in valid_holes:
        # Rightmost vertex M of hole (tie-break by smallest y)
        m_idx = max(range(len(hole)), key=lambda i: (hole[i][0], -hole[i][1]))
        mx, my = hole[m_idx]

        # Cast +X ray from M to find closest intersection I on current merged polygon
        best_ix = float("inf")
        best_edge_i = -1
        best_exact_v = -1
        n_m = len(merged)

        for i in range(n_m):
            ax, ay = merged[i]
            bx, by = merged[(i + 1) % n_m]
            # Check exact vertex hit on ray
            if abs(ay - my) <= 1e-9 and ax >= mx - 1e-9:
                if ax < best_ix - 1e-9:
                    best_ix = ax
                    best_exact_v = i
                    best_edge_i = i
            # Skip edges that don't straddle y = my or are nearly horizontal
            if (ay > my) == (by > my):
                continue
            if abs(by - ay) <= 1e-12:
                continue
            t = (my - ay) / (by - ay)
            if t < -1e-9 or t > 1.0 + 1e-9:
                continue
            ix = ax + t * (bx - ax)
            if ix >= mx - 1e-9 and ix < best_ix - 1e-9:
                # Only edges facing left (interior on -X side of edge for CCW outer)
                if by > ay:
                    best_ix = ix
                    best_exact_v = -1
                    best_edge_i = i

        if best_edge_i < 0:
            # Fallback: nearest vertex of merged with x >= mx (or overall nearest)
            cands = [i for i in range(n_m) if merged[i][0] >= mx - 1e-6]
            v_idx = min(
                cands or range(n_m),
                key=lambda i: (merged[i][0] - mx) ** 2 + (merged[i][1] - my) ** 2,
            )
        elif best_exact_v >= 0:
            v_idx = best_exact_v
        else:
            a_idx = best_edge_i
            b_idx = (best_edge_i + 1) % n_m
            p_idx = a_idx if merged[a_idx][0] >= merged[b_idx][0] else b_idx
            px, py = merged[p_idx]
            ix_pt = (best_ix, my)
            m_pt = (mx, my)
            p_pt = (px, py)

            # Check if any reflex vertex of merged lies inside triangle (M, I, P)
            v_idx = p_idx
            best_ang = float("inf")
            best_dist2 = float("inf")
            for i in range(n_m):
                if i == p_idx:
                    continue
                rx, ry = merged[i]
                if rx < mx - 1e-9:
                    continue
                if merged[i] == m_pt or merged[i] == p_pt:
                    continue
                if not _is_reflex(merged, i):
                    continue
                if _pt_in_tri_strict((rx, ry), m_pt, ix_pt, p_pt):
                    ang = abs(math.atan2(ry - my, rx - mx))
                    d2 = (rx - mx) ** 2 + (ry - my) ** 2
                    if ang < best_ang - 1e-9 or (abs(ang - best_ang) <= 1e-9 and d2 < best_dist2):
                        best_ang = ang
                        best_dist2 = d2
                        v_idx = i

        # Rotate hole to start at m_idx and splice: ... V -> M -> (hole) -> M -> V -> ...
        hole_rot = hole[m_idx:] + hole[:m_idx]
        merged = (
            merged[: v_idx + 1]
            + hole_rot
            + [hole_rot[0], merged[v_idx]]
            + merged[v_idx + 1 :]
        )

    raw_tris = triangulate_polygon_2d(merged)
    # Filter degenerate zero-area triangles and any accidental triangle whose centroid falls in a hole
    clean_tris: list[tuple[int, int, int]] = []
    for i0, i1, i2 in raw_tris:
        p0, p1, p2 = merged[i0], merged[i1], merged[i2]
        area2 = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        if abs(area2) <= 1e-6:
            continue
        cx = (p0[0] + p1[0] + p2[0]) / 3.0
        cy = (p0[1] + p1[1] + p2[1]) / 3.0
        if any(_pt_in_ring((cx, cy), h) for h in valid_holes):
            continue
        if area2 < 0:
            clean_tris.append((i0, i2, i1))
        else:
            clean_tris.append((i0, i1, i2))

    return merged, clean_tris


def _parse_length_meters(raw_val: str) -> float | None:
    """Parses an OSM metric height/length value (e.g. '12.7', '12.7m', '540 cm')."""
    val = raw_val.strip().lower()
    m = re.match(r"^([\d.]+)\s*(cm|m|meters|metre|metres)?$", val)
    if not m:
        return None
    try:
        num = float(m.group(1))
    except ValueError:
        return None
    unit = m.group(2) or "m"
    if unit == "cm":
        return num / 100.0
    return num


def parse_building_min_height(tags: dict[str, str], level_height: float = 3.5) -> float:
    """Parses elevated building base height from OSM min_height or building:min_level tags."""
    for key in ("min_height", "building:min_height"):
        if key in tags:
            parsed = _parse_length_meters(tags[key])
            if parsed is not None and parsed > 0.0:
                return parsed

    if "building:min_level" in tags:
        val = tags["building:min_level"].strip()
        m = re.match(r"^([\d.]+)$", val)
        if m:
            try:
                levels = float(m.group(1))
                if levels > 0.0:
                    return levels * level_height
            except ValueError:
                pass

    return 0.0


def parse_building_height(tags: dict[str, str], default_height: float = 8.0, level_height: float = 3.5) -> float:
    """Parses building top height from OSM tags (height, building:levels, etc.)."""
    if "height" in tags:
        parsed = _parse_length_meters(tags["height"])
        if parsed is not None and parsed > 0.2:
            return parsed

    if "building:levels" in tags:
        val = tags["building:levels"].strip()
        m = re.match(r"^([\d.]+)$", val)
        if m:
            try:
                levels = float(m.group(1))
                if levels >= 1.0:
                    return max(3.0, levels * level_height)
            except ValueError:
                pass

    return default_height


class BuildingFootprint:
    """Represents a single 2D building or building:part footprint with geographic nodes and optional courtyard holes."""

    def __init__(
        self,
        osm_id: str,
        tags: dict[str, str],
        nodes: list[tuple[float, float]],
        min_height: float = 0.0,
        is_part: bool = False,
        holes: list[list[tuple[float, float]]] | None = None,
    ):
        self.osm_id = osm_id
        self.tags = tags
        self.nodes = nodes  # list of (lat, lon)
        self.min_height = min_height
        self.is_part = is_part
        self.holes: list[list[tuple[float, float]]] = list(holes) if holes else []


def _assemble_multipolygon_rings(
    member_node_ref_lists: Sequence[list[str]],
    nodes_map: dict[str, tuple[float, float]],
) -> list[list[tuple[float, float]]]:
    """
    Assembles OSM multipolygon member ways into closed geographic rings `[(lat, lon), ...]`.
    Handles both already-closed member ways and open chains that join end-to-end.
    """
    closed_rings: list[list[tuple[float, float]]] = []
    open_chains: list[list[str]] = []

    for refs in member_node_ref_lists:
        clean_refs = [r for r in refs if r in nodes_map]
        if len(clean_refs) < 2:
            continue
        if clean_refs[0] == clean_refs[-1] and len(clean_refs) >= 4:
            closed_rings.append([nodes_map[r] for r in clean_refs[:-1]])
        else:
            open_chains.append(clean_refs)

    # Stitch open chains end-to-end
    while open_chains:
        chain = list(open_chains.pop(0))
        progress = True
        while progress and chain[0] != chain[-1]:
            progress = False
            for idx, other in enumerate(open_chains):
                if chain[-1] == other[0]:
                    chain.extend(other[1:])
                    open_chains.pop(idx)
                    progress = True
                    break
                if chain[-1] == other[-1]:
                    chain.extend(reversed(other[:-1]))
                    open_chains.pop(idx)
                    progress = True
                    break
                if chain[0] == other[-1]:
                    chain = other[:-1] + chain
                    open_chains.pop(idx)
                    progress = True
                    break
                if chain[0] == other[0]:
                    chain = list(reversed(other[1:])) + chain
                    open_chains.pop(idx)
                    progress = True
                    break
        if chain[0] == chain[-1] and len(chain) >= 4:
            closed_rings.append([nodes_map[r] for r in chain[:-1]])
        elif len(chain) >= 3:
            closed_rings.append([nodes_map[r] for r in chain])

    return closed_rings


def _geo_point_in_ring(pt: tuple[float, float], ring: Sequence[tuple[float, float]]) -> bool:
    lat, lon = pt
    inside = False
    n_r = len(ring)
    for i in range(n_r):
        y1, x1 = ring[i]
        y2, x2 = ring[(i + 1) % n_r]
        if (y1 > lat) != (y2 > lat):
            x_int = x1 + (lat - y1) * (x2 - x1) / (y2 - y1)
            if lon < x_int:
                inside = not inside
    return inside


def extract_osm_building_footprints(
    osm_xml_or_path: str | Path,
    exclude_osm_ids: set[str] | None = None,
    level_height: float = 3.5,
) -> list[BuildingFootprint]:
    """
    Parses OSM XML and extracts all building and building:part polygons from both
    plain `<way>` elements and `<relation type="multipolygon">` elements (preserving
    `inner` courtyard rings as holes).
    """
    if isinstance(osm_xml_or_path, Path) or (isinstance(osm_xml_or_path, str) and not osm_xml_or_path.strip().startswith("<")):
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

    # 2. Collect building and building:part ways (and cache node refs for multipolygon relations)
    way_refs_by_id: dict[str, list[str]] = {}
    footprints: list[BuildingFootprint] = []
    for way in root.findall("way"):
        way_id = way.get("id", "")
        nd_refs = [nd.get("ref", "") for nd in way.findall("nd") if nd.get("ref", "") in nodes]
        if way_id and nd_refs:
            way_refs_by_id[way_id] = nd_refs

        if exclude_osm_ids and way_id in exclude_osm_ids:
            continue

        tags = {tag.get("k", ""): tag.get("v", "") for tag in way.findall("tag")}
        bldg_val = tags.get("building", "").strip().lower()
        part_val = tags.get("building:part", "").strip().lower()
        has_building = bool(bldg_val and bldg_val != "no")
        has_part = bool(part_val and part_val != "no")
        if not (has_building or has_part):
            continue

        way_nodes = [nodes[r] for r in nd_refs]

        # Remove duplicate closing node if present
        if len(way_nodes) >= 4 and way_nodes[0] == way_nodes[-1]:
            way_nodes.pop()

        if len(way_nodes) >= 3:
            min_h = parse_building_min_height(tags, level_height=level_height)
            footprints.append(
                BuildingFootprint(
                    way_id,
                    tags,
                    way_nodes,
                    min_height=min_h,
                    is_part=has_part,
                )
            )

    # 3. Collect building multipolygon relations (outer rings + inner courtyard holes)
    for rel in root.findall("relation"):
        rel_id = rel.get("id", "")
        if exclude_osm_ids and (rel_id in exclude_osm_ids or f"rel:{rel_id}" in exclude_osm_ids):
            continue

        tags = {tag.get("k", ""): tag.get("v", "") for tag in rel.findall("tag")}
        if tags.get("type", "").strip().lower() != "multipolygon":
            continue
        bldg_val = tags.get("building", "").strip().lower()
        part_val = tags.get("building:part", "").strip().lower()
        has_building = bool(bldg_val and bldg_val != "no")
        has_part = bool(part_val and part_val != "no")
        if not (has_building or has_part):
            continue

        outer_ref_lists: list[list[str]] = []
        inner_ref_lists: list[list[str]] = []
        for member in rel.findall("member"):
            if member.get("type") != "way":
                continue
            mref = member.get("ref", "")
            if mref not in way_refs_by_id:
                continue
            role = member.get("role", "outer").strip().lower()
            if role == "inner":
                inner_ref_lists.append(way_refs_by_id[mref])
            else:
                outer_ref_lists.append(way_refs_by_id[mref])

        outer_rings = _assemble_multipolygon_rings(outer_ref_lists, nodes)
        inner_rings = _assemble_multipolygon_rings(inner_ref_lists, nodes)
        if not outer_rings:
            continue

        min_h = parse_building_min_height(tags, level_height=level_height)
        for o_idx, outer_ring in enumerate(outer_rings):
            if len(outer_ring) < 3:
                continue
            assigned_holes: list[list[tuple[float, float]]] = []
            for h_ring in inner_rings:
                if len(h_ring) < 3:
                    continue
                if len(outer_rings) == 1 or _geo_point_in_ring(h_ring[0], outer_ring):
                    assigned_holes.append(h_ring)
            fp_id = rel_id if len(outer_rings) == 1 else f"{rel_id}_{o_idx}"
            footprints.append(
                BuildingFootprint(
                    fp_id,
                    tags,
                    outer_ring,
                    min_height=min_h,
                    is_part=has_part,
                    holes=assigned_holes,
                )
            )

    return footprints


def get_ground_level_building_polygons(
    footprints: Sequence[BuildingFootprint],
    project_coord_fn: Callable[[float, float], tuple[float, float, float]],
    clearance_m: float = 2.5,
) -> list[list[tuple[float, float]]]:
    """
    Returns 2D CARLA footprint polygons only for buildings that occupy ground level
    (min_height < clearance_m). Elevated skybridges and cantilevered upper tiers
    with clearance >= clearance_m are excluded so streetlights, signs, and vegetation
    are not suppressed on streets passing underneath them.
    """
    polys: list[list[tuple[float, float]]] = []
    for fp in footprints:
        min_h = getattr(fp, "min_height", 0.0)
        if min_h >= clearance_m:
            continue
        poly = [(project_coord_fn(lat, lon)[0], project_coord_fn(lat, lon)[1]) for lat, lon in fp.nodes]
        if len(poly) >= 3:
            polys.append(poly)
    return polys


def classify_building_material(tags: dict[str, str], osm_id: str = "") -> tuple[str, str]:
    """
    Classifies a building into (facade_preset, roof_preset) based on OSM tags.
    Returns e.g. ('building_plaster', 'roof_tiles'), ('building_glass', 'roof_bitumen').
    """
    # 1. Roof preset determination
    roof_mat = tags.get("roof:material", "").strip().lower()
    if roof_mat in ("tiles", "ceramic", "clay", "slate", "shingle"):
        roof_preset = "roof_tiles"
    elif roof_mat in ("metal", "tin", "zinc", "copper", "steel"):
        roof_preset = "roof_metal"
    elif roof_mat in ("bitumen", "tar_paper", "felt", "asphalt", "rubber"):
        roof_preset = "roof_bitumen"
    elif roof_mat in ("concrete",):
        roof_preset = "building_concrete"
    elif roof_mat in ("glass",):
        roof_preset = "building_glass"
    else:
        # Default based on building function
        bldg_type = tags.get("building", "").strip().lower()
        if bldg_type in ("office", "commercial", "retail", "supermarket", "industrial", "warehouse"):
            roof_preset = "roof_bitumen"
        else:
            roof_preset = "roof_tiles"

    # 2. Facade preset determination
    facade_mat = tags.get("building:material", "").strip().lower()
    if facade_mat in ("brick", "red_brick"):
        return "building_brick", roof_preset
    if facade_mat in ("plaster", "stucco", "rendered"):
        return "building_plaster", roof_preset
    if facade_mat in ("glass", "curtain_wall"):
        return "building_concrete", roof_preset
    if facade_mat in ("stone", "sandstone", "granite", "marble", "limestone"):
        return "building_stone", roof_preset
    if facade_mat in ("concrete",):
        return "building_concrete", roof_preset
    if facade_mat in ("wood", "timber"):
        return "building_wood", roof_preset

    # 3. Infer from functional building tags
    bldg_val = tags.get("building", "").strip().lower()
    if bldg_val in ("office", "commercial", "retail", "bank", "supermarket", "department_store"):
        return "building_concrete", roof_preset
    if bldg_val in ("church", "cathedral", "monument", "historic", "castle", "civic"):
        return "building_stone", roof_preset
    if bldg_val in ("garages", "industrial", "warehouse", "transportation"):
        return "building_concrete", roof_preset
    if bldg_val in ("apartments", "residential", "house", "terrace", "detached", "dormitory"):
        return "building_plaster", roof_preset

    # 4. Fallback distribution based on deterministic hash of OSM ID
    h = 0
    for ch in osm_id:
        h = (h * 31 + ord(ch)) & 0xFFFFFFFF
    bucket = h % 10
    if bucket < 5:
        return "building_plaster", roof_preset
    elif bucket < 8:
        return "building_brick", roof_preset
    elif bucket < 9:
        return "building_stone", roof_preset
    else:
        return "building_concrete", roof_preset


def parse_building_colour(tags: dict[str, str]) -> tuple[int, int, int] | None:
    """Parses optional RGB color tint from OSM building:colour or colour tags."""
    val = tags.get("building:colour", tags.get("colour", "")).strip().lower()
    if not val:
        return None

    named_colors: dict[str, tuple[int, int, int]] = {
        "white": (245, 245, 245),
        "grey": (180, 180, 180),
        "gray": (180, 180, 180),
        "cream": (245, 235, 215),
        "beige": (245, 235, 215),
        "yellow": (230, 215, 160),
        "red": (190, 80, 70),
        "brick": (180, 80, 60),
        "brown": (140, 100, 75),
        "blue": (100, 140, 180),
        "green": (110, 150, 120),
    }
    if val in named_colors:
        return named_colors[val]

    m = re.match(r"^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$", val)
    if m:
        return int(m.group(1), 16), int(m.group(2), 16), int(m.group(3), 16)

    return None


def _clean_polygon_ccw(
    coords: Sequence[tuple[float, float]],
    min_edge_m: float = 0.05,
    collinear_tol_m: float = 0.03,
) -> list[tuple[float, float]]:
    """Orients a 2D polygon counter-clockwise and removes micro-edges and collinear points."""
    pts = [(float(p[0]), float(p[1])) for p in coords]
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-4:
        pts.pop()
    if len(pts) < 3:
        return pts

    # Remove consecutive micro-edges
    dedup: list[tuple[float, float]] = []
    for p in pts:
        if not dedup or math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) >= min_edge_m:
            dedup.append(p)
    if len(dedup) >= 2 and math.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]) < min_edge_m:
        dedup.pop()
    pts = dedup
    if len(pts) < 3:
        return pts

    # Remove nearly collinear vertices so 5-6 vertex rectangles become crisp 4-vertex quads
    changed = True
    while changed and len(pts) > 3:
        changed = False
        out: list[tuple[float, float]] = []
        m = len(pts)
        for i in range(m):
            a = pts[(i - 1) % m]
            b = pts[i]
            c = pts[(i + 1) % m]
            acx, acy = c[0] - a[0], c[1] - a[1]
            ac_len = math.hypot(acx, acy)
            if ac_len < 1e-6:
                changed = True
                continue
            perp = abs((b[0] - a[0]) * acy - (b[1] - a[1]) * acx) / ac_len
            dot_ab = (b[0] - a[0]) * acx + (b[1] - a[1]) * acy
            if perp < collinear_tol_m and -1e-4 <= dot_ab <= ac_len * ac_len + 1e-4:
                changed = True
                continue
            out.append(b)
        if len(out) < 3:
            break
        pts = out

    signed_area = 0.0
    m = len(pts)
    for i in range(m):
        j = (i + 1) % m
        signed_area += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1]
    if signed_area < 0.0:
        pts.reverse()
    return pts


def _polygon_signed_area(pts: Sequence[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    a = 0.0
    for i in range(n):
        j = (i + 1) % n
        a += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1]
    return 0.5 * a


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


def _segments_intersect_proper(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    def _ccw(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    d1 = _ccw(a1, a2, b1)
    d2 = _ccw(a1, a2, b2)
    d3 = _ccw(b1, b2, a1)
    d4 = _ccw(b1, b2, a2)
    return ((d1 > 1e-6 and d2 < -1e-6) or (d1 < -1e-6 and d2 > 1e-6)) and (
        (d3 > 1e-6 and d4 < -1e-6) or (d3 < -1e-6 and d4 > 1e-6)
    )


def _polygon_is_simple(poly: Sequence[tuple[float, float]]) -> bool:
    n = len(poly)
    if n < 3:
        return False
    for i in range(n):
        a1, a2 = poly[i], poly[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            b1, b2 = poly[j], poly[(j + 1) % n]
            if _segments_intersect_proper(a1, a2, b1, b2):
                return False
    return True


def _compute_polygon_obb(
    pts: Sequence[tuple[float, float]],
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], float, float, float, float]:
    """
    Computes the minimum-area oriented bounding box (OBB) of a 2D polygon.
    Returns (center_xy, U_long, V_short, L_long, W_short, poly_area, area_ratio).
    """
    n = len(pts)
    poly_area = abs(_polygon_signed_area(pts))
    best_area = float("inf")
    best_u = (1.0, 0.0)
    best_v = (0.0, 1.0)
    best_bounds = (0.0, 1.0, 0.0, 1.0)

    for i in range(n):
        j = (i + 1) % n
        dx = pts[j][0] - pts[i][0]
        dy = pts[j][1] - pts[i][1]
        elen = math.hypot(dx, dy)
        if elen < 1e-4:
            continue
        ux, uy = dx / elen, dy / elen
        vx, vy = -uy, ux
        us = [p[0] * ux + p[1] * uy for p in pts]
        vs = [p[0] * vx + p[1] * vy for p in pts]
        u0, u1 = min(us), max(us)
        v0, v1 = min(vs), max(vs)
        area = (u1 - u0) * (v1 - v0)
        if area < best_area:
            best_area = area
            best_u = (ux, uy)
            best_v = (vx, vy)
            best_bounds = (u0, u1, v0, v1)

    u0, u1, v0, v1 = best_bounds
    lu = max(1e-3, u1 - u0)
    lv = max(1e-3, v1 - v0)
    ux, uy = best_u
    vx, vy = best_v
    if lv > lu:
        ux, uy, vx, vy = vx, vy, -ux, -uy
        u0, u1, v0, v1 = v0, v1, -u1, -u0
        lu, lv = lv, lu

    cu = 0.5 * (u0 + u1)
    cv = 0.5 * (v0 + v1)
    cx = cu * ux + cv * vx
    cy = cu * uy + cv * vy
    area_ratio = poly_area / max(1e-4, lu * lv)
    return (cx, cy), (ux, uy), (vx, vy), lu, lv, poly_area, area_ratio


def _inset_polygon_2d(
    pts: Sequence[tuple[float, float]],
    inset_d: float,
) -> list[tuple[float, float]] | None:
    """
    Computes a miter-clamped inward offset of a CCW polygon with 1-to-1 vertex correspondence.
    Automatically shrinks `inset_d` if needed to guarantee a simple, non-inverted inner polygon
    strictly inside `pts`. Returns None if no valid inset exists.
    """
    n = len(pts)
    if n < 3 or inset_d <= 0.05:
        return None
    orig_area = _polygon_signed_area(pts)
    if orig_area <= 0.5:
        return None

    # Precompute inward unit edge normals for CCW polygon: edge (dx, dy) -> inward (-dy, dx)
    edge_in_norms: list[tuple[float, float]] = []
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        elen = math.hypot(dx, dy)
        if elen < 1e-6:
            return None
        edge_in_norms.append((-dy / elen, dx / elen))

    for scale in (1.0, 0.72, 0.50, 0.34, 0.22, 0.14):
        d = inset_d * scale
        if d < 0.12:
            break
        inset: list[tuple[float, float]] = []
        for i in range(n):
            n_prev = edge_in_norms[(i - 1) % n]
            n_next = edge_in_norms[i]
            bx = n_prev[0] + n_next[0]
            by = n_prev[1] + n_next[1]
            blen = math.hypot(bx, by)
            if blen < 1e-4:
                nx, ny = n_next
                step = d
            else:
                nx, ny = bx / blen, by / blen
                denom = max(0.35, nx * n_next[0] + ny * n_next[1])
                step = min(d / denom, d * 1.85)
            inset.append((pts[i][0] + nx * step, pts[i][1] + ny * step))

        in_area = _polygon_signed_area(inset)
        if in_area < max(0.25, 0.04 * orig_area):
            continue
        # Verify edge orientation has not flipped against original edges
        edge_ok = True
        for i in range(n):
            j = (i + 1) % n
            odx, ody = pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]
            idx, idy = inset[j][0] - inset[i][0], inset[j][1] - inset[i][1]
            if odx * idx + ody * idy <= 0.0:
                edge_ok = False
                break
        if not edge_ok:
            continue
        if not _polygon_is_simple(inset):
            continue
        if not all(_point_in_polygon_2d(q, pts) for q in inset):
            continue
        return inset
    return None


def _append_oriented_tri(
    verts: list[tuple[float, float, float]],
    tris: list[tuple[int, int, int]],
    norms: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    uv0: tuple[float, float],
    uv1: tuple[float, float],
    uv2: tuple[float, float],
    outward_hint: tuple[float, float, float],
) -> None:
    """
    Appends a single triangle oriented so its Unreal Engine (LH clockwise) front-face
    points along `outward_hint`, with an exact unit face normal.
    """
    e1x, e1y, e1z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    e2x, e2y, e2z = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
    cx = e1y * e2z - e1z * e2y
    cy = e1z * e2x - e1x * e2z
    cz = e1x * e2y - e1y * e2x
    clen = math.sqrt(cx * cx + cy * cy + cz * cz)
    if clen < 1e-7:
        return
    nx, ny, nz = cx / clen, cy / clen, cz / clen
    dot_hint = nx * outward_hint[0] + ny * outward_hint[1] + nz * outward_hint[2]
    if dot_hint >= 0.0:
        # RH cross aligns with outward_hint -> flip winding so Unreal LH front-face faces outward
        out_n = (nx, ny, nz)
        base = len(verts)
        verts.extend([p0, p2, p1])
        norms.extend([out_n, out_n, out_n])
        uvs.extend([uv0, uv2, uv1])
        tris.append((base, base + 1, base + 2))
    else:
        # RH cross already opposite to outward_hint -> (p0, p1, p2) is Unreal LH front-facing
        out_n = (-nx, -ny, -nz)
        base = len(verts)
        verts.extend([p0, p1, p2])
        norms.extend([out_n, out_n, out_n])
        uvs.extend([uv0, uv1, uv2])
        tris.append((base, base + 1, base + 2))


def _append_sloped_roof_face(
    roof_verts: list[tuple[float, float, float]],
    roof_tris: list[tuple[int, int, int]],
    roof_norms: list[tuple[float, float, float]],
    roof_uvs: list[tuple[float, float]],
    pts_3d: Sequence[tuple[float, float, float]],
    eave_dir_xy: tuple[float, float],
    origin_3d: tuple[float, float, float],
    tile_scale: float = 3.5,
) -> None:
    """
    Emits a convex 3D sloped roof triangle or quad with tile UVs aligned horizontally
    along the eave (`u`) and running down-slope (`v`), facing skyward (+Z).
    """
    if len(pts_3d) < 3:
        return
    # Compute face plane normal pointing skyward (+Z)
    p0, p1, p2 = pts_3d[0], pts_3d[1], pts_3d[2]
    e1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
    e2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
    nx = e1[1] * e2[2] - e1[2] * e2[1]
    ny = e1[2] * e2[0] - e1[0] * e2[2]
    nz = e1[0] * e2[1] - e1[1] * e2[0]
    nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
    if nlen < 1e-7:
        return
    nx, ny, nz = nx / nlen, ny / nlen, nz / nlen
    if nz < 0.0:
        nx, ny, nz = -nx, -ny, -nz
    out_hint = (nx, ny, max(0.05, nz))

    ex, ey = eave_dir_xy
    elen = math.hypot(ex, ey)
    if elen < 1e-6:
        ex, ey = 1.0, 0.0
    else:
        ex, ey = ex / elen, ey / elen

    # Upslope unit vector perpendicular to eave (ex, ey, 0) lying in the roof plane
    sx = ny * 0.0 - nz * ey
    sy = nz * ex - nx * 0.0
    sz = nx * ey - ny * ex
    slen = math.sqrt(sx * sx + sy * sy + sz * sz)
    if slen < 1e-6:
        sx, sy, sz = -ey, ex, 0.0
    else:
        sx, sy, sz = sx / slen, sy / slen, sz / slen
        if sz < 0.0:
            sx, sy, sz = -sx, -sy, -sz

    ox, oy, oz = origin_3d
    face_uvs: list[tuple[float, float]] = []
    for p in pts_3d:
        dx, dy, dz = p[0] - ox, p[1] - oy, p[2] - oz
        u = (dx * ex + dy * ey) / tile_scale
        # Negative upslope -> tile courses step downward from ridge (v=0) toward eave (v>0)
        v = -(dx * sx + dy * sy + dz * sz) / tile_scale
        face_uvs.append((u, v))

    for k in range(1, len(pts_3d) - 1):
        _append_oriented_tri(
            roof_verts,
            roof_tris,
            roof_norms,
            roof_uvs,
            pts_3d[0],
            pts_3d[k],
            pts_3d[k + 1],
            face_uvs[0],
            face_uvs[k],
            face_uvs[k + 1],
            out_hint,
        )


def _append_gable_wall_tri(
    wall_verts: list[tuple[float, float, float]],
    wall_tris: list[tuple[int, int, int]],
    wall_norms: list[tuple[float, float, float]],
    wall_uvs: list[tuple[float, float]],
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p_apex: tuple[float, float, float],
    base_z: float,
    anc_x: float,
    anc_y: float,
    uv_tile_u: float,
    uv_floor_height: float,
) -> None:
    """Emits a vertical gable end triangle into the wall mesh with continuous facade UVs."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    elen = math.hypot(dx, dy)
    if elen < 1e-4:
        return
    tx, ty = dx / elen, dy / elen
    out_hint = (ty, -tx, 0.0)

    def _wall_uv(p: tuple[float, float, float]) -> tuple[float, float]:
        u = ((p[0] - anc_x) * tx + (p[1] - anc_y) * ty) / uv_tile_u
        v = -(p[2] - base_z) / uv_floor_height
        return (u, v)

    _append_oriented_tri(
        wall_verts,
        wall_tris,
        wall_norms,
        wall_uvs,
        p0,
        p1,
        p_apex,
        _wall_uv(p0),
        _wall_uv(p1),
        _wall_uv(p_apex),
        out_hint,
    )


def _compute_roof_height(
    roof_shape: str,
    short_span: float,
    total_span: float,
    eff_min_h: float,
    explicit_roof_height: float | None = None,
) -> float:
    """Computes realistic architectural roof rise (meters) for a given roof shape and span."""
    if roof_shape in ("", "flat"):
        return 0.0

    # Dedicated roof-only building:part stacked above a lower tier (e.g. min_h=18m, h=22m)
    is_roof_only_part = eff_min_h > 0.5 and total_span <= 5.8

    if explicit_roof_height is not None and explicit_roof_height > 0.2:
        max_h = total_span if is_roof_only_part else max(0.0, total_span - 2.4)
        return min(explicit_roof_height, max_h)

    if is_roof_only_part:
        return total_span

    if total_span < 2.2:
        return 0.0

    # Natural pitch ratios by architectural form (clamped so walls retain at least 1 story)
    w = max(2.0, short_span)
    if roof_shape == "mansard":
        raw = min(max(2.6, 0.24 * w), 4.2)
        cap = 0.36 * total_span
    elif roof_shape in ("gabled", "jerkinhead", "gambrel"):
        raw = min(max(2.2, 0.32 * w), 5.6)
        cap = 0.42 * total_span
    elif roof_shape in ("hipped", "half-hipped"):
        raw = min(max(2.0, 0.28 * w), 5.0)
        cap = 0.38 * total_span
    elif roof_shape == "pyramidal":
        raw = min(max(2.4, 0.38 * w), 6.5)
        cap = 0.45 * total_span
    elif roof_shape in ("dome", "onion"):
        raw = min(max(2.5, 0.42 * w), 8.0)
        cap = 0.48 * total_span
    elif roof_shape in ("vault", "round"):
        raw = min(max(1.8, 0.26 * w), 4.5)
        cap = 0.36 * total_span
    elif roof_shape == "skillion":
        raw = min(max(1.4, 0.18 * w), 3.6)
        cap = 0.30 * total_span
    else:
        return 0.0

    min_wall_h = 2.6 if eff_min_h <= 0.5 and total_span >= 4.2 else 0.0
    return max(0.0, min(raw, cap, total_span - min_wall_h))


def _emit_flat_cap(
    roof_verts: list[tuple[float, float, float]],
    roof_tris: list[tuple[int, int, int]],
    roof_norms: list[tuple[float, float, float]],
    roof_uvs: list[tuple[float, float]],
    poly_2d: Sequence[tuple[float, float]],
    z: float,
    roof_scale: float = 5.0,
) -> None:
    tris_2d = triangulate_polygon_2d(poly_2d)
    if not tris_2d:
        return
    base = len(roof_verts)
    for p in poly_2d:
        roof_verts.append((p[0], p[1], z))
        roof_norms.append((0.0, 0.0, 1.0))
        roof_uvs.append((p[0] / roof_scale, p[1] / roof_scale))
    for tri in tris_2d:
        roof_tris.append((base + tri[0], base + tri[2], base + tri[1]))


def _emit_inset_pitched_shell(
    roof_verts: list[tuple[float, float, float]],
    roof_tris: list[tuple[int, int, int]],
    roof_norms: list[tuple[float, float, float]],
    roof_uvs: list[tuple[float, float]],
    poly: Sequence[tuple[float, float]],
    z_eave: float,
    z_top: float,
    inset_d: float,
    tile_scale: float = 3.5,
    two_tier: bool = False,
    flat_cap_target: tuple[list, list, list, list] | None = None,
) -> bool:
    """
    Emits a watertight sloped roof skirt around ANY simple polygon (including L/U/courtyard)
    rising from `poly` at `z_eave` to an inward-offset inner polygon at `z_top`, plus a top cap.
    When `two_tier=True` (mansard), builds a steep lower skirt (84% height) + gentle upper crown,
    and routes the horizontal flat top deck to `flat_cap_target` (if provided) so clay/slate
    pantiles stay strictly on sloped planes while the horizontal top deck uses flat roof material.
    """
    inner = _inset_polygon_2d(poly, inset_d)
    if inner is None:
        return False
    cap_v, cap_t, cap_n, cap_uv = (
        flat_cap_target if flat_cap_target is not None else (roof_verts, roof_tris, roof_norms, roof_uvs)
    )
    cap_scale = 5.0 if flat_cap_target is not None else tile_scale
    n = len(poly)
    if two_tier:
        z_knee = z_eave + 0.84 * (z_top - z_eave)
        inner2 = _inset_polygon_2d(inner, inset_d * 0.55)
        for i in range(n):
            j = (i + 1) % n
            p0 = (poly[i][0], poly[i][1], z_eave)
            p1 = (poly[j][0], poly[j][1], z_eave)
            q1 = (inner[j][0], inner[j][1], z_knee)
            q0 = (inner[i][0], inner[i][1], z_knee)
            eave_dir = (p1[0] - p0[0], p1[1] - p0[1])
            _append_sloped_roof_face(roof_verts, roof_tris, roof_norms, roof_uvs, [p0, p1, q1, q0], eave_dir, p0, tile_scale)
        if inner2 is not None:
            for i in range(n):
                j = (i + 1) % n
                p0 = (inner[i][0], inner[i][1], z_knee)
                p1 = (inner[j][0], inner[j][1], z_knee)
                q1 = (inner2[j][0], inner2[j][1], z_top)
                q0 = (inner2[i][0], inner2[i][1], z_top)
                eave_dir = (p1[0] - p0[0], p1[1] - p0[1])
                _append_sloped_roof_face(roof_verts, roof_tris, roof_norms, roof_uvs, [p0, p1, q1, q0], eave_dir, p0, tile_scale)
            _emit_flat_cap(cap_v, cap_t, cap_n, cap_uv, inner2, z_top, roof_scale=cap_scale)
        else:
            _emit_flat_cap(cap_v, cap_t, cap_n, cap_uv, inner, z_knee, roof_scale=cap_scale)
        return True

    for i in range(n):
        j = (i + 1) % n
        p0 = (poly[i][0], poly[i][1], z_eave)
        p1 = (poly[j][0], poly[j][1], z_eave)
        q1 = (inner[j][0], inner[j][1], z_top)
        q0 = (inner[i][0], inner[i][1], z_top)
        eave_dir = (p1[0] - p0[0], p1[1] - p0[1])
        _append_sloped_roof_face(roof_verts, roof_tris, roof_norms, roof_uvs, [p0, p1, q1, q0], eave_dir, p0, tile_scale)
    _emit_flat_cap(cap_v, cap_t, cap_n, cap_uv, inner, z_top, roof_scale=cap_scale)
    return True


def _quad_ridge_edges(
    quad: Sequence[tuple[float, float]],
    across: bool = False,
) -> tuple[int, int, int, int]:
    """
    For a CCW 4-vertex quad [0, 1, 2, 3], returns indices `(a0, a1, b0, b1)` such that
    edges `(a0->a1)` and `(b0->b1)` are the two eave edges (opposite sides of the ridge),
    and `(a1->b0)` and `(b1->a0)` are the two gable/hip end edges.
    By default eaves are the longer pair of opposite edges; if `across=True`, they are the shorter pair.
    """
    e01 = math.hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1])
    e12 = math.hypot(quad[2][0] - quad[1][0], quad[2][1] - quad[1][1])
    e23 = math.hypot(quad[3][0] - quad[2][0], quad[3][1] - quad[2][1])
    e30 = math.hypot(quad[0][0] - quad[3][0], quad[0][1] - quad[3][1])
    pair_02 = 0.5 * (e01 + e23)
    pair_13 = 0.5 * (e12 + e30)
    use_02 = (pair_02 >= pair_13) if not across else (pair_02 < pair_13)
    if use_02:
        return 0, 1, 2, 3
    return 1, 2, 3, 0


def _build_3d_roof_geometry(
    poly: Sequence[tuple[float, float]],
    roof_shape: str,
    z_eave: float,
    z_top: float,
    base_z: float,
    anc_x: float,
    anc_y: float,
    uv_tile_u: float,
    uv_floor_height: float,
    wall_verts: list[tuple[float, float, float]],
    wall_tris: list[tuple[int, int, int]],
    wall_norms: list[tuple[float, float, float]],
    wall_uvs: list[tuple[float, float]],
    roof_verts: list[tuple[float, float, float]],
    roof_tris: list[tuple[int, int, int]],
    roof_norms: list[tuple[float, float, float]],
    roof_uvs: list[tuple[float, float]],
    roof_orientation: str = "",
    flat_cap_target: tuple[list, list, list, list] | None = None,
) -> bool:
    """
    Builds watertight 3D pitched/mansard/hipped/pyramidal/dome/vault roof geometry from
    `z_eave` to `z_top`. Any vertical gable/vault end walls are appended into `wall_*`
    with continuous facade UVs. Returns True if 3D roof geometry was emitted, else False.
    """
    roof_h = z_top - z_eave
    if roof_h < 0.30 or len(poly) < 3:
        return False

    (cx, cy), U, V, L, W, poly_area, area_ratio = _compute_polygon_obb(poly)
    across = roof_orientation.strip().lower() == "across"
    is_quad = len(poly) == 4 and area_ratio >= 0.80
    tile_scale = 3.5

    # 1. Mansard (works natively on ANY simple polygon, including L/U/courtyard blocks)
    if roof_shape == "mansard":
        inset_d = min(max(1.0, 0.22 * W), 2.2)
        return _emit_inset_pitched_shell(
            roof_verts, roof_tris, roof_norms, roof_uvs,
            poly, z_eave, z_top, inset_d=inset_d, tile_scale=tile_scale,
            two_tier=True, flat_cap_target=flat_cap_target,
        )

    # 2. Gabled / Jerkinhead / Gambrel
    if roof_shape in ("gabled", "jerkinhead", "gambrel"):
        if is_quad:
            a0, a1, b0, b1 = _quad_ridge_edges(poly, across=across)
            pa0 = (poly[a0][0], poly[a0][1], z_eave)
            pa1 = (poly[a1][0], poly[a1][1], z_eave)
            pb0 = (poly[b0][0], poly[b0][1], z_eave)
            pb1 = (poly[b1][0], poly[b1][1], z_eave)
            # Midpoints of the two gable ends (b1->a0) and (a1->b0)
            r0 = (0.5 * (pb1[0] + pa0[0]), 0.5 * (pb1[1] + pa0[1]), z_top)
            r1 = (0.5 * (pa1[0] + pb0[0]), 0.5 * (pa1[1] + pb0[1]), z_top)

            if roof_shape == "jerkinhead":
                # Clipped gable: pull ridge endpoints inward 15% and add top hip facets
                rdx, rdy = r1[0] - r0[0], r1[1] - r0[1]
                r0_in = (r0[0] + 0.15 * rdx, r0[1] + 0.15 * rdy, z_top)
                r1_in = (r1[0] - 0.15 * rdx, r1[1] - 0.15 * rdy, z_top)
                z_clip = z_eave + 0.65 * roof_h
                g0_l = (0.65 * pb1[0] + 0.35 * r0[0], 0.65 * pb1[1] + 0.35 * r0[1], z_clip)
                g0_r = (0.65 * pa0[0] + 0.35 * r0[0], 0.65 * pa0[1] + 0.35 * r0[1], z_clip)
                g1_l = (0.65 * pa1[0] + 0.35 * r1[0], 0.65 * pa1[1] + 0.35 * r1[1], z_clip)
                g1_r = (0.65 * pb0[0] + 0.35 * r1[0], 0.65 * pb0[1] + 0.35 * r1[1], z_clip)
                # Two main slopes
                _append_sloped_roof_face(roof_verts, roof_tris, roof_norms, roof_uvs, [pa0, pa1, g1_l, r1_in], (pa1[0] - pa0[0], pa1[1] - pa0[1]), pa0, tile_scale)
                _append_sloped_roof_face(roof_verts, roof_tris, roof_norms, roof_uvs, [pa0, r1_in, r0_in, g0_r], (pa1[0] - pa0[0], pa1[1] - pa0[1]), pa0, tile_scale)
                _append_sloped_roof_face(roof_verts, roof_tris, roof_norms, roof_uvs, [pb0, pb1, g0_l, r0_in], (pb1[0] - pb0[0], pb1[1] - pb0[1]), pb0, tile_scale)
                _append_sloped_roof_face(roof_verts, roof_tris, roof_norms, roof_uvs, [pb0, r0_in, r1_in, g1_r], (pb1[0] - pb0[0], pb1[1] - pb0[1]), pb0, tile_scale)
                # Clipped hip triangles at both ends
                _append_sloped_roof_face(roof_verts, roof_tris, roof_norms, roof_uvs, [g0_l, g0_r, r0_in], (g0_r[0] - g0_l[0], g0_r[1] - g0_l[1]), g0_l, tile_scale)
                _append_sloped_roof_face(roof_verts, roof_tris, roof_norms, roof_uvs, [g1_l, g1_r, r1_in], (g1_r[0] - g1_l[0], g1_r[1] - g1_l[1]), g1_l, tile_scale)
                # Trapezoidal lower gable walls
                _append_gable_wall_tri(wall_verts, wall_tris, wall_norms, wall_uvs, pb1, pa0, g0_r, base_z, anc_x, anc_y, uv_tile_u, uv_floor_height)
                _append_gable_wall_tri(wall_verts, wall_tris, wall_norms, wall_uvs, pb1, g0_r, g0_l, base_z, anc_x, anc_y, uv_tile_u, uv_floor_height)
                _append_gable_wall_tri(wall_verts, wall_tris, wall_norms, wall_uvs, pa1, pb0, g1_r, base_z, anc_x, anc_y, uv_tile_u, uv_floor_height)
                _append_gable_wall_tri(wall_verts, wall_tris, wall_norms, wall_uvs, pa1, g1_r, g1_l, base_z, anc_x, anc_y, uv_tile_u, uv_floor_height)
                return True

            # Standard 2-slope gabled roof + 2 gable end wall triangles
            _append_sloped_roof_face(
                roof_verts, roof_tris, roof_norms, roof_uvs,
                [pa0, pa1, r1, r0], (pa1[0] - pa0[0], pa1[1] - pa0[1]), pa0, tile_scale,
            )
            _append_sloped_roof_face(
                roof_verts, roof_tris, roof_norms, roof_uvs,
                [pb0, pb1, r0, r1], (pb1[0] - pb0[0], pb1[1] - pb0[1]), pb0, tile_scale,
            )
            _append_gable_wall_tri(wall_verts, wall_tris, wall_norms, wall_uvs, pb1, pa0, r0, base_z, anc_x, anc_y, uv_tile_u, uv_floor_height)
            _append_gable_wall_tri(wall_verts, wall_tris, wall_norms, wall_uvs, pa1, pb0, r1, base_z, anc_x, anc_y, uv_tile_u, uv_floor_height)
            return True

        # Complex/concave L/U/courtyard footprint -> watertight inward-inset pitched shell
        inset_d = min(max(1.5, 0.45 * W), 7.5)
        return _emit_inset_pitched_shell(
            roof_verts, roof_tris, roof_norms, roof_uvs,
            poly, z_eave, z_top, inset_d=inset_d, tile_scale=tile_scale,
            two_tier=False, flat_cap_target=None,
        )

    # 3. Hipped / Half-hipped
    if roof_shape in ("hipped", "half-hipped"):
        if is_quad:
            a0, a1, b0, b1 = _quad_ridge_edges(poly, across=across)
            pa0 = (poly[a0][0], poly[a0][1], z_eave)
            pa1 = (poly[a1][0], poly[a1][1], z_eave)
            pb0 = (poly[b0][0], poly[b0][1], z_eave)
            pb1 = (poly[b1][0], poly[b1][1], z_eave)
            m0 = (0.5 * (pb1[0] + pa0[0]), 0.5 * (pb1[1] + pa0[1]))
            m1 = (0.5 * (pa1[0] + pb0[0]), 0.5 * (pa1[1] + pb0[1]))
            span_l = math.hypot(m1[0] - m0[0], m1[1] - m0[1])
            span_w = 0.5 * (
                math.hypot(pb1[0] - pa0[0], pb1[1] - pa0[1])
                + math.hypot(pa1[0] - pb0[0], pa1[1] - pb0[1])
            )
            if span_l <= span_w * 1.12 or span_l < 1.0:
                apex = (0.5 * (m0[0] + m1[0]), 0.5 * (m0[1] + m1[1]), z_top)
                for p_s, p_e in ((pa0, pa1), (pa1, pb0), (pb0, pb1), (pb1, pa0)):
                    _append_sloped_roof_face(
                        roof_verts, roof_tris, roof_norms, roof_uvs,
                        [p_s, p_e, apex], (p_e[0] - p_s[0], p_e[1] - p_s[1]), p_s, tile_scale,
                    )
            else:
                pull = min(0.45 * span_w, 0.36 * span_l)
                t = pull / span_l
                r0 = (m0[0] + t * (m1[0] - m0[0]), m0[1] + t * (m1[1] - m0[1]), z_top)
                r1 = (m1[0] - t * (m1[0] - m0[0]), m1[1] - t * (m1[1] - m0[1]), z_top)
                _append_sloped_roof_face(roof_verts, roof_tris, roof_norms, roof_uvs, [pa0, pa1, r1, r0], (pa1[0] - pa0[0], pa1[1] - pa0[1]), pa0, tile_scale)
                _append_sloped_roof_face(roof_verts, roof_tris, roof_norms, roof_uvs, [pb0, pb1, r0, r1], (pb1[0] - pb0[0], pb1[1] - pb0[1]), pb0, tile_scale)
                _append_sloped_roof_face(roof_verts, roof_tris, roof_norms, roof_uvs, [pa1, pb0, r1], (pb0[0] - pa1[0], pb0[1] - pa1[1]), pa1, tile_scale)
                _append_sloped_roof_face(roof_verts, roof_tris, roof_norms, roof_uvs, [pb1, pa0, r0], (pa0[0] - pb1[0], pa0[1] - pb1[1]), pb1, tile_scale)
            return True

        inset_d = min(max(1.5, 0.44 * W), 7.0)
        return _emit_inset_pitched_shell(
            roof_verts, roof_tris, roof_norms, roof_uvs,
            poly, z_eave, z_top, inset_d=inset_d, tile_scale=tile_scale,
            two_tier=False, flat_cap_target=None,
        )

    # 4. Pyramidal
    if roof_shape == "pyramidal":
        cent = (sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly))
        # Star-shaped check: centroid strictly inside and every edge faces centroid (CCW)
        star_ok = _point_in_polygon_2d(cent, poly)
        if star_ok:
            for i in range(len(poly)):
                p0 = poly[i]
                p1 = poly[(i + 1) % len(poly)]
                if (p1[0] - p0[0]) * (cent[1] - p0[1]) - (p1[1] - p0[1]) * (cent[0] - p0[0]) <= 1e-4:
                    star_ok = False
                    break
        if star_ok:
            apex = (cent[0], cent[1], z_top)
            for i in range(len(poly)):
                p0 = (poly[i][0], poly[i][1], z_eave)
                p1 = (poly[(i + 1) % len(poly)][0], poly[(i + 1) % len(poly)][1], z_eave)
                _append_sloped_roof_face(
                    roof_verts, roof_tris, roof_norms, roof_uvs,
                    [p0, p1, apex], (p1[0] - p0[0], p1[1] - p0[1]), p0, tile_scale,
                )
            return True
        inset_d = min(max(1.2, 0.36 * W), 3.2)
        return _emit_inset_pitched_shell(
            roof_verts, roof_tris, roof_norms, roof_uvs,
            poly, z_eave, z_top, inset_d=inset_d, tile_scale=tile_scale, two_tier=False,
        )

    # 5. Dome / Onion
    if roof_shape in ("dome", "onion"):
        cent = (sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly))
        star_ok = _point_in_polygon_2d(cent, poly)
        if star_ok:
            for i in range(len(poly)):
                p0 = poly[i]
                p1 = poly[(i + 1) % len(poly)]
                if (p1[0] - p0[0]) * (cent[1] - p0[1]) - (p1[1] - p0[1]) * (cent[0] - p0[0]) <= 1e-4:
                    star_ok = False
                    break
        if star_ok:
            # 4 latitude rings from eave (0 deg) to apex (90 deg)
            angles = [0.0, math.radians(28.0), math.radians(54.0), math.radians(74.0)]
            rings: list[list[tuple[float, float, float]]] = []
            for ang in angles:
                rad_scale = math.cos(ang)
                zr = z_eave + roof_h * math.sin(ang)
                ring = [
                    (cent[0] + (p[0] - cent[0]) * rad_scale, cent[1] + (p[1] - cent[1]) * rad_scale, zr)
                    for p in poly
                ]
                rings.append(ring)
            n = len(poly)
            for r_idx in range(len(rings) - 1):
                r_lo = rings[r_idx]
                r_hi = rings[r_idx + 1]
                for i in range(n):
                    j = (i + 1) % n
                    p0, p1 = r_lo[i], r_lo[j]
                    q1, q0 = r_hi[j], r_hi[i]
                    _append_sloped_roof_face(
                        roof_verts, roof_tris, roof_norms, roof_uvs,
                        [p0, p1, q1, q0], (p1[0] - p0[0], p1[1] - p0[1]), p0, tile_scale,
                    )
            apex = (cent[0], cent[1], z_top)
            top_ring = rings[-1]
            for i in range(n):
                j = (i + 1) % n
                p0, p1 = top_ring[i], top_ring[j]
                _append_sloped_roof_face(
                    roof_verts, roof_tris, roof_norms, roof_uvs,
                    [p0, p1, apex], (p1[0] - p0[0], p1[1] - p0[1]), p0, tile_scale,
                )
            return True
        inset_d = min(max(1.2, 0.30 * W), 2.8)
        return _emit_inset_pitched_shell(
            roof_verts, roof_tris, roof_norms, roof_uvs,
            poly, z_eave, z_top, inset_d=inset_d, tile_scale=tile_scale, two_tier=True,
        )

    # 6. Barrel Vault / Round
    if roof_shape in ("vault", "round"):
        if is_quad:
            a0, a1, b0, b1 = _quad_ridge_edges(poly, across=across)
            pa0, pa1 = poly[a0], poly[a1]
            pb0, pb1 = poly[b0], poly[b1]
            # 6 arch ribs across the width from eave A (t=0) to eave B (t=1)
            n_segs = 6
            ribs_0: list[tuple[float, float, float]] = []
            ribs_1: list[tuple[float, float, float]] = []
            for k in range(n_segs + 1):
                t = k / n_segs
                z_k = z_eave + roof_h * math.sin(math.pi * t)
                ribs_0.append((pa0[0] + t * (pb1[0] - pa0[0]), pa0[1] + t * (pb1[1] - pa0[1]), z_k))
                ribs_1.append((pa1[0] + t * (pb0[0] - pa1[0]), pa1[1] + t * (pb0[1] - pa1[1]), z_k))
            eave_dir = (pa1[0] - pa0[0], pa1[1] - pa0[1])
            for k in range(n_segs):
                _append_sloped_roof_face(
                    roof_verts, roof_tris, roof_norms, roof_uvs,
                    [ribs_0[k], ribs_1[k], ribs_1[k + 1], ribs_0[k + 1]],
                    eave_dir, ribs_0[0], tile_scale,
                )
            # Close both arched vault end walls into wall mesh
            c0 = (0.5 * (pa0[0] + pb1[0]), 0.5 * (pa0[1] + pb1[1]), z_eave)
            c1 = (0.5 * (pa1[0] + pb0[0]), 0.5 * (pa1[1] + pb0[1]), z_eave)
            for k in range(n_segs):
                # End 0 faces outward along edge (pb1 -> pa0)
                _append_gable_wall_tri(wall_verts, wall_tris, wall_norms, wall_uvs, c0, ribs_0[k], ribs_0[k + 1], base_z, anc_x, anc_y, uv_tile_u, uv_floor_height)
                # End 1 faces outward along edge (pa1 -> pb0)
                _append_gable_wall_tri(wall_verts, wall_tris, wall_norms, wall_uvs, c1, ribs_1[k + 1], ribs_1[k], base_z, anc_x, anc_y, uv_tile_u, uv_floor_height)
            return True

        inset_d = min(max(1.0, 0.25 * W), 2.4)
        return _emit_inset_pitched_shell(
            roof_verts, roof_tris, roof_norms, roof_uvs,
            poly, z_eave, z_top, inset_d=inset_d, tile_scale=tile_scale, two_tier=True,
        )

    # 7. Skillion (single-slope lean-to roof)
    if roof_shape == "skillion" and is_quad:
        a0, a1, b0, b1 = _quad_ridge_edges(poly, across=across)
        pa0 = (poly[a0][0], poly[a0][1], z_eave)
        pa1 = (poly[a1][0], poly[a1][1], z_eave)
        pb0_lo = (poly[b0][0], poly[b0][1], z_eave)
        pb1_lo = (poly[b1][0], poly[b1][1], z_eave)
        pb0_hi = (poly[b0][0], poly[b0][1], z_top)
        pb1_hi = (poly[b1][0], poly[b1][1], z_top)
        _append_sloped_roof_face(
            roof_verts, roof_tris, roof_norms, roof_uvs,
            [pa0, pa1, pb0_hi, pb1_hi], (pa1[0] - pa0[0], pa1[1] - pa0[1]), pa0, tile_scale,
        )
        # Tall back wall + two sloped side triangles
        _append_gable_wall_tri(wall_verts, wall_tris, wall_norms, wall_uvs, pb0_lo, pb1_lo, pb1_hi, base_z, anc_x, anc_y, uv_tile_u, uv_floor_height)
        _append_gable_wall_tri(wall_verts, wall_tris, wall_norms, wall_uvs, pb0_lo, pb1_hi, pb0_hi, base_z, anc_x, anc_y, uv_tile_u, uv_floor_height)
        _append_gable_wall_tri(wall_verts, wall_tris, wall_norms, wall_uvs, pa1, pb0_lo, pb0_hi, base_z, anc_x, anc_y, uv_tile_u, uv_floor_height)
        _append_gable_wall_tri(wall_verts, wall_tris, wall_norms, wall_uvs, pb1_lo, pa0, pb1_hi, base_z, anc_x, anc_y, uv_tile_u, uv_floor_height)
        return True

    return False


def extrude_building_mesh_multislot(
    footprint_coords: Sequence[tuple[float, float]],
    height: float,
    base_z: float = 0.0,
    min_height: float = 0.0,
    uv_tile_u: float = 4.0,
    uv_floor_height: float = 3.5,
    include_roof: bool = True,
    uv_anchor_xy: tuple[float, float] | None = None,
    roof_shape: str = "flat",
    roof_height: float | None = None,
    roof_orientation: str = "",
    foundation_depth_m: float = 0.0,
    hole_coords: Sequence[Sequence[tuple[float, float]]] | None = None,
) -> dict[str, tuple[list[tuple[float, float, float]], list[tuple[int, int, int]], list[tuple[float, float, float]], list[tuple[float, float]]]]:
    """
    Extrudes a 2D polygonal footprint (with optional courtyard inner holes) into separate
    vertical facade walls (outer + inward-facing courtyard walls), 3D roof
    (flat, gabled, hipped, mansard, pyramidal, dome, vault, jerkinhead, skillion),
    and (when min_height > 0.05) downward-facing underside/soffit meshes.
    Returns a dict with 'walls', 'roofs', and 'soffits' keys, each containing
    (vertices, triangles, normals, uvs).
    Vertical facade UVs are modular per-story aligned to elevation above base_z so stacked
    multi-part buildings keep continuous window/floor grids.
    Sloped roof UVs run horizontally along eaves and down-slope; flat roofs use 5m planar UVs.
    """
    empty = ([], [], [], [])
    if len(footprint_coords) < 3:
        return {"walls": empty, "roofs": empty, "soffits": empty}

    eff_min_h = max(0.0, float(min_height))
    eff_top_h = max(eff_min_h + 0.5, float(height))
    z_bottom = base_z + eff_min_h
    z_top = base_z + eff_top_h

    clean_poly = _clean_polygon_ccw(footprint_coords)
    n = len(clean_poly)
    if n < 3:
        return {"walls": empty, "roofs": empty, "soffits": empty}

    # Clean courtyard inner holes into CW winding (opposite of outer CCW) so walls face
    # inward into the open courtyard and bridge-stitching triangulates cleanly.
    clean_holes_cw: list[list[tuple[float, float]]] = []
    if hole_coords:
        for h_raw in hole_coords:
            h_ccw = _clean_polygon_ccw(h_raw)
            if len(h_ccw) >= 3 and abs(_polygon_signed_area(h_ccw)) >= 1.0:
                clean_holes_cw.append(list(reversed(h_ccw)))

    shape_norm = (roof_shape or "flat").strip().lower()
    # Keep courtyard-ring buildings flat-capped with exact hole cutouts so pitched roofs
    # never bridge across open courtyards.
    if clean_holes_cw:
        shape_norm = "flat"
    roof_h = 0.0
    if include_roof and shape_norm not in ("", "flat"):
        _, _, _, _, short_w, _, _ = _compute_polygon_obb(clean_poly)
        roof_h = _compute_roof_height(
            shape_norm,
            short_span=short_w,
            total_span=eff_top_h - eff_min_h,
            eff_min_h=eff_min_h,
            explicit_roof_height=roof_height,
        )
    z_eave = z_top - roof_h
    eff_eave_h = eff_top_h - roof_h

    # Anchor horizontal wall UVs to the building-group centroid (or footprint centroid)
    # projected along each wall's unit tangent so stacked building:parts and carved
    # portal piers/upper spans align their window columns seamlessly regardless of
    # polygon starting vertex or perpendicular facade setback.
    if uv_anchor_xy is not None:
        anc_x, anc_y = uv_anchor_xy
    else:
        anc_x = sum(p[0] for p in clean_poly) / n
        anc_y = sum(p[1] for p in clean_poly) / n

    wall_verts: list[tuple[float, float, float]] = []
    wall_tris: list[tuple[int, int, int]] = []
    wall_norms: list[tuple[float, float, float]] = []
    wall_uvs: list[tuple[float, float]] = []

    roof_verts: list[tuple[float, float, float]] = []
    roof_tris: list[tuple[int, int, int]] = []
    roof_norms: list[tuple[float, float, float]] = []
    roof_uvs: list[tuple[float, float]] = []

    flat_cap_verts: list[tuple[float, float, float]] = []
    flat_cap_tris: list[tuple[int, int, int]] = []
    flat_cap_norms: list[tuple[float, float, float]] = []
    flat_cap_uvs: list[tuple[float, float]] = []

    # -------------------------------------------------------------------------
    # 1. Build 3D Pitched Roof (if non-flat); fallback cleanly to flat if degenerate
    # -------------------------------------------------------------------------
    built_3d_roof = False
    if include_roof and roof_h >= 0.30:
        built_3d_roof = _build_3d_roof_geometry(
            clean_poly,
            roof_shape=shape_norm,
            z_eave=z_eave,
            z_top=z_top,
            base_z=base_z,
            anc_x=anc_x,
            anc_y=anc_y,
            uv_tile_u=uv_tile_u,
            uv_floor_height=uv_floor_height,
            wall_verts=wall_verts,
            wall_tris=wall_tris,
            wall_norms=wall_norms,
            wall_uvs=wall_uvs,
            roof_verts=roof_verts,
            roof_tris=roof_tris,
            roof_norms=roof_norms,
            roof_uvs=roof_uvs,
            roof_orientation=roof_orientation,
            flat_cap_target=(flat_cap_verts, flat_cap_tris, flat_cap_norms, flat_cap_uvs),
        )
        if not built_3d_roof:
            z_eave = z_top
            eff_eave_h = eff_top_h

    # -------------------------------------------------------------------------
    # 2. Extrude Vertical Facade Walls (outer CCW ring + inner CW courtyard rings)
    # -------------------------------------------------------------------------
    # Extend ground-level buildings slightly below base_z when foundation_depth_m > 0
    # so sloped terrain never reveals a gap under the downhill facade.
    eff_found = float(foundation_depth_m) if (eff_min_h <= 0.05 and foundation_depth_m > 0.0) else 0.0
    z_wall_bottom = z_bottom - eff_found
    if z_eave - z_wall_bottom > 0.05:
        v0 = -(eff_min_h - eff_found) / uv_floor_height
        v1 = -eff_eave_h / uv_floor_height
        wall_rings: list[Sequence[tuple[float, float]]] = [clean_poly] + list(clean_holes_cw)
        for ring in wall_rings:
            rn = len(ring)
            for i in range(rn):
                j = (i + 1) % rn
                p0 = ring[i]
                p1 = ring[j]

                dx = p1[0] - p0[0]
                dy = p1[1] - p0[1]
                edge_len = math.hypot(dx, dy)
                if edge_len < 1e-4:
                    continue

                tx = dx / edge_len
                ty = dy / edge_len
                nx = ty
                ny = -tx
                nz = 0.0

                v_base = len(wall_verts)
                v_bl = (p0[0], p0[1], z_wall_bottom)
                v_br = (p1[0], p1[1], z_wall_bottom)
                v_tr = (p1[0], p1[1], z_eave)
                v_tl = (p0[0], p0[1], z_eave)

                wall_verts.extend([v_bl, v_br, v_tr, v_tl])
                wall_norms.extend([(nx, ny, nz)] * 4)

                u0 = ((p0[0] - anc_x) * tx + (p0[1] - anc_y) * ty) / uv_tile_u
                u1 = ((p1[0] - anc_x) * tx + (p1[1] - anc_y) * ty) / uv_tile_u
                wall_uvs.extend([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])

                wall_tris.append((v_base, v_base + 2, v_base + 1))
                wall_tris.append((v_base, v_base + 3, v_base + 2))

    # -------------------------------------------------------------------------
    # 3. Extrude Horizontal Flat Roof (with courtyard holes cut out when present)
    # -------------------------------------------------------------------------
    roof_scale = 5.0
    if clean_holes_cw:
        cap_pts_2d, roof_tris_2d = triangulate_polygon_with_holes_2d(clean_poly, clean_holes_cw)
    else:
        cap_pts_2d = clean_poly
        roof_tris_2d = triangulate_polygon_2d(clean_poly)

    if include_roof and not built_3d_roof and roof_tris_2d:
        base = len(roof_verts)
        for p in cap_pts_2d:
            roof_verts.append((p[0], p[1], z_top))
            roof_norms.append((0.0, 0.0, 1.0))
            roof_uvs.append((p[0] / roof_scale, p[1] / roof_scale))
        for tri in roof_tris_2d:
            roof_tris.append((base + tri[0], base + tri[2], base + tri[1]))

    # -------------------------------------------------------------------------
    # 4. Extrude Horizontal Underside / Soffit Cap (at z_bottom for elevated parts)
    # -------------------------------------------------------------------------
    soffit_verts: list[tuple[float, float, float]] = []
    soffit_tris: list[tuple[int, int, int]] = []
    soffit_norms: list[tuple[float, float, float]] = []
    soffit_uvs: list[tuple[float, float]] = []

    if eff_min_h > 0.05 and roof_tris_2d:
        for p in cap_pts_2d:
            soffit_verts.append((p[0], p[1], z_bottom))
            soffit_norms.append((0.0, 0.0, -1.0))
            soffit_uvs.append((p[0] / roof_scale, p[1] / roof_scale))

        for tri in roof_tris_2d:
            soffit_tris.append((tri[0], tri[1], tri[2]))

    return {
        "walls": (wall_verts, wall_tris, wall_norms, wall_uvs),
        "roofs": (roof_verts, roof_tris, roof_norms, roof_uvs),
        "flat_caps": (flat_cap_verts, flat_cap_tris, flat_cap_norms, flat_cap_uvs),
        "soffits": (soffit_verts, soffit_tris, soffit_norms, soffit_uvs),
    }


def extrude_building_mesh(
    footprint_coords: Sequence[tuple[float, float]],
    height: float,
    base_z: float = 0.0,
    min_height: float = 0.0,
    uv_tile_u: float = 4.0,
    uv_tile_v: float = 3.5,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]], list[tuple[float, float, float]], list[tuple[float, float]]]:
    """
    Extrudes a 2D polygonal footprint into a single combined 3D building mesh (walls + roof + soffit).
    Returns (vertices, triangles, normals, uvs). Provided for backward compatibility.
    """
    slots = extrude_building_mesh_multislot(
        footprint_coords,
        height=height,
        base_z=base_z,
        min_height=min_height,
        uv_tile_u=uv_tile_u,
        uv_floor_height=uv_tile_v,
    )
    combined_v: list[tuple[float, float, float]] = []
    combined_n: list[tuple[float, float, float]] = []
    combined_uv: list[tuple[float, float]] = []
    combined_t: list[tuple[int, int, int]] = []

    for slot_key in ("walls", "roofs", "flat_caps", "soffits"):
        sv, st, sn, suv = slots.get(slot_key, ([], [], [], []))
        if not sv:
            continue
        offset = len(combined_v)
        combined_v.extend(sv)
        combined_n.extend(sn)
        combined_uv.extend(suv)
        for tri in st:
            combined_t.append((offset + tri[0], offset + tri[1], offset + tri[2]))

    return combined_v, combined_t, combined_n, combined_uv


def _build_driving_corridor_grid(
    carla_map: Any,
    road_clearance_m: float = 0.20,
    cell_size: float = 25.0,
) -> dict[tuple[int, int], list[tuple[int, bool, tuple[float, float, float, float], list[tuple[float, float]]]]]:
    """
    Samples all driving lanes AND their adjacent road-corridor lanes (sidewalks,
    shoulders, parking, biking, borders) from `carla_map` into 4-corner quads
    indexed by a 2D spatial grid so building-vs-road portal carving runs in O(1)
    per building. Each entry is `(road_id, is_driving, bbox, quad)`.
    """
    from collections import defaultdict

    grid: dict[tuple[int, int], list[tuple[int, bool, tuple[float, float, float, float], list[tuple[float, float]]]]] = defaultdict(list)
    if carla_map is None:
        return grid

    try:
        wps = carla_map.generate_waypoints(2.0)
    except Exception:
        return grid

    # Group waypoints by (road_id, lane_id) including adjacent sidewalks/shoulders via BFS
    by_lane: dict[tuple[int, int], list[Any]] = defaultdict(list)
    lane_is_driving: dict[tuple[int, int], bool] = {}

    def _is_driving_wp(w: Any) -> bool:
        lt = getattr(w, "lane_type", None)
        if lt is None:
            return True
        return str(lt).split(".")[-1].lower() == "driving"

    def _is_corridor_wp(w: Any) -> bool:
        lt = getattr(w, "lane_type", None)
        if lt is None:
            return False
        name = str(lt).split(".")[-1].lower()
        return name in (
            "driving",
            "sidewalk",
            "shoulder",
            "parking",
            "biking",
            "border",
            "stop",
            "median",
            "bidirectional",
        ) and float(getattr(w, "lane_width", 0.0)) > 0.05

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
            if not _is_corridor_wp(cur):
                continue
            key = (rid, c_lid)
            by_lane[key].append(cur)
            if key not in lane_is_driving:
                lane_is_driving[key] = _is_driving_wp(cur)
            # Walk outward in both directions to capture shoulders + sidewalks on both sides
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
        # Deduplicate waypoints at the same s (can be reached from multiple driving lanes)
        lane_wps.sort(key=lambda w: w.s)
        dedup: list[Any] = []
        for w in lane_wps:
            if not dedup or abs(float(w.s) - float(dedup[-1].s)) > 0.05:
                dedup.append(w)
        lane_wps = dedup
        n = len(lane_wps)
        if n == 0:
            continue
        is_drv = lane_is_driving.get((rid, lid), True)
        pad_w = road_clearance_m if is_drv else 0.0

        for i in range(n):
            w0 = lane_wps[i]
            loc0 = w0.transform.location
            yaw0 = math.radians(w0.transform.rotation.yaw)
            fx0, fy0 = math.cos(yaw0), math.sin(yaw0)
            px0, py0 = -fy0, fx0
            hw0 = 0.5 * float(w0.lane_width) + pad_w

            if i + 1 < n and (lane_wps[i + 1].s - w0.s) <= 4.5:
                w1 = lane_wps[i + 1]
                loc1 = w1.transform.location
                yaw1 = math.radians(w1.transform.rotation.yaw)
                fx1, fy1 = math.cos(yaw1), math.sin(yaw1)
                px1, py1 = -fy1, fx1
                hw1 = 0.5 * float(w1.lane_width) + pad_w
                # Ensure tangent aligns with increasing s (lane_id > 0 has yaw reversed 180 deg)
                cdx, cdy = loc1.x - loc0.x, loc1.y - loc0.y
                if cdx * fx0 + cdy * fy0 < 0.0:
                    fx0, fy0 = -fx0, -fy0
                    px0, py0 = -px0, -py0
                if cdx * fx1 + cdy * fy1 < 0.0:
                    fx1, fy1 = -fx1, -fy1
                    px1, py1 = -px1, -py1
                # Slightly extend endpoints along increasing-s tangent to seal gaps at lane ends
                ext0 = 1.2 if i == 0 else 0.15
                ext1 = 1.2 if i + 1 == n - 1 else 0.15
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
                    (loc0.x - 1.5 * fx0 - hw0 * px0, loc0.y - 1.5 * fy0 - hw0 * py0),
                    (loc0.x - 1.5 * fx0 + hw0 * px0, loc0.y - 1.5 * fy0 + hw0 * py0),
                    (loc0.x + 1.5 * fx0 + hw0 * px0, loc0.y + 1.5 * fy0 + hw0 * py0),
                    (loc0.x + 1.5 * fx0 - hw0 * px0, loc0.y + 1.5 * fy0 - hw0 * py0),
                ]
            else:
                continue

            xs = [q[0] for q in quad]
            ys = [q[1] for q in quad]
            bb = (min(xs), min(ys), max(xs), max(ys))
            for gx in range(int(math.floor(bb[0] / cell_size)), int(math.floor(bb[2] / cell_size)) + 1):
                for gy in range(int(math.floor(bb[1] / cell_size)), int(math.floor(bb[3] / cell_size)) + 1):
                    grid[(gx, gy)].append((rid, is_drv, bb, quad))

    return grid


def carve_building_road_portals(
    footprint_coords: Sequence[tuple[float, float]],
    road_grid: dict[tuple[int, int], list[Any]],
    cell_size: float = 25.0,
    res_m: float = 0.10,
    min_overlap_area_m2: float = 0.75,
    min_pier_area_m2: float = 4.0,
    extra_portal_margin_m: float = 1.0,
    sidewalk_margin_m: float = 0.55,
    portal_road_ids: set[int] | None = None,
    out_overlapping_rids: set[int] | None = None,
    hole_coords: Sequence[Sequence[tuple[float, float]]] | None = None,
) -> list[list[tuple[float, float]]] | None:
    """
    Tests whether ground-level building polygon `P` genuinely intrudes onto driving
    asphalt in `road_grid` (>= `min_overlap_area_m2`) — OR, when `portal_road_ids` is
    provided (Pass 2), intrudes onto the sidewalks/shoulders of a road that already
    passes through a carved portal.

    When triggered, carves out the full passing road corridor — driving lanes +
    shoulders + sidewalks on both sides — with generous clearance (`sidewalk_margin_m`
    beyond outer sidewalk edges, and at least `extra_portal_margin_m` beyond driving
    lanes where no sidewalk exists) and returns the simplified 2D boolean difference
    `P \\ R_corridor` as crisp straight-walled ground-floor pier polygons. Returns None
    if the building does not trigger carving.
    """
    if not road_grid or len(footprint_coords) < 3:
        return None

    xs = [p[0] for p in footprint_coords]
    ys = [p[1] for p in footprint_coords]
    bx0, bx1, by0, by1 = min(xs), max(xs), min(ys), max(ys)

    cand_entries: list[tuple[int, bool, list[tuple[float, float]]]] = []
    seen_ids: set[int] = set()
    pad_q = max(extra_portal_margin_m, sidewalk_margin_m) + 1.0
    for gx in range(int(math.floor((bx0 - pad_q) / cell_size)), int(math.floor((bx1 + pad_q) / cell_size)) + 1):
        for gy in range(int(math.floor((by0 - pad_q) / cell_size)), int(math.floor((by1 + pad_q) / cell_size)) + 1):
            for entry in road_grid.get((gx, gy), ()):
                # Support both new 4-tuple (rid, is_drv, bb, quad) and legacy 2-tuple (bb, quad)
                if len(entry) == 4:
                    rid, is_drv, bb, quad = entry
                else:
                    rid, is_drv = -1, True
                    bb, quad = entry
                qid = id(quad)
                if qid in seen_ids:
                    continue
                seen_ids.add(qid)
                if bb[2] < bx0 - pad_q or bb[0] > bx1 + pad_q or bb[3] < by0 - pad_q or bb[1] > by1 + pad_q:
                    continue
                cand_entries.append((rid, is_drv, quad))

    if not cand_entries:
        return None

    try:
        import numpy as np
        import cv2  # type: ignore
    except ImportError:
        return None

    pad = max(extra_portal_margin_m, sidewalk_margin_m) + 1.5
    x0, y0 = bx0 - pad, by0 - pad
    W = int(math.ceil((bx1 + pad - x0) / res_m)) + 1
    H = int(math.ceil((by1 + pad - y0) / res_m)) + 1
    if W < 4 or H < 4 or W * H > 16_000_000:
        return None

    mask_bldg = np.zeros((H, W), dtype=np.uint8)
    b_poly = np.array(
        [[int(round((px - x0) / res_m)), int(round((py - y0) / res_m))] for px, py in footprint_coords],
        dtype=np.int32,
    )
    cv2.fillPoly(mask_bldg, [b_poly], 1)
    if hole_coords:
        for h_ring in hole_coords:
            if len(h_ring) >= 3:
                h_poly = np.array(
                    [[int(round((px - x0) / res_m)), int(round((py - y0) / res_m))] for px, py in h_ring],
                    dtype=np.int32,
                )
                cv2.fillPoly(mask_bldg, [h_poly], 0)

    mask_driving_raw = np.zeros((H, W), dtype=np.uint8)
    drv_by_road: dict[int, list[list[tuple[float, float]]]] = {}
    side_entries: list[tuple[int, list[tuple[float, float]]]] = []
    for rid, is_drv, quad in cand_entries:
        if is_drv:
            q_poly = np.array(
                [[int(round((px - x0) / res_m)), int(round((py - y0) / res_m))] for px, py in quad],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(mask_driving_raw, q_poly, 1)
            drv_by_road.setdefault(rid, []).append(quad)
        else:
            side_entries.append((rid, quad))

    # Trigger gate:
    # - Pass 1 (portal_road_ids is None): building must genuinely intrude onto driving lanes
    # - Pass 2 (portal_road_ids provided): building intrudes onto sidewalks/shoulders of a portal road
    overlap_px = int(np.count_nonzero(mask_bldg & mask_driving_raw))
    triggered_by_driving = overlap_px * (res_m * res_m) >= min_overlap_area_m2

    if not triggered_by_driving:
        if not portal_road_ids:
            return None
        mask_portal_sw = np.zeros((H, W), dtype=np.uint8)
        for rid, quad in side_entries:
            if rid not in portal_road_ids:
                continue
            q_poly = np.array(
                [[int(round((px - x0) / res_m)), int(round((py - y0) / res_m))] for px, py in quad],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(mask_portal_sw, q_poly, 1)
        sw_overlap_px = int(np.count_nonzero(mask_bldg & mask_portal_sw))
        if sw_overlap_px * (res_m * res_m) < min_overlap_area_m2:
            return None

        # Carve only the portal road's sidewalk/corridor + margin so non-portal sides stay untouched
        k_sw = max(1, int(round(sidewalk_margin_m / res_m)))
        dil_sw = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_sw + 1, 2 * k_sw + 1))
        mask_portal_drv = np.zeros((H, W), dtype=np.uint8)
        for rid in portal_road_ids:
            for quad in drv_by_road.get(rid, ()):
                q_poly = np.array(
                    [[int(round((px - x0) / res_m)), int(round((py - y0) / res_m))] for px, py in quad],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(mask_portal_drv, q_poly, 1)
        mask_road_carve = cv2.dilate(mask_portal_sw | mask_portal_drv, dil_sw)
    else:
        # Determine which road_ids have driving lanes actually passing into the building
        overlapping_rids: set[int] = set()
        for rid, quads in drv_by_road.items():
            if rid < 0:
                continue
            m_r = np.zeros((H, W), dtype=np.uint8)
            for quad in quads:
                q_poly = np.array(
                    [[int(round((px - x0) / res_m)), int(round((py - y0) / res_m))] for px, py in quad],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(m_r, q_poly, 1)
            if np.any(mask_bldg & m_r):
                overlapping_rids.add(rid)
        if out_overlapping_rids is not None:
            out_overlapping_rids.update(overlapping_rids)

        # Include sidewalks/shoulders of passing roads + any sidewalk directly intruded on by this building
        mask_sidewalks = np.zeros((H, W), dtype=np.uint8)
        for rid, quad in side_entries:
            q_poly = np.array(
                [[int(round((px - x0) / res_m)), int(round((py - y0) / res_m))] for px, py in quad],
                dtype=np.int32,
            )
            if rid in overlapping_rids:
                cv2.fillConvexPoly(mask_sidewalks, q_poly, 1)
            else:
                m_q = np.zeros((H, W), dtype=np.uint8)
                cv2.fillConvexPoly(m_q, q_poly, 1)
                if int(np.count_nonzero(mask_bldg & m_q)) * (res_m * res_m) >= 0.25:
                    mask_sidewalks |= m_q

        # Build final carve mask:
        # - Driving lanes dilated by extra_portal_margin_m (guarantees clearance even where no sidewalk exists)
        # - Full corridor (driving + sidewalks/shoulders) dilated by sidewalk_margin_m (wider than road + sidewalks)
        k_drv = max(1, int(round(extra_portal_margin_m / res_m)))
        dil_drv = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_drv + 1, 2 * k_drv + 1))
        mask_road_carve = cv2.dilate(mask_driving_raw, dil_drv)

        if np.any(mask_sidewalks):
            k_sw = max(1, int(round(sidewalk_margin_m / res_m)))
            dil_sw = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_sw + 1, 2 * k_sw + 1))
            mask_corridor = mask_driving_raw | mask_sidewalks
            mask_road_carve |= cv2.dilate(mask_corridor, dil_sw)

    mask_ground = mask_bldg & (1 - mask_road_carve)
    contours, _ = cv2.findContours(mask_ground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    piers: list[list[tuple[float, float]]] = []
    # 0.40 m Douglas-Peucker simplification produces crisp straight tunnel walls (zero pixel sawtooth)
    eps_px = max(1.0, 0.40 / res_m)
    for cnt in contours:
        area_m2 = cv2.contourArea(cnt) * (res_m * res_m)
        if area_m2 < min_pier_area_m2:
            continue
        approx = cv2.approxPolyDP(cnt, eps_px, True)
        if len(approx) < 3:
            continue
        poly = [(x0 + float(pt[0][0]) * res_m, y0 + float(pt[0][1]) * res_m) for pt in approx]
        piers.append(poly)
    return piers


# =============================================================================
# Global Architectural PBR Facade Archetype Library & Regional Theme Resolver
# =============================================================================

def _find_facade_assets_dir() -> Path | None:
    """Locates the bundled global PBR facade texture library."""
    here = Path(__file__).resolve().parent
    for cand in (
        here / "assets" / "facades",
        here.parent.parent / "Util" / "MapBuilder" / "assets" / "facades",
    ):
        if cand.is_dir() and (cand / "facade_eu_altbau_cream.png").is_file():
            return cand
    return None


FACADE_ARCHETYPES: dict[str, dict[str, Any]] = {
    "eu_altbau_cream": {
        "layer_name": "OSM_Buildings_AltbauCream",
        "albedo_file": "facade_eu_altbau_cream.png",
        "normal_file": "facade_eu_altbau_cream_normal.png",
        "tile_u": 12.0,  # 4 window bays x 3.0 m
        "tile_v": 10.5,  # 3 stories x 3.5 m
        "roughness": 0.78,
        "metallic": 0.02,
    },
    "eu_altbau_ochre": {
        "layer_name": "OSM_Buildings_AltbauOchre",
        "albedo_file": "facade_eu_altbau_ochre.png",
        "normal_file": "facade_eu_altbau_ochre_normal.png",
        "tile_u": 12.0,
        "tile_v": 10.5,
        "roughness": 0.80,
        "metallic": 0.02,
    },
    "eu_limestone_civic": {
        "layer_name": "OSM_Buildings_Limestone",
        "albedo_file": "facade_eu_limestone_civic.png",
        "normal_file": "facade_eu_limestone_civic_normal.png",
        "tile_u": 12.0,
        "tile_v": 10.5,
        "roughness": 0.72,
        "metallic": 0.04,
    },
    "modern_stone_office": {
        "layer_name": "OSM_Buildings_StoneOffice",
        "albedo_file": "facade_modern_stone_office.png",
        "normal_file": "facade_modern_stone_office_normal.png",
        "tile_u": 12.0,
        "tile_v": 14.0,  # 4 stories x 3.5 m
        "roughness": 0.62,
        "metallic": 0.08,
    },
    "modern_glass_curtain": {
        "layer_name": "OSM_Buildings_GlassCurtain",
        "albedo_file": "facade_modern_glass_curtain.png",
        "normal_file": "facade_modern_glass_curtain_normal.png",
        "tile_u": 12.0,
        "tile_v": 10.5,
        "roughness": 0.28,
        "metallic": 0.30,
    },
    "modern_anthracite": {
        "layer_name": "OSM_Buildings_Anthracite",
        "albedo_file": "facade_modern_anthracite.png",
        "normal_file": "facade_modern_anthracite_normal.png",
        "tile_u": 12.0,
        "tile_v": 10.5,
        "roughness": 0.55,
        "metallic": 0.12,
    },
    "urban_brick": {
        "layer_name": "OSM_Buildings_Brick",
        "albedo_file": "facade_urban_brick.png",
        "normal_file": "facade_urban_brick_normal.png",
        "tile_u": 12.0,
        "tile_v": 10.5,
        "roughness": 0.84,
        "metallic": 0.02,
    },
}

ROOF_ARCHETYPES: dict[str, dict[str, Any]] = {
    "roofs_flat": {
        "layer_name": "OSM_Buildings_RoofsFlat",
        "albedo_file": "roof_flat_gravel.png",
        "normal_file": "roof_flat_gravel_normal.png",
        "roughness": 0.88,
        "metallic": 0.02,
    },
    "roofs_pitched": {
        "layer_name": "OSM_Buildings_RoofsSlate",
        "albedo_file": "roof_slate_tiles.png",
        "normal_file": "roof_slate_tiles_normal.png",
        "roughness": 0.72,
        "metallic": 0.06,
    },
    "roofs_terracotta": {
        "layer_name": "OSM_Buildings_RoofsTerracotta",
        "albedo_file": "roof_terracotta_tiles.png",
        "roughness": 0.84,
        "metallic": 0.02,
    },
}

REGIONAL_BUILDING_THEMES: dict[str, dict[str, list[str]]] = {
    "central_europe": {
        "residential": ["eu_altbau_cream", "eu_altbau_ochre", "eu_limestone_civic", "urban_brick"],
        "commercial": ["modern_stone_office", "eu_limestone_civic", "modern_glass_curtain", "modern_anthracite"],
        "civic": ["eu_limestone_civic", "eu_altbau_cream"],
    },
    "north_america": {
        "residential": ["urban_brick", "eu_altbau_cream", "modern_stone_office"],
        "commercial": ["modern_glass_curtain", "modern_anthracite", "modern_stone_office", "urban_brick"],
        "civic": ["eu_limestone_civic", "modern_stone_office"],
    },
    "east_asia": {
        "residential": ["modern_stone_office", "eu_altbau_cream", "modern_anthracite"],
        "commercial": ["modern_glass_curtain", "modern_stone_office", "modern_anthracite"],
        "civic": ["modern_stone_office", "modern_glass_curtain"],
    },
    "mediterranean": {
        "residential": ["eu_altbau_ochre", "eu_altbau_cream"],
        "commercial": ["eu_altbau_cream", "eu_limestone_civic", "modern_stone_office"],
        "civic": ["eu_limestone_civic", "eu_altbau_ochre"],
    },
    "default_global": {
        "residential": ["eu_altbau_cream", "eu_altbau_ochre", "urban_brick", "modern_stone_office"],
        "commercial": ["modern_stone_office", "modern_glass_curtain", "eu_limestone_civic", "modern_anthracite"],
        "civic": ["eu_limestone_civic", "modern_stone_office"],
    },
}


def resolve_regional_building_theme(
    lat: float | None = None,
    lon: float | None = None,
    override: str | None = None,
) -> str:
    """Resolves a regional architectural theme from geographic coordinates (offline-first)."""
    if override and override.strip().lower() in REGIONAL_BUILDING_THEMES:
        return override.strip().lower()
    if lat is None or lon is None:
        return "default_global"
    if 44.0 <= lat <= 60.0 and -10.0 <= lon <= 25.0:
        return "central_europe"
    if 34.0 <= lat < 44.0 and -10.0 <= lon <= 30.0:
        return "mediterranean"
    if 24.0 <= lat <= 55.0 and -130.0 <= lon <= -60.0:
        return "north_america"
    if 20.0 <= lat <= 46.0 and 100.0 <= lon <= 150.0:
        return "east_asia"
    return "default_global"


def classify_building_archetype(
    tags: dict[str, str],
    osm_id: str,
    height: float,
    theme: str = "central_europe",
) -> tuple[str, str]:
    """
    Routes a building to `(facade_archetype_key, roof_archetype_key)` using real OSM
    metadata (`building:material`, `building:colour`, `building`, `roof:shape`, `height`)
    guided by the active regional theme profile.
    """
    profile = REGIONAL_BUILDING_THEMES.get(theme, REGIONAL_BUILDING_THEMES["default_global"])
    b_type = tags.get("building", "yes").strip().lower()
    mat = tags.get("building:material", "").strip().lower()
    roof_shape = tags.get("roof:shape", "").strip().lower()
    here_id = tags.get("here:id", "")
    stable_id = here_id.split("_part_")[0] if "_part_" in here_id else str(osm_id)
    h_idx = abs(hash(stable_id))

    # 1. Roof archetype selection
    roof_rgb = parse_building_colour({"building:colour": tags.get("roof:colour", "")}) if tags.get("roof:colour") else None
    roof_mat = tags.get("roof:material", "").strip().lower()
    is_terracotta_color = (
        roof_rgb is not None
        and roof_rgb[0] >= 110
        and (roof_rgb[0] - roof_rgb[2]) >= 26
        and (roof_rgb[0] - roof_rgb[1]) >= 12
        and roof_rgb[1] < 195
    )
    is_terracotta_mat = roof_mat in ("terracotta", "clay", "roof_tiles", "ceramic")
    is_nonflat_shape = roof_shape in (
        "mansard", "gabled", "hipped", "half-hipped", "pyramidal",
        "dome", "onion", "jerkinhead", "vault", "round", "skillion", "gambrel",
    )
    if is_nonflat_shape:
        if is_terracotta_color or is_terracotta_mat:
            roof_key = "roofs_terracotta"
        else:
            roof_key = "roofs_pitched"
    elif roof_shape == "flat":
        roof_key = "roofs_flat"
    else:
        if is_terracotta_color or is_terracotta_mat:
            roof_key = "roofs_terracotta"
        elif roof_rgb is not None and (0.299 * roof_rgb[0] + 0.587 * roof_rgb[1] + 0.114 * roof_rgb[2]) < 120:
            roof_key = "roofs_pitched"
        else:
            roof_key = "roofs_flat"

    # 2. Explicit OSM building:material wins first
    if "glass" in mat or "mirror" in mat:
        return "modern_glass_curtain", roof_key
    if "brick" in mat:
        return "urban_brick", roof_key
    if "stone" in mat or "sandstone" in mat or "limestone" in mat or "granite" in mat:
        return "eu_limestone_civic", roof_key
    if "metal" in mat or "steel" in mat:
        return "modern_anthracite", roof_key

    # 3. OSM building:colour RGB semantics (strong signal in HERE / Berlin OSM)
    col_rgb = parse_building_colour(tags)
    is_historic_roof = roof_shape in ("mansard", "gabled", "hipped", "dome")
    is_residential = b_type in ("residential", "apartments", "house", "detached", "terrace", "dormitory")
    is_civic = b_type in ("public", "civic", "university", "museum", "government", "cathedral", "church", "school", "hospital")

    if col_rgb is not None:
        r, g, b = col_rgb
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        # Reddish / brick / terracotta hues
        if (r - b) >= 20 and r >= 85:
            if luma < 135:
                return "urban_brick", roof_key
            return "eu_altbau_ochre", roof_key
        # Dark charcoal / anthracite tones (#524F46, #545454, #59595C, #666666)
        if luma < 112:
            if is_residential and is_historic_roof and (h_idx % 3 == 0):
                return "urban_brick", roof_key
            return "modern_anthracite", roof_key
        # Cool blue-grey / steel glass tones (#A7ABB3, #8D9198)
        if (b - r) >= 4 and 112 <= luma <= 205:
            return "modern_glass_curtain", roof_key
        # Warm cream / sandstone / ochre (#D9D4C4, #C9C5B9)
        if (r - b) >= 6 and luma >= 160:
            if is_civic or (not is_residential and not is_historic_roof and h_idx % 2 == 0):
                return "eu_limestone_civic", roof_key
            return ("eu_altbau_cream" if h_idx % 3 != 0 else "eu_altbau_ochre"), roof_key
        # Neutral light/medium grey (#D9D9D9, #CCCCCC, #999999, #808080)
        if is_civic:
            return "eu_limestone_civic", roof_key
        if is_residential or is_historic_roof:
            choices = profile["residential"]
            return choices[h_idx % len(choices)], roof_key
        if height >= 18.0:
            choices = ["modern_stone_office", "modern_glass_curtain", "eu_limestone_civic"]
            return choices[h_idx % len(choices)], roof_key
        choices = profile["commercial"]
        return choices[h_idx % len(choices)], roof_key

    # 4. Fallback using building type & regional theme
    if is_civic:
        choices = profile["civic"]
        return choices[h_idx % len(choices)], roof_key
    if is_residential or is_historic_roof:
        choices = profile["residential"]
        return choices[h_idx % len(choices)], roof_key
    choices = profile["commercial"]
    return choices[h_idx % len(choices)], roof_key


def build_osm_buildings_multislot_layers(
    footprints: Sequence[BuildingFootprint],
    project_coord_fn: Callable[[float, float], tuple[float, float, float]],
    default_height: float = 8.0,
    level_height: float = 3.5,
    carla_map: Any = None,
    portal_clearance_m: float = 5.5,
    road_clearance_m: float = 0.20,
    textures_dir: Path | None = None,
    region_theme: str | None = None,
    center_lat_lon: tuple[float, float] | None = None,
    use_pbr_facades: bool = True,
    elevation_model: Any = None,
    roof_overrides: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Builds separated, multi-slot architectural layers from OSM building footprints.
    When `textures_dir` is provided and the global PBR facade archetype library exists,
    produces full albedo + normal-mapped PBR layers routed by OSM metadata and regional theme.
    Otherwise falls back to CARLA built-in preset slots (`walls`, `roofs`, `modern_walls`,
    `stone_walls`, `brick_walls`, `soffits`).
    """
    import shutil

    assets_dir = _find_facade_assets_dir() if (use_pbr_facades and textures_dir is not None) else None
    pbr_mode = assets_dir is not None and textures_dir is not None

    if center_lat_lon is None and footprints:
        lats = [fp.nodes[0][0] for fp in footprints if fp.nodes]
        lons = [fp.nodes[0][1] for fp in footprints if fp.nodes]
        if lats and lons:
            center_lat_lon = (sum(lats) / len(lats), sum(lons) / len(lons))
    resolved_theme = resolve_regional_building_theme(
        center_lat_lon[0] if center_lat_lon else None,
        center_lat_lon[1] if center_lat_lon else None,
        override=region_theme,
    )

    layer_defs: dict[str, dict[str, Any]] = {}
    if pbr_mode and assets_dir is not None and textures_dir is not None:
        textures_dir.mkdir(parents=True, exist_ok=True)
        for key, spec in FACADE_ARCHETYPES.items():
            src_alb = assets_dir / spec["albedo_file"]
            if not src_alb.is_file():
                continue
            dst_alb = textures_dir / spec["albedo_file"]
            shutil.copy2(src_alb, dst_alb)
            # Note: FImageUtils::ImportFileAsTexture2D imports PNGs as sRGB TC_Default
            # (ideal for BaseColor/albedo; do not pass TC_Default textures to NormalMap).
            mat_params: dict[str, Any] = {
                "albedo_texture_path": str(dst_alb.resolve()),
                "base_color": [255, 255, 255],
                "roughness": spec["roughness"],
                "metallic": spec["metallic"],
            }
            layer_defs[key] = {
                "name": spec["layer_name"],
                "material_preset": "custom_pbr",
                "material_params": mat_params,
                "semantic_label": "Buildings",
                "enable_collision": True,
                "tile_u": spec["tile_u"],
                "tile_v": spec["tile_v"],
                "vertices": [],
                "triangles": [],
                "normals": [],
                "uvs": [],
            }
        for key, spec in ROOF_ARCHETYPES.items():
            src_alb = assets_dir / spec["albedo_file"]
            if not src_alb.is_file():
                continue
            dst_alb = textures_dir / spec["albedo_file"]
            shutil.copy2(src_alb, dst_alb)
            mat_params = {
                "albedo_texture_path": str(dst_alb.resolve()),
                "base_color": [255, 255, 255],
                "roughness": spec["roughness"],
                "metallic": spec["metallic"],
            }
            layer_defs[key] = {
                "name": spec["layer_name"],
                "material_preset": "custom_pbr",
                "material_params": mat_params,
                "semantic_label": "Buildings",
                "enable_collision": True,
                "vertices": [],
                "triangles": [],
                "normals": [],
                "uvs": [],
            }
        layer_defs["roofs_green"] = {
            "name": "OSM_Buildings_RoofsGreen",
            "material_preset": "/Game/Carla/Static/GenericMaterials/Ground/MI_Grass_Cutted_Yard.MI_Grass_Cutted_Yard",
            "semantic_label": "Buildings",
            "enable_collision": True,
            "vertices": [],
            "triangles": [],
            "normals": [],
            "uvs": [],
        }
        layer_defs["soffits"] = {
            "name": "OSM_Buildings_Soffits",
            "material_preset": "wall_concrete",
            "semantic_label": "Buildings",
            "enable_collision": True,
            "vertices": [],
            "triangles": [],
            "normals": [],
            "uvs": [],
        }
    else:
        layer_defs = {
            "walls": {
                "name": "OSM_Buildings",
                "material_preset": "building_plaster",
                "semantic_label": "Buildings",
                "enable_collision": True,
                "tile_u": 8.0,
                "tile_v": 7.0,
                "vertices": [],
                "triangles": [],
                "normals": [],
                "uvs": [],
            },
            "roofs": {
                "name": "OSM_Buildings_Roofs",
                "material_preset": "roof_tiles",
                "semantic_label": "Buildings",
                "enable_collision": True,
                "vertices": [],
                "triangles": [],
                "normals": [],
                "uvs": [],
            },
            "modern_walls": {
                "name": "OSM_Buildings_Modern",
                "material_preset": "building_concrete",
                "semantic_label": "Buildings",
                "enable_collision": True,
                "tile_u": 8.0,
                "tile_v": 7.0,
                "vertices": [],
                "triangles": [],
                "normals": [],
                "uvs": [],
            },
            "stone_walls": {
                "name": "OSM_Buildings_Stone",
                "material_preset": "building_stone",
                "semantic_label": "Buildings",
                "enable_collision": True,
                "tile_u": 8.0,
                "tile_v": 7.0,
                "vertices": [],
                "triangles": [],
                "normals": [],
                "uvs": [],
            },
            "brick_walls": {
                "name": "OSM_Buildings_Brick",
                "material_preset": "building_brick",
                "semantic_label": "Buildings",
                "enable_collision": True,
                "tile_u": 8.0,
                "tile_v": 7.0,
                "vertices": [],
                "triangles": [],
                "normals": [],
                "uvs": [],
            },
            "soffits": {
                "name": "OSM_Buildings_Soffits",
                "material_preset": "wall_concrete",
                "semantic_label": "Buildings",
                "enable_collision": True,
                "vertices": [],
                "triangles": [],
                "normals": [],
                "uvs": [],
            },
        }

    def append_geometry(target: dict[str, Any], verts: list, tris: list, norms: list, uvs: list) -> None:
        if not verts:
            return
        offset = len(target["vertices"])
        target["vertices"].extend(verts)
        target["normals"].extend(norms)
        target["uvs"].extend(uvs)
        for tri in tris:
            target["triangles"].append((offset + tri[0], offset + tri[1], offset + tri[2]))

    road_grid = (
        _build_driving_corridor_grid(carla_map, road_clearance_m=road_clearance_m)
        if carla_map is not None
        else {}
    )

    has_3d_elev = elevation_model is not None and getattr(elevation_model, "has_elevation", False)
    found_depth = 2.2 if has_3d_elev else 0.0

    # Pre-unify facade material archetype across stacked/sibling `building:part` pieces
    # sharing the same parent `here:id` prefix (e.g. `here:ec:building:72589602_part_1/2/3`)
    # so lower floors without a `roof:shape` tag never receive a mismatched facade texture
    # compared to the upper story carrying `roof:shape=hipped/mansard`.
    part_groups: dict[str, list[tuple[Any, float]]] = {}
    for fp in footprints:
        here_id = fp.tags.get("here:id", "")
        if "_part_" in here_id:
            gkey = here_id.split("_part_")[0]
            h_fp = parse_building_height(fp.tags, default_height, level_height)
            part_groups.setdefault(gkey, []).append((fp, h_fp))

    group_wall_override: dict[str, str] = {}
    group_nonpbr_override: dict[str, str] = {}
    for gkey, members in part_groups.items():
        if len(members) < 2:
            continue
        merged_tags: dict[str, str] = {}
        max_h_grp = 0.0
        # Sort lowest-to-highest so top-story roof:shape wins while explicit material/colour persist
        members_sorted = sorted(members, key=lambda x: x[1])
        for m_fp, m_h in members_sorted:
            if m_h > max_h_grp:
                max_h_grp = m_h
            for tk in ("building:material", "building:colour", "roof:shape", "here:id"):
                if m_fp.tags.get(tk):
                    merged_tags[tk] = m_fp.tags[tk]
            bt = m_fp.tags.get("building", "").strip().lower()
            if bt and (bt != "yes" or "building" not in merged_tags):
                merged_tags["building"] = bt
        if pbr_mode:
            w_grp, _ = classify_building_archetype(merged_tags, gkey, max_h_grp, theme=resolved_theme)
            group_wall_override[gkey] = w_grp
        else:
            fp_grp, _ = classify_building_material(merged_tags, gkey)
            group_nonpbr_override[gkey] = fp_grp

    prepared: list[tuple[Any, float, float, list[tuple[float, float]], list[list[tuple[float, float]]], float, dict[str, Any], dict[str, Any]]] = []
    for fp in footprints:
        min_height = parse_building_min_height(fp.tags, level_height)
        height = parse_building_height(fp.tags, default_height, level_height)
        if height <= min_height + 0.25:
            height = min_height + max(0.5, level_height)

        local_coords: list[tuple[float, float]] = []
        base_z = 0.0
        for lat, lon in fp.nodes:
            xyz = project_coord_fn(lat, lon)
            local_coords.append((xyz[0], xyz[1]))
            base_z = xyz[2]
        local_holes: list[list[tuple[float, float]]] = []
        for h_ring in getattr(fp, "holes", ()):
            lh: list[tuple[float, float]] = []
            for lat, lon in h_ring:
                xyz = project_coord_fn(lat, lon)
                lh.append((xyz[0], xyz[1]))
            if len(lh) >= 3:
                local_holes.append(lh)
        if has_3d_elev and local_coords:
            cx_b = sum(p[0] for p in local_coords) / len(local_coords)
            cy_b = sum(p[1] for p in local_coords) / len(local_coords)
            base_z = float(elevation_model.sample_building_z(fp.osm_id, cx_b, cy_b))

        here_id_fp = fp.tags.get("here:id", "")
        gkey_fp = here_id_fp.split("_part_")[0] if "_part_" in here_id_fp else ""

        if pbr_mode:
            wall_key, roof_key = classify_building_archetype(fp.tags, fp.osm_id, height, theme=resolved_theme)
            if gkey_fp and gkey_fp in group_wall_override:
                wall_key = group_wall_override[gkey_fp]
            if roof_overrides and str(fp.osm_id) in roof_overrides:
                ov_rk = roof_overrides[str(fp.osm_id)]
                if ov_rk in layer_defs:
                    roof_key = ov_rk
            target_wall = layer_defs.get(wall_key) or next(iter(layer_defs.values()))
            target_roof = layer_defs.get(roof_key) or layer_defs.get("roofs_flat") or target_wall
        else:
            facade_preset, _ = classify_building_material(fp.tags, fp.osm_id)
            if gkey_fp and gkey_fp in group_nonpbr_override:
                facade_preset = group_nonpbr_override[gkey_fp]
            if facade_preset in ("building_concrete", "building_modern", "building_glass"):
                target_wall = layer_defs["modern_walls"]
            elif facade_preset == "building_stone":
                target_wall = layer_defs["stone_walls"]
            elif facade_preset == "building_brick":
                target_wall = layer_defs["brick_walls"]
            else:
                target_wall = layer_defs["walls"]
            target_roof = layer_defs["roofs"]

        prepared.append((fp, min_height, height, local_coords, local_holes, base_z, target_wall, target_roof))

    # Two-pass portal carving:
    # Pass 1: Carve ground-level buildings that intrude onto driving lanes and record their road_ids.
    # Pass 2: Also clear adjacent ground-level buildings encroaching onto those same portal roads'
    #         sidewalks (e.g., when a building block is split into two OSM ways right along the curb),
    #         guaranteeing both sidewalks pass cleanly inside the widened portal.
    carved_map: dict[int, list[list[tuple[float, float]]]] = {}
    portal_road_ids: set[int] = set()
    if road_grid:
        for idx, (_, min_height, _, local_coords, local_holes, _, _, _) in enumerate(prepared):
            if min_height >= 3.5:
                continue
            piers = carve_building_road_portals(
                local_coords,
                road_grid,
                out_overlapping_rids=portal_road_ids,
                hole_coords=local_holes,
            )
            if piers is not None:
                carved_map[idx] = piers

        if portal_road_ids:
            for idx, (_, min_height, _, local_coords, local_holes, _, _, _) in enumerate(prepared):
                if idx in carved_map or min_height >= 3.5:
                    continue
                piers = carve_building_road_portals(
                    local_coords,
                    road_grid,
                    portal_road_ids=portal_road_ids,
                    hole_coords=local_holes,
                )
                if piers is not None:
                    carved_map[idx] = piers

    # Compute shared UV anchor per parent building group (e.g. `here:id` prefix before `_part_`)
    # so stacked / adjacent building:parts share the exact same horizontal UV phase.
    group_anchor_sum: dict[str, list[float]] = {}
    for fp, _, _, local_coords, _, _, _, _ in prepared:
        if not local_coords:
            continue
        here_id = fp.tags.get("here:id", "")
        grp_key = here_id.split("_part_")[0] if "_part_" in here_id else (here_id or fp.osm_id)
        cx = sum(p[0] for p in local_coords) / len(local_coords)
        cy = sum(p[1] for p in local_coords) / len(local_coords)
        acc = group_anchor_sum.setdefault(grp_key, [0.0, 0.0, 0.0])
        acc[0] += cx
        acc[1] += cy
        acc[2] += 1.0
    group_anchors: dict[str, tuple[float, float]] = {
        k: (v[0] / v[2], v[1] / v[2]) for k, v in group_anchor_sum.items() if v[2] > 0.0
    }

    for idx, (fp, min_height, height, local_coords, local_holes, base_z, target_wall, target_roof) in enumerate(prepared):
        carved_piers = carved_map.get(idx)
        tile_u = float(target_wall.get("tile_u", 8.0))
        tile_v = float(target_wall.get("tile_v", 7.0))
        here_id = fp.tags.get("here:id", "")
        grp_key = here_id.split("_part_")[0] if "_part_" in here_id else (here_id or fp.osm_id)
        uv_anc = group_anchors.get(grp_key)
        roof_shape = fp.tags.get("roof:shape", "flat").strip().lower()
        roof_orient = fp.tags.get("roof:orientation", "").strip().lower()
        roof_h_val: float | None = None
        if "roof:height" in fp.tags:
            roof_h_val = _parse_length_meters(fp.tags["roof:height"])

        if pbr_mode and roof_overrides and roof_overrides.get(str(fp.osm_id)) in ("roofs_green", "roofs_terracotta", "roofs_pitched"):
            target_flat_cap = target_roof
        else:
            target_flat_cap = layer_defs.get("roofs_flat", target_roof) if pbr_mode else target_roof

        if carved_piers is not None:
            if height > portal_clearance_m + 0.5:
                # 1) Ground-floor solid piers on either side of the road [min_height, portal_clearance_m]
                for pier in carved_piers:
                    p_slots = extrude_building_mesh_multislot(
                        pier,
                        height=portal_clearance_m,
                        base_z=base_z,
                        min_height=min_height,
                        uv_tile_u=tile_u,
                        uv_floor_height=tile_v,
                        include_roof=False,
                        uv_anchor_xy=uv_anc,
                        foundation_depth_m=found_depth,
                    )
                    append_geometry(target_wall, *p_slots["walls"])
                    append_geometry(layer_defs["soffits"], *p_slots["soffits"])
                # 2) Upper stories spanning continuously over the road [portal_clearance_m, height] + soffit
                u_slots = extrude_building_mesh_multislot(
                    local_coords,
                    height=height,
                    base_z=base_z,
                    min_height=portal_clearance_m,
                    uv_tile_u=tile_u,
                    uv_floor_height=tile_v,
                    include_roof=True,
                    uv_anchor_xy=uv_anc,
                    roof_shape=roof_shape,
                    roof_height=roof_h_val,
                    roof_orientation=roof_orient,
                    hole_coords=local_holes,
                )
                append_geometry(target_wall, *u_slots["walls"])
                append_geometry(target_roof, *u_slots["roofs"])
                if "flat_caps" in u_slots:
                    append_geometry(target_flat_cap, *u_slots["flat_caps"])
                append_geometry(layer_defs["soffits"], *u_slots["soffits"])
            else:
                # Low building <= portal_clearance_m + 0.5 m: keep only the carved piers outside the corridor
                for pier in carved_piers:
                    p_slots = extrude_building_mesh_multislot(
                        pier,
                        height=height,
                        base_z=base_z,
                        min_height=min_height,
                        uv_tile_u=tile_u,
                        uv_floor_height=tile_v,
                        include_roof=True,
                        uv_anchor_xy=uv_anc,
                        roof_shape=roof_shape,
                        roof_height=roof_h_val,
                        roof_orientation=roof_orient,
                        foundation_depth_m=found_depth,
                    )
                    append_geometry(target_wall, *p_slots["walls"])
                    append_geometry(target_roof, *p_slots["roofs"])
                    if "flat_caps" in p_slots:
                        append_geometry(target_flat_cap, *p_slots["flat_caps"])
                    append_geometry(layer_defs["soffits"], *p_slots["soffits"])
            continue

        slots = extrude_building_mesh_multislot(
            local_coords,
            height=height,
            base_z=base_z,
            min_height=min_height,
            uv_tile_u=tile_u,
            uv_floor_height=tile_v,
            uv_anchor_xy=uv_anc,
            roof_shape=roof_shape,
            roof_height=roof_h_val,
            roof_orientation=roof_orient,
            foundation_depth_m=found_depth,
            hole_coords=local_holes,
        )

        wall_v, wall_t, wall_n, wall_uv = slots["walls"]
        roof_v, roof_t, roof_n, roof_uv = slots["roofs"]
        soffit_v, soffit_t, soffit_n, soffit_uv = slots["soffits"]

        append_geometry(target_wall, wall_v, wall_t, wall_n, wall_uv)
        append_geometry(target_roof, roof_v, roof_t, roof_n, roof_uv)
        if "flat_caps" in slots:
            append_geometry(target_flat_cap, *slots["flat_caps"])
        append_geometry(layer_defs["soffits"], soffit_v, soffit_t, soffit_n, soffit_uv)

    # Return only layers that have non-empty geometry
    return {k: v for k, v in layer_defs.items() if len(v["vertices"]) > 0}


def build_osm_buildings_layer(
    footprints: Sequence[BuildingFootprint],
    project_coord_fn: Callable[[float, float], tuple[float, float, float]],
    default_height: float = 8.0,
    level_height: float = 3.5,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]], list[tuple[float, float, float]], list[tuple[float, float]]]:
    """
    Builds a single combined 3D mesh layer from all OSM building footprints.
    Maintained for full backward compatibility.
    """
    all_layers = build_osm_buildings_multislot_layers(
        footprints,
        project_coord_fn=project_coord_fn,
        default_height=default_height,
        level_height=level_height,
    )
    all_vertices: list[tuple[float, float, float]] = []
    all_triangles: list[tuple[int, int, int]] = []
    all_normals: list[tuple[float, float, float]] = []
    all_uvs: list[tuple[float, float]] = []

    for l_data in all_layers.values():
        offset = len(all_vertices)
        all_vertices.extend(l_data["vertices"])
        all_normals.extend(l_data["normals"])
        all_uvs.extend(l_data["uvs"])
        for tri in l_data["triangles"]:
            all_triangles.append((offset + tri[0], offset + tri[1], offset + tri[2]))

    return all_vertices, all_triangles, all_normals, all_uvs


CARLA_3D_BUILDING_CATALOG: list[tuple[str, tuple[float, float, float]]] = [
    ("/Game/Carla/Static/Building/Buildings/BuildingComplete/SM_Apt32_A.SM_Apt32_A", (6.66, 16.32, 17.59)),
    ("/Game/Carla/Static/Building/Buildings/BuildingComplete/SM_Apt32_B.SM_Apt32_B", (4.33, 2.13, 14.53)),
    ("/Game/Carla/Static/Building/Buildings/BuildingComplete/SM_Apt33_A.SM_Apt33_A", (6.36, 16.30, 19.67)),
    ("/Game/Carla/Static/Building/Buildings/BuildingComplete/SM_Apt34_A.SM_Apt34_A", (6.03, 16.24, 18.79)),
    ("/Game/Carla/Static/Building/Buildings/BuildingComplete/SM_Apt35_A.SM_Apt35_A", (6.29, 16.32, 19.67)),
    ("/Game/Carla/Static/Building/BackgroundBuildings/00_IndividualComponents/Apt20/SM_Apt20_D.SM_Apt20_D", (15.42, 15.11, 15.73)),
    ("/Game/Carla/Static/Building/BackgroundBuildings/00_IndividualComponents/Apt20/SM_Apt20_B.SM_Apt20_B", (18.71, 18.79, 20.47)),
    ("/Game/Carla/Static/Building/BackgroundBuildings/00_IndividualComponents/Apt20/SM_Apt20_A.SM_Apt20_A", (22.30, 29.20, 15.73)),
    ("/Game/Carla/Static/Building/BackgroundBuildings/00_IndividualComponents/Apt20/SM_Apt21_A.SM_Apt21_A", (16.46, 31.46, 29.27)),
    ("/Game/Carla/Static/Building/BackgroundBuildings/00_IndividualComponents/Apt12/SM_Apt12_A.SM_Apt12_A", (30.42, 15.42, 20.32)),
    ("/Game/Carla/Static/Building/BackgroundBuildings/00_IndividualComponents/Apt12/SM_Apt12_B.SM_Apt12_B", (34.05, 28.56, 27.32)),
    ("/Game/Carla/Static/Building/BackgroundBuildings/00_IndividualComponents/Apt20/SM_Apt20_C.SM_Apt20_C", (18.71, 46.89, 20.45)),
    ("/Game/Carla/Static/Building/BackgroundBuildings/00_IndividualComponents/Apt20/SM_Apt20_E.SM_Apt20_E", (32.94, 30.96, 29.89)),
    ("/Game/Carla/Static/Building/BackgroundBuildings/SM_Apt19_A.SM_Apt19_A", (47.98, 20.00, 24.00)),
    ("/Game/Carla/Static/Building/BackgroundBuildings/00_IndividualComponents/Apt19/SM_Apt19.SM_Apt19", (48.21, 16.11, 24.00)),
    ("/Game/Carla/Static/Building/BackgroundBuildings/00_IndividualComponents/Apt20/SM_Apt20_F.SM_Apt20_F", (45.21, 45.24, 39.33)),
]


def generate_3d_building_placements(
    footprints: Sequence[BuildingFootprint],
    project_coord_fn: Callable[[float, float], tuple[float, float, float]],
    default_height: float = 8.0,
    level_height: float = 3.5,
) -> list[dict[str, Any]]:
    """
    Places photorealistic 3D static mesh buildings from CARLA's built-in architectural catalog
    matching parcel footprints (centroid, orientation, scale, and base elevation).
    Returns a list of placement dicts formatted for carla-map.json.
    """
    placements_by_mesh: dict[str, list[dict[str, Any]]] = {
        m[0]: [] for m in CARLA_3D_BUILDING_CATALOG
    }

    for fp in footprints:
        pts = [project_coord_fn(lat, lon) for lat, lon in fp.nodes]
        if len(pts) < 3:
            continue

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        base_z = min(p[2] for p in pts)
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)

        # 1. Compute dominant edge orientation
        max_edge_len = 0.0
        best_dx, best_dy = 1.0, 0.0
        n = len(pts)
        for i in range(n):
            j = (i + 1) % n
            dx = pts[j][0] - pts[i][0]
            dy = pts[j][1] - pts[i][1]
            dist = math.hypot(dx, dy)
            if dist > max_edge_len:
                max_edge_len = dist
                best_dx, best_dy = dx, dy

        theta = math.atan2(best_dy, best_dx)
        cos_t = math.cos(-theta)
        sin_t = math.sin(-theta)

        # 2. Project vertices onto oriented local frame
        rot_xs = [(x - cx) * cos_t - (y - cy) * sin_t for x, y in zip(xs, ys)]
        rot_ys = [(x - cx) * sin_t + (y - cy) * cos_t for x, y in zip(xs, ys)]

        u_min, u_max = min(rot_xs), max(rot_xs)
        v_min, v_max = min(rot_ys), max(rot_ys)
        length_dim = max(4.0, u_max - u_min)
        width_dim = max(4.0, v_max - v_min)
        min_h = parse_building_min_height(fp.tags, level_height)
        top_h = parse_building_height(fp.tags, default_height, level_height)
        height_dim = max(1.0, top_h - min_h)
        place_z = base_z + min_h

        u_mid = (u_min + u_max) * 0.5
        v_mid = (v_min + v_max) * 0.5
        world_cx = cx + u_mid * math.cos(theta) - v_mid * math.sin(theta)
        world_cy = cy + u_mid * math.sin(theta) + v_mid * math.cos(theta)

        yaw_deg = math.degrees(theta)
        if width_dim > length_dim:
            length_dim, width_dim = width_dim, length_dim
            yaw_deg += 90.0

        # 3. Model matching based on footprint area and aspect ratio
        target_area = length_dim * width_dim
        h_hash = hash(fp.osm_id) & 0x7FFFFFFF

        scores: list[tuple[float, int]] = []
        for idx, (mesh_path, (mx, my, mz)) in enumerate(CARLA_3D_BUILDING_CATALOG):
            m_area = mx * my
            area_diff = abs(math.log(max(1e-3, target_area) / m_area))
            aspect_target = length_dim / max(1.0, width_dim)
            aspect_model = max(mx, my) / max(1.0, min(mx, my))
            aspect_diff = abs(math.log(aspect_target / aspect_model))
            score = area_diff * 1.5 + aspect_diff
            scores.append((score, idx))

        scores.sort(key=lambda s: s[0])
        # Pick with pseudo-random variety among top candidate models
        top_candidates = scores[:min(3, len(scores))]
        chosen_idx = top_candidates[h_hash % len(top_candidates)][1]
        chosen_path, (mx, my, mz) = CARLA_3D_BUILDING_CATALOG[chosen_idx]

        sx = max(0.4, min(2.5, length_dim / mx))
        sy = max(0.4, min(2.5, width_dim / my))
        sz = max(0.5, min(2.5, height_dim / mz))

        placements_by_mesh[chosen_path].append({
            "location": [round(world_cx, 2), round(world_cy, 2), round(place_z, 2)],
            "rotation": [0.0, round(yaw_deg % 360.0, 1), 0.0],
            "scale": [round(sx, 2), round(sy, 2), round(sz, 2)],
        })

    result: list[dict[str, Any]] = []
    for mesh_path, transforms in placements_by_mesh.items():
        if transforms:
            result.append({
                "asset_path": mesh_path,
                "transforms": transforms,
            })
    return result


