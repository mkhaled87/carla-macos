#!/usr/bin/env python3
"""
OSM-Referenced 3D Landmark & Object Importer for CARLA Map Maker.

Parses OSM <node> and <way> elements carrying `3d:model` / `model` tags
(e.g., HERE Maps glTF/GLB landmarks such as `models/5944109624.glb`), optionally
enriches placement and vertical offsets from a companion `manifest.json`,
decodes Draco-compressed meshes and BasisU/KTX2 textures via `mesh_importer`,
transforms from ENU glTF Y-up into CARLA left-handed Z-up coordinates, packs
per-material `.cmesh` + `Textures/*.png` layers, and returns world-space
obstacle geometry for Recast NavMesh plus loaded OSM way IDs to suppress
duplicate procedural building extrusion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Sequence
import xml.etree.ElementTree as ET

try:
    from Util.MapBuilder.cmesh import write_cmesh_file
    from Util.MapBuilder.mesh_importer import (
        MeshSubpart,
        parse_gltf_file,
        parse_obj_file,
        write_subpart_textures,
    )
    from Util.MapBuilder.osm_buildings import parse_building_min_height
except ImportError:
    from cmesh import write_cmesh_file
    from mesh_importer import (
        MeshSubpart,
        parse_gltf_file,
        parse_obj_file,
        write_subpart_textures,
    )
    from osm_buildings import parse_building_min_height


@dataclass
class Osm3DModelRef:
    """Represents a 3D model referenced by an OSM node or way."""

    osm_type: str  # "node" or "way"
    osm_id: str
    model_ref: str  # raw tag value, e.g. "models/5944109624.glb"
    lat: float
    lon: float
    heading_deg: float = 0.0
    orientation: str = "ENU"
    height_above_ground: float | None = None
    min_height: float = 0.0
    name: str = ""
    tags: dict[str, str] = field(default_factory=dict)
    footprint_geo: list[tuple[float, float]] = field(default_factory=list)
    resolved_path: Path | None = None
    manifest_entry: dict[str, Any] | None = None


def discover_models_manifest(
    osm_path: Path,
    models_dir: Path | None = None,
    explicit_manifest: Path | None = None,
    project_dir: Path | None = None,
) -> Path | None:
    """Locates a companion manifest.json describing 3D landmark placements."""
    candidates: list[Path] = []
    if explicit_manifest is not None:
        candidates.append(explicit_manifest)
    if models_dir is not None:
        candidates.append(models_dir / "manifest.json")
    candidates.append(osm_path.parent / "models" / "manifest.json")
    candidates.append(osm_path.parent / "manifest.json")
    if project_dir is not None:
        candidates.append(project_dir / "models" / "manifest.json")
        candidates.append(project_dir / "meshes" / "manifest.json")

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def load_3d_model_manifest(manifest_path: Path) -> dict[str, dict[str, Any]]:
    """
    Loads a HERE/CARLA 3D models manifest.json and indexes entries by filename,
    relative path ('models/<file>'), and landmark ID.
    """
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    index: dict[str, dict[str, Any]] = {}
    entries = data.get("landmarks") or data.get("models") or []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        file_val = str(entry.get("file", "")).strip()
        id_val = str(entry.get("id", "")).strip()
        if file_val:
            fname = Path(file_val).name
            index[file_val] = entry
            index[fname] = entry
            index[f"models/{fname}"] = entry
        if id_val:
            index[id_val] = entry
            index[f"{id_val}.glb"] = entry
            index[f"models/{id_val}.glb"] = entry
    return index


def resolve_model_file(
    model_ref: str,
    osm_path: Path,
    models_dir: Path | None = None,
    manifest_dir: Path | None = None,
    project_dir: Path | None = None,
) -> Path | None:
    """Resolves a relative or absolute 3D model path from OSM tags against candidate directories."""
    raw = Path(model_ref)
    if raw.is_absolute() and raw.is_file():
        return raw

    fname = raw.name
    search_bases: list[Path] = []
    if models_dir is not None:
        search_bases.append(models_dir)
        search_bases.append(models_dir.parent)
    if manifest_dir is not None:
        search_bases.append(manifest_dir)
        search_bases.append(manifest_dir.parent)
    search_bases.append(osm_path.parent)
    search_bases.append(osm_path.parent / "models")
    if project_dir is not None:
        search_bases.append(project_dir)
        search_bases.append(project_dir / "models")
        search_bases.append(project_dir / "meshes")

    seen: set[Path] = set()
    for base in search_bases:
        for cand in (base / raw, base / fname):
            try:
                resolved = cand.resolve()
            except Exception:
                continue
            if resolved in seen:
                continue
            seen.add(resolved)
            if resolved.is_file():
                return resolved
    return None


def extract_osm_3d_models(
    osm_xml_or_path: str | Path,
    models_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
    project_dir: str | Path | None = None,
) -> tuple[list[Osm3DModelRef], Path | None]:
    """
    Extracts all OSM <node> and <way> elements carrying `3d:model` or `model` tags,
    merges placement metadata from `manifest.json` when available, and resolves
    each referenced `.glb`/`.gltf`/`.obj` file on disk.
    """
    osm_path = Path(osm_xml_or_path) if not (
        isinstance(osm_xml_or_path, str) and osm_xml_or_path.strip().startswith("<")
    ) else Path(".")

    if isinstance(osm_xml_or_path, Path) or (
        isinstance(osm_xml_or_path, str) and not osm_xml_or_path.strip().startswith("<")
    ):
        root = ET.parse(str(osm_xml_or_path)).getroot()
    else:
        root = ET.fromstring(osm_xml_or_path)

    m_dir = Path(models_dir).resolve() if models_dir else None
    p_dir = Path(project_dir).resolve() if project_dir else None
    exp_manifest = Path(manifest_path).resolve() if manifest_path else None

    found_manifest = discover_models_manifest(
        osm_path=osm_path,
        models_dir=m_dir,
        explicit_manifest=exp_manifest,
        project_dir=p_dir,
    )
    manifest_index: dict[str, dict[str, Any]] = {}
    manifest_dir: Path | None = None
    if found_manifest is not None:
        manifest_index = load_3d_model_manifest(found_manifest)
        manifest_dir = found_manifest.parent

    # Cache all node coordinates
    nodes: dict[str, tuple[float, float]] = {}
    refs: list[Osm3DModelRef] = []

    def _parse_float(val: Any, default: float = 0.0) -> float:
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    def _lookup_manifest(model_ref: str) -> dict[str, Any] | None:
        if not manifest_index:
            return None
        return (
            manifest_index.get(model_ref)
            or manifest_index.get(Path(model_ref).name)
            or manifest_index.get(Path(model_ref).stem)
        )

    # 1. Nodes
    for node in root.findall("node"):
        nid = node.get("id", "")
        lat_s = node.get("lat")
        lon_s = node.get("lon")
        if not nid or not lat_s or not lon_s:
            continue
        lat, lon = float(lat_s), float(lon_s)
        nodes[nid] = (lat, lon)

        tags = {t.get("k", ""): t.get("v", "") for t in node.findall("tag")}
        model_ref = (tags.get("3d:model") or tags.get("model") or "").strip()
        if not model_ref:
            continue

        m_entry = _lookup_manifest(model_ref)
        use_lat = _parse_float(m_entry.get("lat"), lat) if m_entry and "lat" in m_entry else lat
        use_lon = _parse_float(m_entry.get("lon"), lon) if m_entry and "lon" in m_entry else lon
        heading = (
            _parse_float(m_entry.get("heading_deg"), 0.0)
            if m_entry and "heading_deg" in m_entry
            else _parse_float(tags.get("direction"), 0.0)
        )
        orient = (
            str(m_entry.get("coordinate_frame") or tags.get("orientation") or "ENU").strip().upper()
            if m_entry
            else str(tags.get("orientation") or "ENU").strip().upper()
        )
        hag = (
            _parse_float(m_entry.get("height_above_ground"))
            if m_entry and m_entry.get("height_above_ground") is not None
            else None
        )
        resolved = resolve_model_file(
            model_ref,
            osm_path=osm_path,
            models_dir=m_dir,
            manifest_dir=manifest_dir,
            project_dir=p_dir,
        )
        refs.append(
            Osm3DModelRef(
                osm_type="node",
                osm_id=nid,
                model_ref=model_ref,
                lat=use_lat,
                lon=use_lon,
                heading_deg=heading,
                orientation=orient,
                height_above_ground=hag,
                min_height=parse_building_min_height(tags),
                name=str(tags.get("name") or (m_entry.get("name") if m_entry else "") or Path(model_ref).stem),
                tags=tags,
                resolved_path=resolved,
                manifest_entry=m_entry,
            )
        )

    # 2. Ways (also cache node lists for relation multipolygon landmarks)
    way_pts_by_id: dict[str, list[tuple[float, float]]] = {}
    for way in root.findall("way"):
        wid = way.get("id", "")
        pts: list[tuple[float, float]] = []
        for nd in way.findall("nd"):
            ref = nd.get("ref")
            if ref and ref in nodes:
                pts.append(nodes[ref])
        if len(pts) >= 4 and pts[0] == pts[-1]:
            pts.pop()
        if wid and pts:
            way_pts_by_id[wid] = pts

        tags = {t.get("k", ""): t.get("v", "") for t in way.findall("tag")}
        model_ref = (tags.get("3d:model") or tags.get("model") or "").strip()
        if not model_ref or not pts:
            continue

        c_lat = sum(p[0] for p in pts) / len(pts)
        c_lon = sum(p[1] for p in pts) / len(pts)

        m_entry = _lookup_manifest(model_ref)
        use_lat = _parse_float(m_entry.get("lat"), c_lat) if m_entry and "lat" in m_entry else c_lat
        use_lon = _parse_float(m_entry.get("lon"), c_lon) if m_entry and "lon" in m_entry else c_lon
        heading = (
            _parse_float(m_entry.get("heading_deg"), 0.0)
            if m_entry and "heading_deg" in m_entry
            else _parse_float(tags.get("direction"), 0.0)
        )
        orient = (
            str(m_entry.get("coordinate_frame") or tags.get("orientation") or "ENU").strip().upper()
            if m_entry
            else str(tags.get("orientation") or "ENU").strip().upper()
        )
        hag = (
            _parse_float(m_entry.get("height_above_ground"))
            if m_entry and m_entry.get("height_above_ground") is not None
            else None
        )
        resolved = resolve_model_file(
            model_ref,
            osm_path=osm_path,
            models_dir=m_dir,
            manifest_dir=manifest_dir,
            project_dir=p_dir,
        )
        refs.append(
            Osm3DModelRef(
                osm_type="way",
                osm_id=wid,
                model_ref=model_ref,
                lat=use_lat,
                lon=use_lon,
                heading_deg=heading,
                orientation=orient,
                height_above_ground=hag,
                min_height=parse_building_min_height(tags),
                name=str(tags.get("name") or (m_entry.get("name") if m_entry else "") or Path(model_ref).stem),
                tags=tags,
                footprint_geo=pts,
                resolved_path=resolved,
                manifest_entry=m_entry,
            )
        )

    # 3. Relations (e.g., OSM multipolygon landmarks with courtyards)
    for rel in root.findall("relation"):
        rid = rel.get("id", "")
        tags = {t.get("k", ""): t.get("v", "") for t in rel.findall("tag")}
        model_ref = (tags.get("3d:model") or tags.get("model") or "").strip()
        if not model_ref:
            continue

        outer_pts: list[tuple[float, float]] = []
        for member in rel.findall("member"):
            if member.get("type") == "way" and member.get("role", "outer") in ("outer", ""):
                mref = member.get("ref", "")
                if mref in way_pts_by_id:
                    outer_pts.extend(way_pts_by_id[mref])
        if not outer_pts:
            continue

        c_lat = sum(p[0] for p in outer_pts) / len(outer_pts)
        c_lon = sum(p[1] for p in outer_pts) / len(outer_pts)

        m_entry = _lookup_manifest(model_ref)
        use_lat = _parse_float(m_entry.get("lat"), c_lat) if m_entry and "lat" in m_entry else c_lat
        use_lon = _parse_float(m_entry.get("lon"), c_lon) if m_entry and "lon" in m_entry else c_lon
        heading = (
            _parse_float(m_entry.get("heading_deg"), 0.0)
            if m_entry and "heading_deg" in m_entry
            else _parse_float(tags.get("direction"), 0.0)
        )
        orient = (
            str(m_entry.get("coordinate_frame") or tags.get("orientation") or "ENU").strip().upper()
            if m_entry
            else str(tags.get("orientation") or "ENU").strip().upper()
        )
        hag = (
            _parse_float(m_entry.get("height_above_ground"))
            if m_entry and m_entry.get("height_above_ground") is not None
            else None
        )
        resolved = resolve_model_file(
            model_ref,
            osm_path=osm_path,
            models_dir=m_dir,
            manifest_dir=manifest_dir,
            project_dir=p_dir,
        )
        refs.append(
            Osm3DModelRef(
                osm_type="relation",
                osm_id=rid,
                model_ref=model_ref,
                lat=use_lat,
                lon=use_lon,
                heading_deg=heading,
                orientation=orient,
                height_above_ground=hag,
                min_height=parse_building_min_height(tags),
                name=str(tags.get("name") or (m_entry.get("name") if m_entry else "") or Path(model_ref).stem),
                tags=tags,
                footprint_geo=outer_pts,
                resolved_path=resolved,
                manifest_entry=m_entry,
            )
        )

    return refs, found_manifest


def _transform_vertices_to_world(
    verts: Sequence[tuple[float, float, float]],
    anchor_x: float,
    anchor_y: float,
    anchor_z: float,
    yaw_deg: float,
) -> list[tuple[float, float, float]]:
    """Applies Z-axis yaw rotation and translation to local vertices for NavMesh obstacles."""
    if abs(yaw_deg) < 1e-6:
        return [(v[0] + anchor_x, v[1] + anchor_y, v[2] + anchor_z) for v in verts]
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    out: list[tuple[float, float, float]] = []
    for x, y, z in verts:
        rx = x * c - y * s + anchor_x
        ry = x * s + y * c + anchor_y
        out.append((rx, ry, z + anchor_z))
    return out


def import_and_pack_osm_3d_models(
    model_refs: Sequence[Osm3DModelRef],
    project_coord_fn: Callable[[float, float], tuple[float, float, float]],
    meshes_dir: Path,
    textures_dir: Path,
    scale: float = 1.0,
) -> dict[str, Any]:
    """
    Loads all resolved OSM-referenced 3D models, packs each subpart into `.cmesh`
    + `Textures/*.png`, and returns:
      - 'layers': list of carla-map.json layer dicts (with world `transform` & `material_params`)
      - 'obstacle_surfaces': list of (world_verts, tris) for Recast NavMesh
      - 'loaded_way_ids': set of OSM way IDs whose 3D model loaded (suppresses duplicate extrusion)
      - 'loaded_ground_polygons': 2D CARLA footprint polygons of loaded ground-level way models
      - 'records': manifest summary dicts for Placements/osm_3d_models.json
      - 'missing': list of unresolved model_ref strings
      - 'errors': list of (model_ref, error_message) tuples
    """
    meshes_dir.mkdir(parents=True, exist_ok=True)
    textures_dir.mkdir(parents=True, exist_ok=True)

    layers: list[dict[str, Any]] = []
    obstacle_surfaces: list[tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]] = []
    loaded_way_ids: set[str] = set()
    loaded_ground_polygons: list[list[tuple[float, float]]] = []
    records: list[dict[str, Any]] = []
    missing: list[str] = []
    errors: list[tuple[str, str]] = []

    for idx, ref in enumerate(model_refs):
        if ref.resolved_path is None or not ref.resolved_path.is_file():
            missing.append(ref.model_ref)
            continue

        ext = ref.resolved_path.suffix.lower()
        is_enu = ref.orientation in ("ENU", "GLTF", "Y_UP", "")
        try:
            if ext in (".glb", ".gltf"):
                subparts: list[MeshSubpart] = parse_gltf_file(
                    ref.resolved_path,
                    scale=scale,
                    apply_node_transforms=True,
                    convert_yup_to_carla_zup=is_enu,
                    extract_materials=True,
                )
            elif ext == ".obj":
                subparts = parse_obj_file(
                    ref.resolved_path,
                    scale=scale,
                    swap_yz=is_enu,
                )
            else:
                errors.append((ref.model_ref, f"Unsupported model format '{ext}'"))
                continue
        except Exception as exc:
            errors.append((ref.model_ref, str(exc)))
            continue

        if not subparts:
            errors.append((ref.model_ref, "Model contained 0 valid mesh primitives"))
            continue

        ax, ay, az = project_coord_fn(ref.lat, ref.lon)
        scene_min_z = min(v[2] for sp in subparts for v in sp.vertices)
        scene_max_z = max(v[2] for sp in subparts for v in sp.vertices)

        if ref.height_above_ground is not None:
            z_offset = float(ref.height_above_ground)
        else:
            # Ground the lowest vertex to base_z + min_height when no manifest height is given
            z_offset = -scene_min_z + max(0.0, ref.min_height)

        world_z = az + z_offset
        grounded_min_z = world_z + scene_min_z
        grounded_max_z = world_z + scene_max_z

        stem = re.sub(r"[^\w\-.]", "_", ref.resolved_path.stem)
        model_layer_names: list[str] = []
        tot_verts = 0
        tot_tris = 0
        tex_count = 0

        for sp_idx, sp in enumerate(subparts):
            layer_name = f"OSM_3D_{stem}_{sp_idx}" if len(subparts) > 1 else f"OSM_3D_{stem}"
            cmesh_filename = f"{layer_name}.cmesh"
            cmesh_path = meshes_dir / cmesh_filename

            write_cmesh_file(
                cmesh_path,
                vertices=sp.vertices,
                triangles=sp.triangles,
                normals=sp.normals if sp.normals else None,
                uvs=sp.uvs if sp.uvs else None,
                colors=sp.colors if sp.colors else None,
            )

            mat_params = write_subpart_textures(
                sp,
                textures_dir=textures_dir,
                prefix=layer_name,
            )
            if mat_params:
                mat_preset = "custom_pbr"
                if any(k.endswith("_texture_path") for k in mat_params):
                    tex_count += 1
            else:
                mat_preset = "building_stone"

            layer_decl: dict[str, Any] = {
                "name": layer_name,
                "mesh_file": f"Meshes/{cmesh_filename}",
                "semantic_label": "Buildings",
                "material_preset": mat_preset,
                "enable_collision": True,
                "transform": {
                    "location": [round(ax, 3), round(ay, 3), round(world_z, 3)],
                    "rotation": [0.0, round(ref.heading_deg, 2), 0.0],
                    "scale": [1.0, 1.0, 1.0],
                },
            }
            if mat_params:
                layer_decl["material_params"] = mat_params

            layers.append(layer_decl)
            model_layer_names.append(layer_name)
            tot_verts += len(sp.vertices)
            tot_tris += len(sp.triangles)

            # World-space geometry for Recast NavMesh obstacle baking
            w_verts = _transform_vertices_to_world(
                sp.vertices, ax, ay, world_z, ref.heading_deg
            )
            obstacle_surfaces.append((w_verts, sp.triangles))

        if ref.osm_type in ("way", "relation"):
            loaded_way_ids.add(ref.osm_id)
            if ref.osm_type == "relation":
                loaded_way_ids.add(f"rel:{ref.osm_id}")
            if ref.footprint_geo and ref.min_height < 2.5:
                poly = [
                    (project_coord_fn(lat, lon)[0], project_coord_fn(lat, lon)[1])
                    for lat, lon in ref.footprint_geo
                ]
                if len(poly) >= 3:
                    loaded_ground_polygons.append(poly)

        records.append({
            "osm_type": ref.osm_type,
            "osm_id": ref.osm_id,
            "name": ref.name,
            "model_ref": ref.model_ref,
            "source_file": str(ref.resolved_path),
            "lat": round(ref.lat, 7),
            "lon": round(ref.lon, 7),
            "location": [round(ax, 3), round(ay, 3), round(world_z, 3)],
            "heading_deg": round(ref.heading_deg, 2),
            "orientation": ref.orientation,
            "height_above_ground": ref.height_above_ground,
            "grounded_z_range": [round(grounded_min_z, 2), round(grounded_max_z, 2)],
            "subparts": len(subparts),
            "vertices": tot_verts,
            "triangles": tot_tris,
            "textured_subparts": tex_count,
            "layers": model_layer_names,
        })

    return {
        "layers": layers,
        "obstacle_surfaces": obstacle_surfaces,
        "loaded_way_ids": loaded_way_ids,
        "loaded_ground_polygons": loaded_ground_polygons,
        "records": records,
        "missing": missing,
        "errors": errors,
    }


def _point_in_triangle_2d(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
) -> bool:
    """Barycentric 2D point-in-triangle test (inclusive of edges)."""
    v0x, v0y = cx - ax, cy - ay
    v1x, v1y = bx - ax, by - ay
    v2x, v2y = px - ax, py - ay
    dot00 = v0x * v0x + v0y * v0y
    dot01 = v0x * v1x + v0y * v1y
    dot02 = v0x * v2x + v0y * v2y
    dot11 = v1x * v1x + v1y * v1y
    dot12 = v1x * v2x + v1y * v2y
    denom = dot00 * dot11 - dot01 * dot01
    if abs(denom) < 1e-12:
        return False
    u = (dot11 * dot02 - dot01 * dot12) / denom
    v = (dot00 * dot12 - dot01 * dot02) / denom
    return u >= -1e-4 and v >= -1e-4 and (u + v) <= 1.0 + 1e-4


def find_overlapping_building_way_ids(
    footprints: Sequence[Any],
    obstacle_surfaces: Sequence[tuple[Sequence[tuple[float, float, float]], Sequence[tuple[int, int, int]]]],
    project_coord_fn: Callable[[float, float], tuple[float, float, float]],
    min_coverage: float = 0.20,
) -> set[str]:
    """
    Finds OSM building footprint way IDs whose 2D geometry is covered by any loaded
    3D model mesh (e.g. when a 3D landmark is referenced on an OSM <node> rather than
    on the building <way>, or when a single .glb bundles multiple adjacent landmarks).

    Uses exact 2D triangle coverage rather than bounding-box overlap so courtyard
    buildings and adjacent neighbors are never falsely suppressed.
    """
    if not footprints or not obstacle_surfaces:
        return set()

    # Precompute 2D bounding boxes and triangle lists per 3D submesh
    mesh_entries: list[tuple[float, float, float, float, list[tuple[float, float, float, float, tuple[float, float], tuple[float, float], tuple[float, float]]]]] = []
    for verts, tris in obstacle_surfaces:
        if not verts or not tris:
            continue
        xs = [v[0] for v in verts]
        ys = [v[1] for v in verts]
        mx0, mx1 = min(xs), max(xs)
        my0, my1 = min(ys), max(ys)
        tri_boxes = []
        for i0, i1, i2 in tris:
            a = (verts[i0][0], verts[i0][1])
            b = (verts[i1][0], verts[i1][1])
            c = (verts[i2][0], verts[i2][1])
            tri_boxes.append((
                min(a[0], b[0], c[0]),
                max(a[0], b[0], c[0]),
                min(a[1], b[1], c[1]),
                max(a[1], b[1], c[1]),
                a,
                b,
                c,
            ))
        mesh_entries.append((mx0, mx1, my0, my1, tri_boxes))

    if not mesh_entries:
        return set()

    suppressed: set[str] = set()
    for fp in footprints:
        pts = [(project_coord_fn(lat, lon)[0], project_coord_fn(lat, lon)[1]) for lat, lon in fp.nodes]
        if len(pts) < 3:
            continue
        px0 = min(p[0] for p in pts)
        px1 = max(p[0] for p in pts)
        py0 = min(p[1] for p in pts)
        py1 = max(p[1] for p in pts)

        # Sample polygon vertices, edge midpoints, and centroid
        samples = list(pts)
        n_pts = len(pts)
        for i in range(n_pts):
            p, q = pts[i], pts[(i + 1) % n_pts]
            samples.append((0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])))
        cx = sum(p[0] for p in pts) / n_pts
        cy = sum(p[1] for p in pts) / n_pts
        samples.append((cx, cy))

        for mx0, mx1, my0, my1, tri_boxes in mesh_entries:
            if px1 < mx0 or px0 > mx1 or py1 < my0 or py0 > my1:
                continue

            hits = 0
            centroid_hit = False
            for idx_s, (sx, sy) in enumerate(samples):
                if sx < mx0 or sx > mx1 or sy < my0 or sy > my1:
                    continue
                for tx0, tx1, ty0, ty1, a, b, c in tri_boxes:
                    if tx0 <= sx <= tx1 and ty0 <= sy <= ty1:
                        if _point_in_triangle_2d(sx, sy, a[0], a[1], b[0], b[1], c[0], c[1]):
                            hits += 1
                            if idx_s == len(samples) - 1:
                                centroid_hit = True
                            break

            coverage = hits / len(samples)
            if coverage >= min_coverage or (centroid_hit and coverage > 0.10):
                suppressed.add(fp.osm_id)
                break

    return suppressed


def save_osm_3d_models_manifest(
    result: dict[str, Any],
    output_path: Path,
    source_manifest: Path | None = None,
) -> Path:
    """Serializes the packed 3D landmark models manifest into Placements/osm_3d_models.json."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_manifest": str(source_manifest) if source_manifest else None,
        "counts": {
            "loaded_models": len(result["records"]),
            "missing_models": len(result["missing"]),
            "failed_models": len(result["errors"]),
            "total_layers": len(result["layers"]),
            "suppressed_building_ways": len(result["loaded_way_ids"]),
            "total_vertices": sum(r["vertices"] for r in result["records"]),
            "total_triangles": sum(r["triangles"] for r in result["records"]),
        },
        "models": result["records"],
        "missing": result["missing"],
        "errors": [{"model_ref": m, "error": e} for m, e in result["errors"]],
    }
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output_path
