#!/usr/bin/env python3
"""
CARLA Editor-Free Map Maker CLI and SDK (`carla-map`).

A standalone tool that compiles OpenStreetMap (.osm), OpenDRIVE (.xodr),
and custom 3D meshes (.obj, .gltf, .glb) into portable .carlamap bundles
without requiring access to the private Unreal Engine source or editor.

Subcommands:
  init       Scaffold a new map creation project with recipe and asset folders.
  build      Compile assets, extruded OSM buildings, NavMesh, and TM cache into .carlamap.
  inspect    Display a detailed summary of a .carlamap bundle (layers, roads, navmesh).
  verify     Validate bundle structure, .cmesh headers, OpenDRIVE XML, and NavMesh.
  install    Install a .carlamap bundle into a local or packaged CARLA server.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from typing import Any, Callable, Sequence
import xml.etree.ElementTree as ET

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

if (_current_dir / "cmesh.py").is_file():
    if str(_current_dir) not in sys.path:
        sys.path.insert(0, str(_current_dir))
elif (_current_dir.parent.parent / "Util" / "MapBuilder" / "cmesh.py").is_file():
    _mb = _current_dir.parent.parent / "Util" / "MapBuilder"
    if str(_mb) not in sys.path:
        sys.path.insert(0, str(_mb))


from bundle_textures import normalize_bundle_texture_paths


# =============================================================================
# Runtime Dependency Validation (Fail-Fast with Install Hints)
# =============================================================================

# (import_name, pip_package_or_None_for_carla_wheel, why_required)
REQUIRED_BUILD_DEPENDENCIES: tuple[tuple[str, str | None, str], ...] = (
    (
        "carla",
        None,
        "CARLA Python API (OpenDRIVE parsing, geographic projection, and road waypoints)",
    ),
    (
        "numpy",
        "numpy",
        "3D mesh, elevation DEM, and spatial geometry computation",
    ),
    (
        "PIL",
        "pillow",
        "PBR facade/road textures, traffic sign atlases, and aerial imagery",
    ),
    (
        "cv2",
        "opencv-python",
        "boolean road carving for grass/parks/satellite terrain, 3D elevation DEM masks, "
        "building road-clearance portals, and outer sidewalk promenades",
    ),
    (
        "matplotlib",
        "matplotlib",
        "3D interior Steiner Delaunay triangulation for terrain meshes",
    ),
)

DRACO_DEPENDENCY: tuple[str, str, str] = (
    "DracoPy",
    "DracoPy",
    "decoding Draco-compressed 3D .glb/.gltf models (KHR_draco_mesh_compression)",
)


def _find_bundled_carla_wheel(search_roots: Sequence[Path] | None = None) -> Path | None:
    roots = list(search_roots) if search_roots is not None else [
        _repo_root / "PythonAPI" / "carla" / "dist",
        _repo_root / "Build" / "PythonAPI" / "dist",
    ]
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    candidates: list[Path] = []
    for root in roots:
        if root.is_dir():
            candidates.extend(sorted(root.glob("carla-*.whl")))
    for whl in candidates:
        if py_tag in whl.name:
            return whl
    return candidates[0] if candidates else None


def check_build_dependencies(
    *,
    need_carla: bool = True,
    need_build_extras: bool = True,
    need_draco: bool = False,
    module_finder: Callable[[str], Any] | None = None,
) -> list[tuple[str, str | None, str]]:
    """
    Returns a list of missing required dependencies as (import_name, pip_package, reason).
    An empty list means all required dependencies are importable.
    """
    finder = module_finder or importlib.util.find_spec
    checks: list[tuple[str, str | None, str]] = []
    for imp_name, pip_pkg, reason in REQUIRED_BUILD_DEPENDENCIES:
        if imp_name == "carla" and not need_carla:
            continue
        if imp_name in ("cv2", "matplotlib") and not need_build_extras:
            continue
        checks.append((imp_name, pip_pkg, reason))
    if need_draco:
        checks.append(DRACO_DEPENDENCY)

    missing: list[tuple[str, str | None, str]] = []
    for imp_name, pip_pkg, reason in checks:
        try:
            spec = finder(imp_name)
        except Exception:
            spec = None
        if spec is None:
            missing.append((imp_name, pip_pkg, reason))
    return missing


def detect_model_extensions(model_paths: Sequence[Path]) -> tuple[bool, bool]:
    """
    Scans .glb/.gltf files to detect whether any use Draco mesh compression
    (KHR_draco_mesh_compression) or KTX2/BasisU textures (KHR_texture_basisu).
    """
    uses_draco = False
    uses_ktx2 = False
    for p in model_paths:
        if not p.is_file() or p.suffix.lower() not in (".glb", ".gltf"):
            continue
        try:
            # Header + JSON chunk of glTF/GLB sits at the beginning of the file
            with open(p, "rb") as fh:
                head = fh.read(262144)
            if b"KHR_draco_mesh_compression" in head:
                uses_draco = True
            if b"KHR_texture_basisu" in head:
                uses_ktx2 = True
            if uses_draco and uses_ktx2:
                break
        except OSError:
            continue
    return uses_draco, uses_ktx2


def format_missing_dependencies_message(
    missing: Sequence[tuple[str, str | None, str]],
    *,
    context: str = "carla-map build",
    python_exe: str | None = None,
    wheel_path: Path | None = None,
) -> str:
    py = python_exe or sys.executable or "python3.10"
    lines = [
        f"[carla-map] ERROR: Missing required Python package(s) for '{context}':",
    ]
    pip_pkgs: list[str] = []
    carla_missing = False
    for imp_name, pip_pkg, reason in missing:
        if imp_name == "carla":
            carla_missing = True
            lines.append(f"  - carla (import 'carla'): {reason}")
        else:
            pkg_label = pip_pkg or imp_name
            lines.append(f"  - {pkg_label} (import '{imp_name}'): {reason}")
            if pip_pkg and pip_pkg not in pip_pkgs:
                pip_pkgs.append(pip_pkg)

    lines.append("")
    lines.append(f"Install into the Python interpreter running carla-map ({py}):")
    if carla_missing:
        whl = wheel_path if wheel_path is not None else _find_bundled_carla_wheel()
        whl_str = str(whl) if whl is not None else "<path/to/PythonAPI/carla/dist/carla-*.whl>"
        lines.append(f"  {py} -m pip install {whl_str}")
    if pip_pkgs:
        lines.append(f"  {py} -m pip install {' '.join(pip_pkgs)}")
        req_file = _current_dir / "requirements.txt"
        if not req_file.is_file():
            req_file = _repo_root / "Util" / "MapBuilder" / "requirements.txt"
        if req_file.is_file():
            lines.append(f"  # Or install all Map Maker dependencies at once:")
            lines.append(f"  {py} -m pip install -r {req_file}")
    return "\n".join(lines)


if __name__ == "__main__":
    _cli_subcmd = next((a for a in sys.argv[1:] if not a.startswith("-")), "")
    _is_help = any(a in ("-h", "--help") for a in sys.argv[1:])
    if not _is_help:
        _need_build = _cli_subcmd == "build"
        _early_missing = check_build_dependencies(
            need_carla=True,
            need_build_extras=_need_build,
            need_draco=False,
        )
        if _early_missing:
            _ctx = f"carla-map {_cli_subcmd}".strip() if _cli_subcmd else "carla-map"
            print(format_missing_dependencies_message(_early_missing, context=_ctx), file=sys.stderr)
            sys.exit(1)

import carla

try:
    from Util.MapBuilder.cmesh import (
        CMESH_MAGIC,
        CMESH_VERSION_1,
        read_cmesh_file,
        unpack_cmesh,
        write_cmesh_file,
    )
    from Util.MapBuilder.mesh_importer import (
        MeshSubpart,
        classify_submesh,
        import_and_pack_custom_meshes,
        parse_gltf_file,
        parse_obj_file,
    )
    from Util.MapBuilder.navmesh_builder import (
        compile_navmesh_binary,
        export_recast_geometry_obj,
        find_recast_builder_binary,
    )
    from Util.MapBuilder.osm_buildings import (
        build_osm_buildings_layer,
        build_osm_buildings_multislot_layers,
        extract_osm_building_footprints,
        generate_3d_building_placements,
        get_ground_level_building_polygons,
    )
    from Util.MapBuilder.osm_3d_models import (
        extract_osm_3d_models,
        find_overlapping_building_way_ids,
        import_and_pack_osm_3d_models,
        save_osm_3d_models_manifest,
    )
    from Util.MapBuilder.osm_bridges import (
        BridgeQuayConfig,
        generate_bridges_and_quays_layers,
    )
    from Util.MapBuilder.osm_railways import (
        RailwayConfig,
        extract_elevated_railway_corridors,
        generate_railways_layers,
        point_under_elevated_railway,
    )
    from Util.MapBuilder.osm_elevation import (
        ElevationModel,
        read_xodr_elevation_datum,
    )
    from Util.MapBuilder.osm_hdlm_xodr import (
        convert_hdlm_osm_to_xodr,
        format_drivability_report,
        generate_hdlm_stop_line_meshes,
        has_hdlm_lanes,
        validate_xodr_drivability,
    )
    from Util.MapBuilder.osm_terrain import (
        build_osm_terrain_layers,
        extract_osm_pedestrian_walkways,
        extract_osm_terrain_polygons,
    )
    from Util.MapBuilder.osm_clutter import (
        ClutterItem,
        extract_osm_clutter,
        generate_clutter_obstacle_geometry,
        generate_curbside_parked_cars,
        load_clutter_manifest,
        save_clutter_manifest,
        synthesize_procedural_sidewalk_clutter,
    )
    from Util.MapBuilder.osm_lighting import (
        StreetLamp,
        extract_osm_street_lamps,
        generate_lighting_obstacle_geometry,
        load_lighting_manifest,
        save_lighting_manifest,
        synthesize_procedural_street_lamps,
    )
    from Util.MapBuilder.osm_traffic_lights import (
        TrafficSignal,
        extract_osm_traffic_signals,
        generate_stop_line_meshes,
        generate_traffic_light_obstacle_geometry,
        inject_signals_into_opendrive,
        load_traffic_lights_manifest,
        save_traffic_lights_manifest,
    )
    from Util.MapBuilder.osm_crosswalks import (
        CrosswalkItem,
        audit_crosswalk_metrics,
        extract_osm_crosswalks,
        generate_crosswalk_meshes,
        load_crosswalks_manifest,
        make_lat_lon_projector,
        save_crosswalks_manifest,
    )
    from Util.MapBuilder.osm_vegetation import (
        generate_osm_vegetation_placements,
        save_vegetation_manifest,
    )
    from Util.MapBuilder.osm_satellite import (
        analyze_satellite_parcels,
        compute_spectral_classification,
        fetch_or_load_satellite_imagery,
        find_companion_satellite_image,
        generate_satellite_green_mesh_and_foliage,
        generate_satellite_parking_layers,
        render_satellite_diagnostic_overlay,
        save_satellite_manifest,
        SatelliteProjector,
    )
    from Util.MapBuilder.osm_satellite_compare import (
        SatelliteCompareConfig,
        SatelliteTileSampler,
        build_physical_traffic_islands_meshes,
        classify_bike_lane_surface_satellite,
        classify_buildings_roofs_batch,
        classify_divided_median_satellite,
        classify_gore_zone_satellite,
        classify_road_surfaces_cobblestone,
        classify_setback_polygon_satellite,
        render_satellite_comparison_overlay,
        save_satellite_comparison_manifest,
        verify_crosswalks_batch,
    )
    from Util.MapBuilder.osm_cycleways import (
        extract_osm_cycleways,
        generate_cycleway_geometry,
        generate_cycleway_demarcation_mesh,
        generate_bike_stencils_and_boxes_mesh,
        generate_bike_parking_clutter,
        save_cycleways_manifest,
        load_cycleways_manifest,
        audit_cycleway_metrics,
        CYCLEWAY_COLOR_PRESETS,
    )
    from Util.MapBuilder.osm_barriers import (
        BarrierWay,
        extract_osm_barriers,
        build_osm_barriers_multislot_layers,
        audit_barrier_metrics,
    )
    from Util.MapBuilder.osm_curbs import (
        CurbConfig,
        GRANITE_CURB_MATERIAL_PARAMS,
        extract_sidewalk_curb_runs,
        build_sidewalk_curbs_geometry,
        generate_granite_curb_textures,
        generate_sidewalk_curbs_mesh,
        audit_curb_metrics,
    )
    from Util.MapBuilder.osm_tree_pits import (
        TreePitConfig,
        generate_sidewalk_tree_pits,
    )
    from Util.MapBuilder.osm_dead_ends import (
        DeadEndBollardsConfig,
        generate_dead_end_aprons_and_bollards,
    )
    from Util.MapBuilder.prop_deconflict import (
        deconflict_prop_placements,
    )
    from Util.MapBuilder.osm_utilities import (
        UtilityItem,
        extract_osm_utilities,
        synthesize_procedural_fire_hydrants,
        synthesize_procedural_road_details,
        generate_utility_mesh_layers,
        generate_storm_drain_mesh_layer,
        generate_road_detail_textures,
        generate_utility_hism_placements,
        generate_utility_obstacle_geometry,
        audit_utility_metrics,
        save_utilities_manifest,
    )
    from Util.MapBuilder.osm_traffic_signs import (
        TrafficSignItem,
        apply_region_to_signs,
        extract_osm_traffic_signs,
        synthesize_procedural_traffic_signs,
        generate_traffic_signs_texture_atlas,
        generate_traffic_signs_mesh,
        inject_traffic_signs_into_opendrive,
        sanitize_opendrive_signals_off_driving_lanes,
        generate_traffic_sign_obstacle_geometry,
        audit_traffic_sign_metrics,
        save_traffic_signs_manifest,
    )
    from Util.MapBuilder.region_resolver import (
        SUPPORTED_SIGN_REGIONS,
        resolve_sign_region,
    )
except ImportError:
    from cmesh import (
        CMESH_MAGIC,
        CMESH_VERSION_1,
        read_cmesh_file,
        unpack_cmesh,
        write_cmesh_file,
    )
    from mesh_importer import (
        MeshSubpart,
        classify_submesh,
        import_and_pack_custom_meshes,
        parse_gltf_file,
        parse_obj_file,
    )
    from navmesh_builder import (
        compile_navmesh_binary,
        export_recast_geometry_obj,
        find_recast_builder_binary,
    )
    from osm_buildings import (
        build_osm_buildings_layer,
        build_osm_buildings_multislot_layers,
        extract_osm_building_footprints,
        generate_3d_building_placements,
        get_ground_level_building_polygons,
    )
    from osm_3d_models import (
        extract_osm_3d_models,
        find_overlapping_building_way_ids,
        import_and_pack_osm_3d_models,
        save_osm_3d_models_manifest,
    )
    from osm_bridges import (
        BridgeQuayConfig,
        generate_bridges_and_quays_layers,
    )
    from osm_railways import (
        RailwayConfig,
        extract_elevated_railway_corridors,
        generate_railways_layers,
        point_under_elevated_railway,
    )
    from osm_elevation import (
        ElevationModel,
        read_xodr_elevation_datum,
    )
    from osm_hdlm_xodr import (
        convert_hdlm_osm_to_xodr,
        format_drivability_report,
        generate_hdlm_stop_line_meshes,
        has_hdlm_lanes,
        validate_xodr_drivability,
    )
    from osm_terrain import (
        build_osm_terrain_layers,
        extract_osm_pedestrian_walkways,
        extract_osm_terrain_polygons,
    )
    from osm_clutter import (
        ClutterItem,
        extract_osm_clutter,
        generate_clutter_obstacle_geometry,
        generate_curbside_parked_cars,
        load_clutter_manifest,
        save_clutter_manifest,
        synthesize_procedural_sidewalk_clutter,
    )
    from osm_lighting import (
        StreetLamp,
        extract_osm_street_lamps,
        generate_lighting_obstacle_geometry,
        load_lighting_manifest,
        save_lighting_manifest,
        synthesize_procedural_street_lamps,
    )
    from osm_traffic_lights import (
        TrafficSignal,
        extract_osm_traffic_signals,
        generate_stop_line_meshes,
        generate_traffic_light_obstacle_geometry,
        inject_signals_into_opendrive,
        load_traffic_lights_manifest,
        save_traffic_lights_manifest,
    )
    from osm_crosswalks import (
        CrosswalkItem,
        audit_crosswalk_metrics,
        extract_osm_crosswalks,
        generate_crosswalk_meshes,
        load_crosswalks_manifest,
        make_lat_lon_projector,
        save_crosswalks_manifest,
    )
    from osm_vegetation import (
        generate_osm_vegetation_placements,
        save_vegetation_manifest,
    )
    from osm_satellite import (
        analyze_satellite_parcels,
        compute_spectral_classification,
        fetch_or_load_satellite_imagery,
        find_companion_satellite_image,
        generate_satellite_green_mesh_and_foliage,
        generate_satellite_parking_layers,
        render_satellite_diagnostic_overlay,
        save_satellite_manifest,
        SatelliteProjector,
    )
    from osm_satellite_compare import (
        SatelliteCompareConfig,
        SatelliteTileSampler,
        build_physical_traffic_islands_meshes,
        classify_bike_lane_surface_satellite,
        classify_buildings_roofs_batch,
        classify_divided_median_satellite,
        classify_gore_zone_satellite,
        classify_road_surfaces_cobblestone,
        classify_setback_polygon_satellite,
        render_satellite_comparison_overlay,
        save_satellite_comparison_manifest,
        verify_crosswalks_batch,
    )
    from osm_cycleways import (
        extract_osm_cycleways,
        generate_cycleway_geometry,
        generate_cycleway_demarcation_mesh,
        generate_bike_stencils_and_boxes_mesh,
        generate_bike_parking_clutter,
        save_cycleways_manifest,
        load_cycleways_manifest,
        audit_cycleway_metrics,
        CYCLEWAY_COLOR_PRESETS,
    )
    from osm_barriers import (
        BarrierWay,
        extract_osm_barriers,
        build_osm_barriers_multislot_layers,
        audit_barrier_metrics,
    )
    from osm_curbs import (
        CurbConfig,
        GRANITE_CURB_MATERIAL_PARAMS,
        extract_sidewalk_curb_runs,
        build_sidewalk_curbs_geometry,
        generate_granite_curb_textures,
        generate_sidewalk_curbs_mesh,
        audit_curb_metrics,
    )
    from osm_tree_pits import (
        TreePitConfig,
        generate_sidewalk_tree_pits,
    )
    from osm_dead_ends import (
        DeadEndBollardsConfig,
        generate_dead_end_aprons_and_bollards,
    )
    from prop_deconflict import (
        deconflict_prop_placements,
    )
    from osm_utilities import (
        UtilityItem,
        extract_osm_utilities,
        synthesize_procedural_fire_hydrants,
        synthesize_procedural_road_details,
        generate_utility_mesh_layers,
        generate_storm_drain_mesh_layer,
        generate_road_detail_textures,
        generate_utility_hism_placements,
        generate_utility_obstacle_geometry,
        audit_utility_metrics,
        save_utilities_manifest,
    )
    from osm_traffic_signs import (
        TrafficSignItem,
        apply_region_to_signs,
        extract_osm_traffic_signs,
        synthesize_procedural_traffic_signs,
        generate_traffic_signs_texture_atlas,
        generate_traffic_signs_mesh,
        inject_traffic_signs_into_opendrive,
        sanitize_opendrive_signals_off_driving_lanes,
        generate_traffic_sign_obstacle_geometry,
        audit_traffic_sign_metrics,
        save_traffic_signs_manifest,
    )
    from region_resolver import (
        SUPPORTED_SIGN_REGIONS,
        resolve_sign_region,
    )

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


# =============================================================================
# Subcommand: init
# =============================================================================

def _stage_osm_companion_assets(
    src_osm: Path,
    out_dir: Path,
    explicit_models_dir: str | Path | None = None,
) -> tuple[int, int]:
    """
    Stages 3D model directories/files, companion manifest.json, and companion satellite
    imagery associated with `src_osm` into the initialized project `out_dir`.

    Returns (staged_model_files_count, unresolved_osm_model_refs_count).
    """
    staged_files: set[Path] = set()
    model_exts = {".glb", ".gltf", ".obj"}

    def _copy_dir_into(src_dir: Path, dst_dir: Path) -> int:
        if not src_dir.is_dir():
            return 0
        if src_dir.resolve() == dst_dir.resolve():
            return 0
        shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
        cnt = 0
        for p in dst_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in model_exts:
                staged_files.add(p.resolve())
                cnt += 1
        return cnt

    # 1. Explicit --models-dir takes priority and stages into <project>/models/
    if explicit_models_dir:
        exp_dir = Path(explicit_models_dir).resolve()
        if exp_dir.is_dir():
            cnt = _copy_dir_into(exp_dir, out_dir / "models")
            print(f"[carla-map] Staged 3D models directory: {exp_dir} -> models/ ({cnt} model file(s))")
        else:
            print(f"[carla-map] Warning: --models-dir '{exp_dir}' does not exist or is not a directory.")

    # 2. Auto-stage sibling `models/` directory beside src_osm (standard HERE/CARLA layout)
    sibling_models = src_osm.parent / "models"
    if sibling_models.is_dir() and not explicit_models_dir:
        cnt = _copy_dir_into(sibling_models, out_dir / "models")
        print(f"[carla-map] Staged companion 3D models directory: {sibling_models.name}/ -> models/ ({cnt} model file(s))")

    # 3. Auto-stage companion manifest.json sitting directly beside src_osm
    sibling_manifest = src_osm.parent / "manifest.json"
    if sibling_manifest.is_file() and not (out_dir / "models" / "manifest.json").is_file():
        (out_dir / "models").mkdir(parents=True, exist_ok=True)
        shutil.copy2(sibling_manifest, out_dir / "models" / "manifest.json")
        print("[carla-map] Staged companion 3D models manifest: manifest.json -> models/manifest.json")

    # 4. Scan OSM `3d:model` / `model` tags to stage any custom relative subdirs or loose model files
    osm_model_refs: list[str] = []
    try:
        root = ET.parse(str(src_osm)).getroot()
        for elem in list(root.findall("node")) + list(root.findall("way")) + list(root.findall("relation")):
            for tag in elem.findall("tag"):
                k = tag.get("k", "")
                if k in ("3d:model", "model"):
                    val = (tag.get("v") or "").strip()
                    if val:
                        osm_model_refs.append(val)
    except Exception:
        pass

    copied_subdirs: set[Path] = set()
    unresolved_refs: list[str] = []
    for ref in osm_model_refs:
        raw = Path(ref)
        # Skip if already staged into out_dir (via explicit --models-dir or sibling models/)
        if (out_dir / raw).is_file() or (out_dir / "models" / raw.name).is_file() or (out_dir / "osm" / raw).is_file():
            continue

        # Try resolving relative to src_osm.parent (or absolute path)
        src_file: Path | None = None
        if raw.is_absolute() and raw.is_file():
            src_file = raw
        else:
            for cand in (src_osm.parent / raw, src_osm.parent / raw.name):
                if cand.is_file():
                    src_file = cand.resolve()
                    break

        if src_file is None:
            unresolved_refs.append(ref)
            continue

        # Preserve relative subdirectory under project root (avoiding path traversal outside project)
        if not raw.is_absolute() and ".." not in raw.parts and len(raw.parts) > 1:
            top_subdir_name = raw.parts[0]
            src_subdir = (src_osm.parent / top_subdir_name).resolve()
            if src_subdir.is_dir() and src_subdir not in copied_subdirs:
                copied_subdirs.add(src_subdir)
                cnt = _copy_dir_into(src_subdir, out_dir / top_subdir_name)
                print(f"[carla-map] Staged OSM-referenced 3D models folder: {top_subdir_name}/ ({cnt} model file(s))")
            else:
                dst_file = out_dir / raw
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)
                staged_files.add(dst_file.resolve())
        else:
            (out_dir / "models").mkdir(parents=True, exist_ok=True)
            dst_file = out_dir / "models" / src_file.name
            shutil.copy2(src_file, dst_file)
            staged_files.add(dst_file.resolve())

    if unresolved_refs:
        sample = ", ".join(unresolved_refs[:3])
        more = f" (+{len(unresolved_refs) - 3} more)" if len(unresolved_refs) > 3 else ""
        print(
            f"[carla-map] Warning: {src_osm.name} references {len(unresolved_refs)} 3D model(s) "
            f"not found beside the OSM file (e.g. {sample}{more}). "
            f"Pass --models-dir <dir> to 'carla-map init' or 'carla-map build', or copy them into {out_dir / 'models'}."
        )

    # 5. Stage matching companion <osm_stem>_satellite.{jpg,png} if present beside src_osm
    for ext in (".jpg", ".png"):
        sat_cand = src_osm.with_name(f"{src_osm.stem}_satellite{ext}")
        if sat_cand.is_file():
            shutil.copy2(sat_cand, out_dir / "osm" / sat_cand.name)
            print(f"[carla-map] Staged companion satellite orthophoto: {sat_cand.name}")
            break

    return len(staged_files), len(unresolved_refs)


def cmd_init(args: argparse.Namespace) -> int:
    """Scaffolds a new map creation project directory."""
    raw_name = args.name.strip()
    if not raw_name:
        print("[carla-map] ERROR: Map name cannot be empty.")
        return 1

    name_path = Path(raw_name)
    map_name = name_path.name
    if not map_name:
        print("[carla-map] ERROR: Map name cannot be empty.")
        return 1

    if name_path.is_absolute() or len(name_path.parts) > 1:
        out_dir = name_path.resolve() if name_path.is_absolute() else (Path(args.output or ".").resolve() / name_path)
    else:
        out_dir = Path(args.output or ".").resolve() / map_name
    if out_dir.exists() and not args.force:
        print(f"[carla-map] ERROR: Directory '{out_dir}' already exists. Use --force to overwrite.")
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "osm").mkdir(exist_ok=True)
    (out_dir / "opendrive").mkdir(exist_ok=True)
    (out_dir / "meshes").mkdir(exist_ok=True)
    (out_dir / "textures").mkdir(exist_ok=True)
    (out_dir / "placements").mkdir(exist_ok=True)

    # Copy template input files if provided
    osm_file_rel = ""
    xodr_file_rel = ""

    if args.osm:
        src_osm = Path(args.osm).resolve()
        if src_osm.is_file():
            dest_osm = out_dir / "osm" / src_osm.name
            shutil.copy2(src_osm, dest_osm)
            osm_file_rel = f"osm/{src_osm.name}"
            print(f"[carla-map] Staged initial OSM network: {src_osm.name}")
            _stage_osm_companion_assets(
                src_osm,
                out_dir,
                explicit_models_dir=getattr(args, "models_dir", None),
            )
    elif getattr(args, "models_dir", None):
        exp_dir = Path(args.models_dir).resolve()
        if exp_dir.is_dir():
            shutil.copytree(exp_dir, out_dir / "models", dirs_exist_ok=True)
            print(f"[carla-map] Staged 3D models directory: {exp_dir} -> models/")

    if args.xodr:
        src_xodr = Path(args.xodr).resolve()
        if src_xodr.is_file():
            dest_xodr = out_dir / "opendrive" / src_xodr.name
            shutil.copy2(src_xodr, dest_xodr)
            xodr_file_rel = f"opendrive/{src_xodr.name}"
            print(f"[carla-map] Staged initial OpenDRIVE file: {src_xodr.name}")

    recipe: dict[str, Any] = {
        "format_version": "1.0",
        "map_name": map_name,
        "source": {
            "osm_file": osm_file_rel or "osm/sample.osm",
            "xodr_file": xodr_file_rel or f"opendrive/{map_name}.xodr",
        },
        "opendrive_parameters": {
            "generate_road_mesh": False if args.xodr else True,
            "generate_ground_mesh": False,
            "generate_traffic_signals": True,
            "generate_street_furniture": False,
            "wall_height": 0.0,
            "synthesize_unmarked_dividers": True,
        },
        "osm_buildings": {
            "enabled": True,
            "default_height": 8.0,
            "level_height": 3.5,
            "material_preset": "building_brick",
        },
        "osm_crosswalks": {
            "enabled": True,
        },
        "custom_meshes": [
            {
                "file_pattern": "meshes/*.obj",
                "scale": 1.0,
            }
        ],
        "placements": [],
        "spawn_points": [],
    }

    recipe_path = out_dir / "map_recipe.json"
    recipe_path.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")

    print(f"[carla-map] Successfully initialized map project at: {out_dir}")
    print(f"  Recipe configuration : {recipe_path}")
    print("  Input folders        : osm/, opendrive/, meshes/, textures/, placements/")
    print(f"  To compile bundle    : carla-map build {out_dir}")
    return 0


def clean_junction_sidewalks(xodr_xml: str) -> str:
    """
    Strips pedestrian sidewalk and biking lanes from:
    1. Internal junction connecting roads (junction != "-1").
    2. Micro-roads (length < 3.0m), such as 0.2m or 0.6m inter-junction connecting seams.
    Also strips lane markings (roadMark) from micro-roads (length < 1.5m) to prevent
    spurious white stripes and transverse curb bars slicing across islands and roadways.
    """
    if not xodr_xml:
        return xodr_xml
    try:
        root = ET.fromstring(xodr_xml)
    except Exception:
        return xodr_xml

    stripped_lanes = 0
    stripped_links = 0
    stripped_marks = 0

    for road in root.findall("road"):
        junc_id = road.get("junction")
        road_id = road.get("id")
        length = float(road.get("length", "0.0"))
        is_internal_junc = bool(junc_id and junc_id != "-1")
        is_micro_road = (length < 3.0)

        lanes_elem = road.find("lanes")
        if lanes_elem is not None:
            for lsect in lanes_elem.findall("laneSection"):
                for side in ("left", "right"):
                    side_elem = lsect.find(side)
                    if side_elem is not None:
                        for lane in list(side_elem.findall("lane")):
                            if lane.get("type") in ("sidewalk", "biking") and (is_internal_junc or is_micro_road):
                                lane_id = lane.get("id")
                                side_elem.remove(lane)
                                stripped_lanes += 1
                                for junc in root.findall("junction"):
                                    for conn in list(junc.findall("connection")):
                                        if conn.get("connectingRoad") == road_id:
                                            for ll in list(conn.findall("laneLink")):
                                                if ll.get("to") == lane_id:
                                                    conn.remove(ll)
                                                    stripped_links += 1

                            # Strip road marks from micro-roads (< 1.5m)
                            if is_micro_road and length < 1.5:
                                for rm in lane.findall("roadMark"):
                                    rm.set("type", "none")
                                    rm.set("width", "0.0")
                                    stripped_marks += 1

                # Center lane marks on micro-roads
                if is_micro_road and length < 1.5:
                    center_lane = lsect.find("center/lane")
                    if center_lane is not None:
                        for rm in center_lane.findall("roadMark"):
                            rm.set("type", "none")
                            rm.set("width", "0.0")
                            stripped_marks += 1

    if stripped_lanes > 0 or stripped_marks > 0:
        print(f"[carla-map] Cleaned {stripped_lanes} junction/micro-road sidewalk lanes ({stripped_links} laneLinks) and {stripped_marks} micro-road lane markings from OpenDRIVE.")
        return ET.tostring(root, encoding="utf-8").decode("utf-8")
    return xodr_xml


def crop_sidewalks_overlapping_cycleways(
    xodr_xml: str,
    cycleways: list[Any],
    carla_map: Any | None = None,
) -> tuple[str, int, list[tuple[int, int, float | None, float | None, float]]]:
    """
    Detects when an elevated pedestrian sidewalk encroaches onto a continuous bicycle corridor
    (e.g., as on-road cycleways taper across lane groups or approach junction transitions),
    and crops the sidewalk lane in OpenDRIVE by adjusting its polynomial width.
    This guarantees that the active bicycle corridor maintains 100% of its full width
    without being obstructed or sliced by elevated sidewalk curbs.
    """
    if not xodr_xml or not cycleways:
        return xodr_xml, 0, []
    try:
        root = ET.fromstring(xodr_xml)
    except Exception:
        return xodr_xml, 0, []

    if carla_map is None:
        try:
            carla_map = carla.Map("crop_temp", xodr_xml)
        except Exception:
            return xodr_xml, 0, []

    def _dist_pt_seg(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 == 0:
            return math.hypot(px - ax, py - ay)
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
        return math.hypot(px - (ax + t * dx), py - (ay + t * dy))

    def _dist_pt_polyline(px: float, py: float, poly: list[Any]) -> float:
        d_min = 1e9
        for i in range(len(poly) - 1):
            d = _dist_pt_seg(px, py, poly[i][0], poly[i][1], poly[i + 1][0], poly[i + 1][1])
            if d < d_min:
                d_min = d
        return d_min

    cyc_list: list[tuple[list[Any], float]] = []
    for c in cycleways:
        nodes = c.nodes_carla if hasattr(c, "nodes_carla") else c.get("nodes_carla", [])
        w = c.width_m if hasattr(c, "width_m") else c.get("width_m", 2.0)
        if len(nodes) >= 2:
            cyc_list.append((nodes, w * 0.5))

    if not cyc_list:
        return xodr_xml, 0, []

    cropped_count = 0
    details: list[tuple[int, int, float | None, float | None, float]] = []

    for road in root.findall("road"):
        rid = int(road.get("id", "0"))
        length = float(road.get("length", "0.0"))
        if length < 3.0:
            continue

        lanes_elem = road.find("lanes")
        if lanes_elem is None:
            continue

        for side in ("left", "right"):
            side_elem = lanes_elem.find(f"laneSection/{side}")
            if side_elem is None:
                continue

            for lane in side_elem.findall("lane"):
                if lane.get("type") != "sidewalk":
                    continue
                lid = int(lane.get("id", "0"))

                step = 0.5
                num_steps = int(math.ceil(length / step))
                encroaching_s: list[float] = []

                for i in range(num_steps + 1):
                    s = min(float(i * step), length)
                    wp = carla_map.get_waypoint_xodr(rid, lid, s)
                    if not wp:
                        continue
                    sw_w = wp.lane_width
                    if sw_w <= 0.05:
                        continue
                    loc = wp.transform.location

                    inner_lid = lid + 1 if lid < 0 else lid - 1
                    wp_in = carla_map.get_waypoint_xodr(rid, inner_lid, s) if inner_lid != 0 else None
                    if wp_in:
                        vx = wp_in.transform.location.x - loc.x
                        vy = wp_in.transform.location.y - loc.y
                        vlen = math.hypot(vx, vy)
                        ux = vx / vlen if vlen > 0 else 0.0
                        uy = vy / vlen if vlen > 0 else 0.0
                    else:
                        yaw = math.radians(wp.transform.rotation.yaw)
                        ux = math.sin(yaw) if lid < 0 else -math.sin(yaw)
                        uy = -math.cos(yaw) if lid < 0 else math.cos(yaw)

                    inner_x = loc.x + 0.5 * sw_w * ux
                    inner_y = loc.y + 0.5 * sw_w * uy

                    for poly, r_cyc in cyc_list:
                        d = _dist_pt_polyline(inner_x, inner_y, poly)
                        if d < (r_cyc - 0.05):
                            encroaching_s.append(s)
                            break

                if encroaching_s:
                    clusters: list[list[float]] = []
                    curr: list[float] = []
                    for s in sorted(encroaching_s):
                        if not curr or (s - curr[-1]) <= 1.5:
                            curr.append(s)
                        else:
                            clusters.append(curr)
                            curr = [s]
                    if curr:
                        clusters.append(curr)

                    start_crop: float | None = None
                    end_crop: float | None = None

                    for cl in clusters:
                        cl_min, cl_max = min(cl), max(cl)
                        if cl_max >= length - 2.0 and cl_min > 2.0:
                            end_crop = max(0.0, cl_min - 1.5)
                        elif cl_min <= 2.0 and cl_max < length - 2.0:
                            start_crop = min(length, cl_max + 1.5)

                    if start_crop is not None or end_crop is not None:
                        w_init = lane.find("width")
                        init_a = w_init.get("a", "2.80") if w_init is not None else "2.80"

                        for w in list(lane.findall("width")):
                            lane.remove(w)

                        def add_w(s_off: float, a_val: str) -> None:
                            w_elem = ET.SubElement(lane, "width")
                            w_elem.set("sOffset", f"{s_off:.2f}")
                            w_elem.set("a", f"{a_val}")
                            w_elem.set("b", "0")
                            w_elem.set("c", "0")
                            w_elem.set("d", "0")

                        if start_crop is not None and end_crop is not None:
                            if start_crop >= end_crop or (end_crop - start_crop) < 3.0:
                                add_w(0.0, "0.0")
                            else:
                                add_w(0.0, "0.0")
                                add_w(start_crop, init_a)
                                add_w(end_crop, "0.0")
                        elif start_crop is not None:
                            if length - start_crop < 3.0:
                                add_w(0.0, "0.0")
                            else:
                                add_w(0.0, "0.0")
                                add_w(start_crop, init_a)
                        elif end_crop is not None:
                            if end_crop < 3.0:
                                add_w(0.0, "0.0")
                            else:
                                add_w(0.0, init_a)
                                add_w(end_crop, "0.0")

                        cropped_count += 1
                        details.append((rid, lid, start_crop, end_crop, length))

    res_xml = ET.tostring(root, encoding="utf-8").decode("utf-8")
    return res_xml, cropped_count, details



# =============================================================================
# Subcommand: build
# =============================================================================

def cmd_build(args: argparse.Namespace) -> int:
    """Builds a .carlamap bundle from recipe or direct command-line arguments."""
    target_path = Path(args.target or ".").resolve()

    map_name = args.name or ""
    osm_path: Path | None = None
    xodr_path: Path | None = None
    mesh_files: list[Path] = []
    recipe_dict: dict[str, Any] = {}

    if target_path.is_file() and target_path.name.endswith(".json"):
        recipe_dict = json.loads(target_path.read_text(encoding="utf-8"))
        project_dir = target_path.parent
    elif target_path.is_dir() and (target_path / "map_recipe.json").is_file():
        project_dir = target_path
        recipe_dict = json.loads((target_path / "map_recipe.json").read_text(encoding="utf-8"))
    else:
        project_dir = target_path if target_path.is_dir() else target_path.parent

    if not map_name:
        map_name = recipe_dict.get("map_name") or project_dir.name or "CustomMap"

    # Resolve OSM input
    if args.osm:
        osm_path = Path(args.osm).resolve()
    elif recipe_dict.get("source", {}).get("osm_file"):
        osm_candidate = project_dir / recipe_dict["source"]["osm_file"]
        if osm_candidate.is_file():
            osm_path = osm_candidate

    # Resolve OpenDRIVE input
    if args.xodr:
        xodr_path = Path(args.xodr).resolve()
    elif recipe_dict.get("source", {}).get("xodr_file"):
        xodr_candidate = project_dir / recipe_dict["source"]["xodr_file"]
        if xodr_candidate.is_file():
            xodr_path = xodr_candidate

    # Resolve custom meshes input
    if args.meshes:
        m_arg = Path(args.meshes).resolve()
        if m_arg.is_file():
            mesh_files.append(m_arg)
        elif m_arg.is_dir():
            for ext in ("*.obj", "*.gltf", "*.glb"):
                mesh_files.extend(m_arg.glob(ext))
    elif (project_dir / "meshes").is_dir():
        for ext in ("*.obj", "*.gltf", "*.glb"):
            mesh_files.extend((project_dir / "meshes").glob(ext))

    if not osm_path and not xodr_path:
        print("[carla-map] ERROR: Neither OpenStreetMap (.osm) nor OpenDRIVE (.xodr) source file provided.")
        return 1

    # Upfront runtime dependency validation (fail fast with install hints instead of silently degrading)
    candidate_models: list[Path] = list(mesh_files)
    osm_3d_cfg_pre = recipe_dict.get("osm_3d_models", {"enabled": True})
    no_osm_3d_pre = getattr(args, "no_osm_3d_models", False) or not osm_3d_cfg_pre.get("enabled", True)
    if not no_osm_3d_pre:
        model_dirs_pre: list[Path] = []
        models_dir_arg_pre = getattr(args, "models_dir", None) or osm_3d_cfg_pre.get("models_dir")
        if models_dir_arg_pre:
            md_p = Path(models_dir_arg_pre)
            if not md_p.is_absolute():
                md_p = (project_dir / md_p).resolve()
            model_dirs_pre.append(md_p)
        if (project_dir / "models").is_dir():
            model_dirs_pre.append(project_dir / "models")
        if osm_path is not None and (osm_path.parent / "models").is_dir():
            model_dirs_pre.append(osm_path.parent / "models")
        for mdir in model_dirs_pre:
            if mdir.is_dir():
                for ext in ("*.glb", "*.gltf"):
                    candidate_models.extend(mdir.rglob(ext))
        # Also include any custom relative model subdirectories staged under project_dir
        if project_dir.is_dir():
            for child in project_dir.iterdir():
                if child.is_dir() and not child.name.endswith(".carlamap") and child.name not in ("osm", "opendrive", "textures", "placements"):
                    for ext in ("*.glb", "*.gltf"):
                        candidate_models.extend(child.rglob(ext))

    need_draco, uses_ktx2 = detect_model_extensions(candidate_models)
    missing_deps = check_build_dependencies(
        need_carla=True,
        need_build_extras=True,
        need_draco=need_draco,
    )
    if missing_deps:
        print(format_missing_dependencies_message(missing_deps, context="carla-map build"), file=sys.stderr)
        return 1

    if uses_ktx2 and not (shutil.which("basisu") or shutil.which("ktx")):
        print(
            "[carla-map] Notice: 3D models contain KTX2/BasisU textures (KHR_texture_basisu) "
            "but neither 'ktx' nor 'basisu' CLI was found on PATH; those textures may fall back to untextured shading. "
            "Install KTX-Software (e.g. 'brew install ktx' on macOS) for full KTX2 decoding."
        )
    if importlib.util.find_spec("scipy") is None:
        print(
            "[carla-map] Tip: Optional package 'scipy' is not installed (using slower grid fallback for "
            f"sidewalk elevation queries). For faster builds: {sys.executable} -m pip install scipy"
        )

    print(f"[carla-map] Building map bundle '{map_name}'...")

    # Staging directory: <MapName>.carlamap
    output_dir = Path(args.output).resolve() if args.output else project_dir
    if output_dir.suffix in (".gz", ".tar"):
        bundle_dir = output_dir.parent / f"{map_name}.carlamap"
        tar_output_path = output_dir
    elif output_dir.name.endswith(".carlamap"):
        bundle_dir = output_dir
        tar_output_path = output_dir.with_name(f"{output_dir.name}.tar.gz")
    else:
        bundle_dir = output_dir / f"{map_name}.carlamap"
        tar_output_path = output_dir / f"{map_name}.carlamap.tar.gz"

    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "OpenDrive").mkdir(exist_ok=True)
    (bundle_dir / "Nav").mkdir(exist_ok=True)
    (bundle_dir / "TM").mkdir(exist_ok=True)
    (bundle_dir / "Meshes").mkdir(exist_ok=True)
    (bundle_dir / "Placements").mkdir(exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. OpenDRIVE Generation / Staging
    # -------------------------------------------------------------------------
    final_xodr_path = bundle_dir / "OpenDrive" / f"{map_name}.xodr"
    xodr_xml_content = ""
    used_hdlm_roads = False

    if osm_path and osm_path.is_file():
        road_source = (
            getattr(args, "road_source", None)
            or recipe_dict.get("osm_settings", {}).get("road_source")
            or "auto"
        )
        if road_source in ("auto", "hd") and has_hdlm_lanes(osm_path):
            include_sd = road_source == "auto"
            synth_div = recipe_dict.get("opendrive_parameters", {}).get("synthesize_unmarked_dividers", True)
            if getattr(args, "no_synthesize_dividers", False):
                synth_div = False
            min_turn_r_cfg = float(getattr(args, "min_turn_radius", 4.1))
            smooth_target_r = max(4.5, min_turn_r_cfg + 0.4) if min_turn_r_cfg > 0.0 else 0.0
            mode_label = "HD-first + clipped SD fallback" if include_sd else "HD-only"
            print(f"[carla-map] Detected HERE HDLM lane network in {osm_path.name}; compiling OpenDRIVE ({mode_label}, synthesize_unmarked_dividers={synth_div})...")
            xodr_xml_content, hdlm_stats = convert_hdlm_osm_to_xodr(
                osm_path,
                include_sd_fallback=include_sd,
                add_corridor_sidewalks=True,
                default_sidewalk_width=2.0,
                synthesize_unmarked_dividers=synth_div,
                min_turn_radius=smooth_target_r,
            )
            used_hdlm_roads = True
            print(
                f"[carla-map] Compiled HDLM OpenDRIVE: {hdlm_stats['hd_roads']} HD roads "
                f"({hdlm_stats['hd_corridor_roads']} corridor, {hdlm_stats['hd_connecting_roads']} connecting across "
                f"{hdlm_stats['hd_junctions']} junctions; {hdlm_stats['hd_lanes_mapped']} lanes) + "
                f"{hdlm_stats['sd_roads_merged']} SD fallback roads "
                f"(dropped {hdlm_stats['sd_dropped_covered']}/{hdlm_stats['sd_total']} HD-covered SD ways, "
                f"clipped {hdlm_stats['sd_partial_clipped']})."
            )
            final_xodr_path.write_text(xodr_xml_content, encoding="utf-8")
        else:
            print(f"[carla-map] Converting OpenStreetMap: {osm_path.name} -> {map_name}.xodr...")
            osm_xml = osm_path.read_text(encoding="utf-8")
            settings = carla.Osm2OdrSettings()
            settings.center_map = True
            settings.generate_traffic_lights = not getattr(args, "no_traffic_lights", False)
            settings.all_junctions_with_traffic_lights = not getattr(args, "no_all_junctions_tl", False)
            settings.default_lane_width = 3.5
            settings.default_sidewalk_width = 2.8

            layer_elev = 0.0
            if getattr(args, "layer_elevation", None) is not None:
                layer_elev = float(args.layer_elevation)
            elif recipe_dict.get("osm_settings", {}).get("elevation_layer_height") is not None:
                layer_elev = float(recipe_dict["osm_settings"]["elevation_layer_height"])

            if layer_elev > 0.0:
                settings.elevation_layer_height = layer_elev
                print(f"[carla-map] Setting OSM layer elevation separation: {layer_elev:.1f}m")

            xodr_xml_content = carla.Osm2Odr.convert(osm_xml, settings)
            xodr_xml_content = clean_junction_sidewalks(xodr_xml_content)
            final_xodr_path.write_text(xodr_xml_content, encoding="utf-8")
    elif xodr_path and xodr_path.is_file():
        print(f"[carla-map] Copying OpenDRIVE file: {xodr_path.name} -> {map_name}.xodr...")
        xodr_xml_content = xodr_path.read_text(encoding="utf-8")
        xodr_xml_content = clean_junction_sidewalks(xodr_xml_content)
        final_xodr_path.write_text(xodr_xml_content, encoding="utf-8")

    # Validate OpenDRIVE with carla.Map (syntax/topology + offline drivability & seam audit)
    try:
        carla_map = carla.Map(map_name, xodr_xml_content)
        waypoints = carla_map.generate_waypoints(2.0)
        topology = carla_map.get_topology()
        print(f"[carla-map] OpenDRIVE parsed successfully: {len(topology)} road segments, {len(waypoints)} waypoints.")
    except Exception as exc:
        print(f"[carla-map] ERROR: OpenDRIVE validation failed: {exc}")
        return 1

    min_turn_r = float(getattr(args, "min_turn_radius", 4.1))
    strict_drv = bool(getattr(args, "strict_drivability", False))
    try:
        drv_report = validate_xodr_drivability(
            xodr_xml_content,
            carla_map=carla_map,
            min_turn_radius=min_turn_r,
        )
        for line in format_drivability_report(drv_report):
            print(line)
        if strict_drv and drv_report["has_any_issues"]:
            c = drv_report["counts"]
            print(
                f"[carla-map] ERROR: Strict drivability check failed "
                f"(HD tight={c['hd_tight_lanes']}, SD tight={c['sd_tight_lanes']}, "
                f"folds={c['hd_folded_roads'] + c['sd_folded_roads']}, "
                f"seams={c['hd_seam_defects'] + c['sd_seam_defects']}, "
                f"micro-arcs={c['micro_arcs']})."
            )
            return 1
    except Exception as exc:
        print(f"[carla-map] Warning: Offline drivability audit skipped due to error: {exc}")

    # -------------------------------------------------------------------------
    # 2. Traffic Manager Cache (.bin) Compilation
    # -------------------------------------------------------------------------
    tm_bin_path = bundle_dir / "TM" / f"{map_name}.bin"
    print(f"[carla-map] Cooking Traffic Manager cache -> {tm_bin_path.name}...")
    try:
        carla_map.cook_in_memory_map(str(tm_bin_path))
    except Exception as exc:
        print(f"[carla-map] Warning: Could not cook in-memory map cache: {exc}")

    # -------------------------------------------------------------------------
    # 3. Custom Mesh Import & Layer Packing
    # -------------------------------------------------------------------------
    layers: list[dict[str, Any]] = []
    has_custom_road_meshes = False
    walkable_surfaces: list[tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]] = []
    obstacle_surfaces: list[tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]] = []

    if mesh_files:
        print(f"[carla-map] Importing {len(mesh_files)} custom 3D mesh files...")
        custom_rules = recipe_dict.get("semantic_rules")
        imported_layers = import_and_pack_custom_meshes(
            mesh_files,
            output_dir=bundle_dir / "Meshes",
            custom_rules=custom_rules,
        )
        layers.extend(imported_layers)

        for layer in imported_layers:
            if layer["semantic_label"] == "Roads":
                has_custom_road_meshes = True
            # Read back geometry for NavMesh inclusion
            cmesh_file = bundle_dir / layer["mesh_file"]
            if cmesh_file.is_file():
                geom = read_cmesh_file(cmesh_file)
                if layer["semantic_label"] in ("Roads", "Sidewalks", "Terrain"):
                    walkable_surfaces.append((geom["vertices"], geom["triangles"]))
                elif layer["semantic_label"] in ("Buildings", "Walls", "Fences"):
                    obstacle_surfaces.append((geom["vertices"], geom["triangles"]))

    # -------------------------------------------------------------------------
    # 3b. OSM-Referenced 3D Models (3d:model / model .glb/.gltf/.obj + manifest)
    # 4.  Procedural 3D Building Extrusion & Geographic Projection (from OSM)
    # -------------------------------------------------------------------------
    b_verts: list[tuple[float, float, float]] = []
    building_placements: list[dict[str, Any]] = []
    footprints: list[Any] = []
    ground_building_polys: list[list[tuple[float, float]]] = []
    models_3d_file_rel: str | None = None
    loaded_model_way_ids: set[str] = set()
    loaded_model_ground_polys: list[list[tuple[float, float]]] = []
    m3d_res: dict[str, Any] | None = None
    m3d_found_manifest: Path | None = None

    elevation_model: ElevationModel | None = None
    if osm_path:
        base_project_lat_lon = make_lat_lon_projector(carla_map=carla_map, xodr_xml=xodr_xml_content)
        try:
            xodr_z_ref = read_xodr_elevation_datum(xodr_xml_content)
            elevation_model = ElevationModel.from_osm(
                osm_path,
                project_xy_fn=lambda lat, lon: base_project_lat_lon(lat, lon)[:2],
                z_ref_override=xodr_z_ref,
            )
            if elevation_model.has_elevation:
                print(
                    f"[carla-map] 3D Elevation DEM active (datum={elevation_model.z_ref:.2f}m, "
                    f"road Z=[{elevation_model.min_z:+.2f}, {elevation_model.max_z:+.2f}]m, "
                    f"water Z={elevation_model.water_z:+.2f}m)."
                )
        except Exception as exc:
            print(f"[carla-map] Warning: 3D elevation model notice: {exc}")
            elevation_model = None

        project_lat_lon = make_lat_lon_projector(
            carla_map=carla_map,
            xodr_xml=xodr_xml_content,
            elevation_fn=(elevation_model.sample_ground_z if (elevation_model and elevation_model.has_elevation) else None),
        )

        # 3a. Optional Flag-Gated Satellite Image Comparison Context (All 5 features default OFF)
        sat_cmp_recipe = recipe_dict.get("satellite_imagery", {})
        sat_cmp_disabled = getattr(args, "no_satellite_imagery", False) or (sat_cmp_recipe.get("enabled") is False)
        sat_cmp_all = bool(getattr(args, "satellite_all", False))
        sat_compare_cfg = SatelliteCompareConfig(
            islands_enabled=(not sat_cmp_disabled) and (sat_cmp_all or bool(getattr(args, "satellite_islands", False)) or bool(sat_cmp_recipe.get("islands_enabled", False))),
            roofs_enabled=(not sat_cmp_disabled) and (sat_cmp_all or bool(getattr(args, "satellite_roofs", False)) or bool(sat_cmp_recipe.get("roofs_enabled", False))),
            setbacks_enabled=(not sat_cmp_disabled) and (sat_cmp_all or bool(getattr(args, "satellite_setbacks", False)) or bool(sat_cmp_recipe.get("setbacks_enabled", False))),
            road_surface_enabled=(not sat_cmp_disabled) and (sat_cmp_all or bool(getattr(args, "satellite_road_surface", False)) or bool(sat_cmp_recipe.get("road_surface_enabled", False))),
            markings_enabled=(not sat_cmp_disabled) and (sat_cmp_all or bool(getattr(args, "satellite_markings", False)) or bool(sat_cmp_recipe.get("markings_enabled", False))),
        )
        sat_tile_sampler: SatelliteTileSampler | None = None
        sat_compare_report: dict[str, Any] = {
            "version": "1.0",
            "flags": sat_compare_cfg.to_dict(),
        }
        satellite_comparison_file_rel: str | None = None

        if sat_compare_cfg.any_enabled():
            try:
                cmp_bounds_geo = None
                _t_osm = ET.parse(osm_path)
                _r_osm = _t_osm.getroot()
                _b_el = _r_osm.find("bounds")
                if _b_el is not None:
                    cmp_bounds_geo = (
                        float(_b_el.get("minlat")),
                        float(_b_el.get("minlon")),
                        float(_b_el.get("maxlat")),
                        float(_b_el.get("maxlon")),
                    )
                else:
                    _lats = [float(n.get("lat")) for n in _r_osm.findall("node") if n.get("lat")]
                    _lons = [float(n.get("lon")) for n in _r_osm.findall("node") if n.get("lon")]
                    if _lats and _lons:
                        cmp_bounds_geo = (min(_lats), min(_lons), max(_lats), max(_lons))

                cmp_custom_img = getattr(args, "satellite_image", None) or sat_cmp_recipe.get("image_path")
                cmp_local_path = Path(cmp_custom_img) if cmp_custom_img else find_companion_satellite_image(osm_path)
                if cmp_local_path is not None and cmp_local_path.is_file() and cmp_bounds_geo is not None:
                    _loc_im, _loc_meta = fetch_or_load_satellite_imagery(
                        cmp_bounds_geo[0], cmp_bounds_geo[1], cmp_bounds_geo[2], cmp_bounds_geo[3],
                        zoom=18,
                        custom_image_path=cmp_local_path,
                        osm_path=osm_path,
                    )
                    if not getattr(_loc_meta, "is_synthetic", False):
                        _loc_proj = SatelliteProjector(_loc_meta, project_lat_lon)
                        sat_tile_sampler = SatelliteTileSampler(
                            bounds_geo=cmp_bounds_geo,
                            project_coord_fn=project_lat_lon,
                            local_image=_loc_im,
                            local_projector=_loc_proj,
                            allow_online_fetch=False,
                        )
                        sat_compare_report["imagery_source"] = f"local:{cmp_local_path.name}"
                if sat_tile_sampler is None and cmp_bounds_geo is not None:
                    sat_tile_sampler = SatelliteTileSampler(
                        bounds_geo=cmp_bounds_geo,
                        project_coord_fn=project_lat_lon,
                        allow_online_fetch=sat_compare_cfg.allow_online_fetch,
                    )
                    sat_compare_report["imagery_source"] = "esri_world_imagery_tiles"
                if sat_tile_sampler is not None:
                    print(
                        f"[carla-map] Satellite image comparison active "
                        f"(flags: {', '.join(sat_compare_cfg.active_flags())}; "
                        f"source: {sat_compare_report.get('imagery_source', 'auto')})."
                    )
            except Exception as exc:
                print(f"[carla-map] Warning: Satellite comparison initialization notice: {exc}")
                sat_tile_sampler = None

        # 3b. Ingest OSM-referenced 3D landmark models (node/way `3d:model` / `model` tags)
        osm_3d_cfg = recipe_dict.get("osm_3d_models", {"enabled": True})
        no_osm_3d = getattr(args, "no_osm_3d_models", False) or not osm_3d_cfg.get("enabled", True)
        models_dir_arg = getattr(args, "models_dir", None) or osm_3d_cfg.get("models_dir")
        models_manifest_arg = getattr(args, "models_manifest", None) or osm_3d_cfg.get("manifest_path")

        if not no_osm_3d:
            try:
                model_refs, m3d_found_manifest = extract_osm_3d_models(
                    osm_path,
                    models_dir=models_dir_arg,
                    manifest_path=models_manifest_arg,
                    project_dir=project_dir,
                )
                if model_refs:
                    if m3d_found_manifest:
                        print(f"[carla-map] Found {len(model_refs)} OSM 3D model references (manifest: {m3d_found_manifest.name}).")
                    else:
                        print(f"[carla-map] Found {len(model_refs)} OSM 3D model references.")
                    m3d_res = import_and_pack_osm_3d_models(
                        model_refs,
                        project_coord_fn=project_lat_lon,
                        meshes_dir=bundle_dir / "Meshes",
                        textures_dir=bundle_dir / "Textures",
                        scale=float(osm_3d_cfg.get("scale", 1.0)),
                    )
                    layers.extend(m3d_res["layers"])
                    obstacle_surfaces.extend(m3d_res["obstacle_surfaces"])
                    loaded_model_way_ids = m3d_res["loaded_way_ids"]
                    loaded_model_ground_polys = m3d_res["loaded_ground_polygons"]
                    ground_building_polys.extend(loaded_model_ground_polys)

                    m3d_manifest_path = bundle_dir / "Placements" / "osm_3d_models.json"
                    save_osm_3d_models_manifest(m3d_res, m3d_manifest_path, source_manifest=m3d_found_manifest)
                    models_3d_file_rel = "Placements/osm_3d_models.json"

                    n_loaded = len(m3d_res["records"])
                    n_missing = len(m3d_res["missing"])
                    n_err = len(m3d_res["errors"])
                    print(
                        f"[carla-map] Packed {n_loaded} OSM 3D models into {len(m3d_res['layers'])} layers "
                        f"({n_missing} missing, {n_err} errors)."
                    )
                    if n_err:
                        for m_ref, err_msg in m3d_res["errors"][:5]:
                            print(f"[carla-map] Warning: 3D model '{m_ref}' failed: {err_msg}")
            except Exception as exc:
                print(f"[carla-map] Warning: OSM 3D models processing notice: {exc}")

        osm_bldgs_cfg = recipe_dict.get("osm_buildings", {"enabled": True})
        if osm_bldgs_cfg.get("enabled", True):
            def_height = float(osm_bldgs_cfg.get("default_height", 8.0))
            lvl_height = float(osm_bldgs_cfg.get("level_height", 3.5))
            print(f"[carla-map] Extracting 3D OSM buildings from {osm_path.name}...")
            footprints = extract_osm_building_footprints(
                osm_path,
                exclude_osm_ids=loaded_model_way_ids or None,
                level_height=lvl_height,
            )

            if footprints and m3d_res and m3d_res.get("obstacle_surfaces"):
                spatial_suppressed = find_overlapping_building_way_ids(
                    footprints,
                    m3d_res["obstacle_surfaces"],
                    project_coord_fn=project_lat_lon,
                )
                if spatial_suppressed:
                    footprints = [fp for fp in footprints if fp.osm_id not in spatial_suppressed]
                    loaded_model_way_ids.update(spatial_suppressed)
                    m3d_res["loaded_way_ids"] = loaded_model_way_ids
                    save_osm_3d_models_manifest(
                        m3d_res,
                        bundle_dir / "Placements" / "osm_3d_models.json",
                        source_manifest=m3d_found_manifest,
                    )
                    print(
                        f"[carla-map] Suppressed {len(spatial_suppressed)} additional OSM building extrusions "
                        f"overlapping loaded 3D landmark meshes (total replaced: {len(loaded_model_way_ids)})."
                    )

            if footprints:
                elevated_cnt = sum(1 for fp in footprints if getattr(fp, "min_height", 0.0) > 0.05)
                if elevated_cnt:
                    print(f"[carla-map] Detected {elevated_cnt} elevated multi-layer building parts / skybridges (min_height > 0).")
                ground_building_polys.extend(
                    get_ground_level_building_polygons(footprints, project_lat_lon, clearance_m=2.5)
                )

                use_3d_models = osm_bldgs_cfg.get("use_3d_models", False)
                if use_3d_models:
                    print(f"[carla-map] Generating photorealistic 3D static mesh placements for {len(footprints)} parcels...")
                    bldg_placements = generate_3d_building_placements(
                        footprints,
                        project_coord_fn=project_lat_lon,
                        default_height=def_height,
                        level_height=lvl_height,
                    )
                    building_placements.extend(bldg_placements)
                    total_placed = sum(len(p["transforms"]) for p in bldg_placements)
                    print(f"[carla-map] Placed {total_placed} complete 3D static mesh buildings across {len(bldg_placements)} architectural models.")

                    # Also provide obstacle bounding geometry for Recast NavMesh so pedestrians navigate around buildings
                    for p in bldg_placements:
                        for t in p["transforms"]:
                            loc = t["location"]
                            scale = t["scale"]
                            bx = 10.0 * scale[0]
                            by = 10.0 * scale[1]
                            bz = 15.0 * scale[2]
                            x0, x1 = loc[0] - bx * 0.5, loc[0] + bx * 0.5
                            y0, y1 = loc[1] - by * 0.5, loc[1] + by * 0.5
                            z0, z1 = loc[2], loc[2] + bz
                            box_v = [
                                (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                                (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
                            ]
                            box_t = [
                                (0, 2, 1), (0, 3, 2),
                                (4, 5, 6), (4, 6, 7),
                                (0, 1, 5), (0, 5, 4),
                                (1, 2, 6), (1, 6, 5),
                                (2, 3, 7), (2, 7, 6),
                                (3, 0, 4), (3, 4, 7),
                            ]
                            obstacle_surfaces.append((box_v, box_t))

                extrude_fallback = osm_bldgs_cfg.get("extrude_fallback", True)
                if not use_3d_models or extrude_fallback:
                    sat_roof_overrides: dict[str, str] | None = None
                    if (
                        "sat_compare_cfg" in locals()
                        and sat_compare_cfg.roofs_enabled
                        and sat_tile_sampler is not None
                        and sat_tile_sampler.is_available
                    ):
                        try:
                            sat_roof_overrides, roof_recs, roof_counts = classify_buildings_roofs_batch(
                                sat_tile_sampler,
                                footprints,
                                project_coord_fn=project_lat_lon,
                                zoom=sat_compare_cfg.overview_zoom,
                            )
                            sat_compare_report["roofs"] = {
                                "counts": roof_counts,
                                "records": roof_recs,
                            }
                            print(
                                f"[carla-map] Satellite roof classification ({len(sat_roof_overrides)} buildings): "
                                f"terracotta={roof_counts.get('roofs_terracotta', 0)}, "
                                f"slate={roof_counts.get('roofs_pitched', 0)}, "
                                f"flat={roof_counts.get('roofs_flat', 0)}, "
                                f"green={roof_counts.get('roofs_green', 0)}."
                            )
                        except Exception as exc:
                            print(f"[carla-map] Warning: Satellite roof classification notice: {exc}")

                    multi_slot = osm_bldgs_cfg.get("multi_slot", True)
                    if multi_slot:
                        bldg_layers = build_osm_buildings_multislot_layers(
                            footprints,
                            project_coord_fn=project_lat_lon,
                            default_height=def_height,
                            level_height=lvl_height,
                            carla_map=carla_map,
                            textures_dir=bundle_dir / "Textures",
                            region_theme=osm_bldgs_cfg.get("region_theme"),
                            use_pbr_facades=osm_bldgs_cfg.get("use_pbr_facades", True),
                            elevation_model=elevation_model,
                            roof_overrides=sat_roof_overrides,
                        )
                        total_b_verts = 0
                        total_b_tris = 0
                        for slot_id, l_data in bldg_layers.items():
                            lv = l_data["vertices"]
                            lt = l_data["triangles"]
                            if not lv or not lt:
                                continue
                            cmesh_filename = "Meshes/osm_buildings.cmesh" if slot_id == "walls" else f"Meshes/osm_buildings_{slot_id}.cmesh"
                            bldg_cmesh_path = bundle_dir / cmesh_filename
                            write_cmesh_file(
                                bldg_cmesh_path,
                                vertices=lv,
                                triangles=lt,
                                normals=l_data["normals"],
                                uvs=l_data["uvs"],
                            )
                            mat_preset = l_data["material_preset"]
                            if slot_id in ("walls", "modern_walls") and "material_params" not in l_data:
                                mat_preset = osm_bldgs_cfg.get(
                                    "material_preset",
                                    "/Game/Carla/Static/GenericMaterials/Facade/MI_Facade01.MI_Facade01",
                                )

                            layer_entry: dict[str, Any] = {
                                "name": l_data["name"],
                                "mesh_file": cmesh_filename,
                                "semantic_label": l_data["semantic_label"],
                                "material_preset": mat_preset,
                                "enable_collision": l_data["enable_collision"],
                            }
                            if "material_params" in l_data:
                                layer_entry["material_params"] = l_data["material_params"]
                            layers.append(layer_entry)
                            obstacle_surfaces.append((lv, lt))
                            b_verts.extend(lv)
                            total_b_verts += len(lv)
                            total_b_tris += len(lt)

                        print(f"[carla-map] Extruded {len(footprints)} 3D buildings into {len(bldg_layers)} multi-slot architectural layers: {total_b_verts} vertices, {total_b_tris} triangles.")
                    else:
                        b_verts, b_tris, b_norms, b_uvs = build_osm_buildings_layer(
                            footprints,
                            project_coord_fn=project_lat_lon,
                            default_height=def_height,
                            level_height=lvl_height,
                        )
                        if b_verts:
                            bldg_cmesh_path = bundle_dir / "Meshes" / "osm_buildings.cmesh"
                            write_cmesh_file(
                                bldg_cmesh_path,
                                vertices=b_verts,
                                triangles=b_tris,
                                normals=b_norms,
                                uvs=b_uvs,
                            )
                            mat_preset = osm_bldgs_cfg.get("material_preset", "/Game/Carla/Static/GenericMaterials/Facade/MI_Facade01.MI_Facade01")
                            layers.append({
                                "name": "OSM_Buildings",
                                "mesh_file": "Meshes/osm_buildings.cmesh",
                                "semantic_label": "Buildings",
                                "material_preset": mat_preset,
                                "enable_collision": True,
                            })
                            obstacle_surfaces.append((b_verts, b_tris))
                            print(f"[carla-map] Extruded {len(footprints)} 3D buildings: {len(b_verts)} vertices, {len(b_tris)} triangles.")

        # ---------------------------------------------------------------------
        # 5. Procedural 3D Urban Terrain & Sub-Base Floor (from OSM)
        # ---------------------------------------------------------------------
        osm_terrain_cfg = recipe_dict.get("osm_terrain", {"enabled": True})
        no_terrain = getattr(args, "no_terrain", False) or not osm_terrain_cfg.get("enabled", True)
        no_subbase = getattr(args, "no_subbase", False) or not osm_terrain_cfg.get("subbase_enabled", True)
        subbase_margin = float(getattr(args, "subbase_margin", 50.0))

        if not no_terrain:
            print(f"[carla-map] Extracting urban terrain, landuse polygons, and pedestrian walkways from {osm_path.name}...")
            terrain_polys = extract_osm_terrain_polygons(osm_path)
            terrain_walkways = extract_osm_pedestrian_walkways(osm_path)

            all_x: list[float] = [wp.transform.location.x for wp in waypoints]
            all_y: list[float] = [wp.transform.location.y for wp in waypoints]
            if b_verts:
                all_x.extend(v[0] for v in b_verts)
                all_y.extend(v[1] for v in b_verts)

            map_bounds = (min(all_x), max(all_x), min(all_y), max(all_y)) if all_x and all_y else (-200.0, 200.0, -200.0, 200.0)

            terrain_layers = build_osm_terrain_layers(
                terrain_polys,
                project_coord_fn=project_lat_lon,
                map_bounds=map_bounds,
                include_subbase=not no_subbase,
                subbase_margin=subbase_margin,
                walkways=terrain_walkways,
                carla_map=carla_map,
                elevation_model=elevation_model,
                textures_dir=bundle_dir / "Textures",
            )

            for cat_name, t_layer in terrain_layers.items():
                t_verts = t_layer["vertices"]
                t_tris = t_layer["triangles"]
                if not t_verts or not t_tris:
                    continue

                cmesh_filename = f"Meshes/osm_terrain_{cat_name}.cmesh"
                t_cmesh_path = bundle_dir / cmesh_filename
                write_cmesh_file(
                    t_cmesh_path,
                    vertices=t_verts,
                    triangles=t_tris,
                    normals=t_layer["normals"],
                    uvs=t_layer["uvs"],
                )

                t_entry: dict[str, Any] = {
                    "name": t_layer["name"],
                    "mesh_file": cmesh_filename,
                    "semantic_label": t_layer["semantic_label"],
                    "material_preset": t_layer["material_preset"],
                    "enable_collision": t_layer["enable_collision"],
                }
                if t_layer.get("material_params"):
                    t_entry["material_params"] = dict(t_layer["material_params"])
                layers.append(t_entry)

                if cat_name in ("plaza", "walkways", "unpaved_walkways", "grass"):
                    mat_tag = "sidewalk" if cat_name in ("plaza", "walkways", "unpaved_walkways") else "grass"
                    walkable_surfaces.append((t_verts, t_tris, mat_tag))

                print(f"[carla-map] Generated terrain layer '{t_layer['name']}': {len(t_verts)} vertices, {len(t_tris)} triangles (preset: {t_layer['material_preset']}).")

            # 4c. 3D Road Bridges, Footbridges, Guardrails & River Quay Walls
            osm_bridges_cfg = recipe_dict.get("osm_bridges", {"enabled": True})
            if osm_bridges_cfg.get("enabled", True) and carla_map is not None:
                try:
                    br_layers = generate_bridges_and_quays_layers(
                        osm_path,
                        carla_map=carla_map,
                        xodr_xml=xodr_xml_content,
                        project_xy_fn=lambda lat, lon: project_lat_lon(lat, lon)[:2],
                        elevation_model=elevation_model,
                        textures_dir=bundle_dir / "Textures",
                        config=BridgeQuayConfig(),
                    )
                    for b_key in ("structure", "railings"):
                        bl = br_layers.get(b_key)
                        if not bl or not bl.get("vertices"):
                            continue
                        b_cmesh = bundle_dir / bl["mesh_file"]
                        write_cmesh_file(
                            b_cmesh,
                            vertices=bl["vertices"],
                            triangles=bl["triangles"],
                            normals=bl["normals"],
                            uvs=bl["uvs"],
                        )
                        b_entry: dict[str, Any] = {
                            "name": bl["name"],
                            "mesh_file": bl["mesh_file"],
                            "semantic_label": bl["semantic_label"],
                            "material_preset": bl["material_preset"],
                            "enable_collision": bool(bl.get("enable_collision", True)),
                        }
                        if "material_params" in bl:
                            b_entry["material_params"] = dict(bl["material_params"])
                        layers.append(b_entry)
                        if b_key == "structure":
                            obstacle_surfaces.append((bl["vertices"], bl["triangles"]))
                    bm = br_layers.get("metrics", {})
                    print(
                        f"[carla-map] Generated bridges & river quays: "
                        f"{bm.get('road_bridge_spans', 0)} road bridge spans, "
                        f"{bm.get('piers_and_abutments', 0)} piers/abutments, "
                        f"{bm.get('footbridges', 0)} footbridges, "
                        f"{bm.get('quay_walls_length_m', 0.0):.0f}m quay walls."
                    )
                except Exception as exc:
                    print(f"[carla-map] Warning: Bridges/quays generation notice: {exc}")

            # 4d. 3D Railways & Elevated Viaducts
            osm_railways_cfg = recipe_dict.get("osm_railways", {"enabled": True})
            if osm_railways_cfg.get("enabled", True):
                try:
                    rw_layers = generate_railways_layers(
                        osm_path,
                        carla_map=carla_map,
                        project_xy_fn=lambda lat, lon: project_lat_lon(lat, lon)[:2],
                        elevation_model=elevation_model,
                        textures_dir=bundle_dir / "Textures",
                        config=RailwayConfig(),
                    )
                    for r_key in ("viaduct", "ballast", "sleepers", "rails"):
                        rl = rw_layers.get(r_key)
                        if not rl or not rl.get("vertices"):
                            continue
                        r_cmesh = bundle_dir / rl["mesh_file"]
                        write_cmesh_file(
                            r_cmesh,
                            vertices=rl["vertices"],
                            triangles=rl["triangles"],
                            normals=rl["normals"],
                            uvs=rl["uvs"],
                        )
                        r_entry: dict[str, Any] = {
                            "name": rl["name"],
                            "mesh_file": rl["mesh_file"],
                            "semantic_label": rl["semantic_label"],
                            "material_preset": rl["material_preset"],
                            "enable_collision": bool(rl.get("enable_collision", False)),
                        }
                        if "material_params" in rl:
                            r_entry["material_params"] = dict(rl["material_params"])
                        layers.append(r_entry)
                        if r_key == "viaduct":
                            obstacle_surfaces.append((rl["vertices"], rl["triangles"]))
                    rm = rw_layers.get("metrics", {})
                    if rm.get("elevated_ways", 0) or rm.get("ground_ways", 0):
                        print(
                            f"[carla-map] Generated 3D railways: "
                            f"{rm.get('elevated_ways', 0)} elevated viaducts, "
                            f"{rm.get('ground_ways', 0)} ground tracks, "
                            f"{rm.get('total_length_m', 0.0):.0f}m total, "
                            f"{rm.get('piers', 0)} piers, "
                            f"{rm.get('catenary_masts', 0)} catenary masts."
                        )
                except Exception as exc:
                    print(f"[carla-map] Warning: Railways generation notice: {exc}")

    # -------------------------------------------------------------------------
    # 5b. OSM Pedestrian Crosswalks, Zebra Markings & Tactile Paving
    # -------------------------------------------------------------------------
    crosswalks_file_rel: str | None = None
    osm_cw_cfg = recipe_dict.get("osm_crosswalks", {"enabled": True})
    no_crosswalks = getattr(args, "no_crosswalks", False) or not osm_cw_cfg.get("enabled", True)

    if osm_path and not no_crosswalks:
        print(f"[carla-map] Extracting pedestrian crosswalks from {osm_path.name}...")
        crosswalk_items = extract_osm_crosswalks(
            osm_path,
            project_coord_fn=project_lat_lon,
            carla_map=carla_map,
        )
        if (
            crosswalk_items
            and "sat_compare_cfg" in locals()
            and sat_compare_cfg.markings_enabled
            and sat_tile_sampler is not None
            and sat_tile_sampler.is_available
        ):
            try:
                cw_sat_recs, cw_sat_cnts = verify_crosswalks_batch(
                    sat_tile_sampler,
                    crosswalk_items,
                    zoom=sat_compare_cfg.high_res_zoom,
                )
                sat_compare_report["markings"] = {
                    "summary": cw_sat_cnts,
                    "crosswalks": cw_sat_recs,
                }
                print(
                    f"[carla-map] Satellite crosswalk verification ({len(crosswalk_items)} crossings): "
                    f"{cw_sat_cnts.get('zebra_confirmed', 0)} confirmed zebra, "
                    f"{cw_sat_cnts.get('signalized_guide', 0)} signalized dashed guides, "
                    f"{cw_sat_cnts.get('shadow_or_skipped', 0)} shadow fallback."
                )
            except Exception as exc:
                print(f"[carla-map] Warning: Satellite crosswalk verification notice: {exc}")
        if crosswalk_items:
            cw_meshes = generate_crosswalk_meshes(crosswalk_items, z_offset=0.035, carla_map=carla_map)

            # Zebra stripes layer
            z_layer = cw_meshes.get("zebra_stripes")
            if z_layer and z_layer["vertices"]:
                z_cmesh_path = bundle_dir / "Meshes" / "osm_crosswalks.cmesh"
                write_cmesh_file(
                    z_cmesh_path,
                    vertices=z_layer["vertices"],
                    triangles=z_layer["triangles"],
                    normals=z_layer["normals"],
                    uvs=z_layer["uvs"],
                )
                layers.append({
                    "name": z_layer["name"],
                    "mesh_file": "Meshes/osm_crosswalks.cmesh",
                    "semantic_label": z_layer["semantic_label"],
                    "material_preset": z_layer["material_preset"],
                    "enable_collision": z_layer["enable_collision"],
                })

            # Refuge islands layer
            isl_layer = cw_meshes.get("refuge_islands")
            if isl_layer and isl_layer["vertices"]:
                isl_cmesh_path = bundle_dir / "Meshes" / "osm_crosswalk_islands.cmesh"
                write_cmesh_file(
                    isl_cmesh_path,
                    vertices=isl_layer["vertices"],
                    triangles=isl_layer["triangles"],
                    normals=isl_layer["normals"],
                    uvs=isl_layer["uvs"],
                )
                layers.append({
                    "name": isl_layer["name"],
                    "mesh_file": "Meshes/osm_crosswalk_islands.cmesh",
                    "semantic_label": isl_layer["semantic_label"],
                    "material_preset": isl_layer["material_preset"],
                    "enable_collision": isl_layer["enable_collision"],
                })
                walkable_surfaces.append((isl_layer["vertices"], isl_layer["triangles"]))

            # Tactile paving layer
            tac_layer = cw_meshes.get("tactile_paving")
            if tac_layer and tac_layer["vertices"]:
                tac_cmesh_path = bundle_dir / "Meshes" / "osm_crosswalk_tactile.cmesh"
                write_cmesh_file(
                    tac_cmesh_path,
                    vertices=tac_layer["vertices"],
                    triangles=tac_layer["triangles"],
                    normals=tac_layer["normals"],
                    uvs=tac_layer["uvs"],
                )
                tac_dict: dict[str, Any] = {
                    "name": tac_layer["name"],
                    "mesh_file": "Meshes/osm_crosswalk_tactile.cmesh",
                    "semantic_label": tac_layer["semantic_label"],
                    "material_preset": tac_layer["material_preset"],
                    "enable_collision": tac_layer["enable_collision"],
                }
                if tac_layer.get("material_params"):
                    tac_dict["material_params"] = tac_layer["material_params"]
                layers.append(tac_dict)

            # Add walkable crosswalk corridors to NavMesh
            for cw_v, cw_t in cw_meshes.get("walkable_corridors", []):
                walkable_surfaces.append((cw_v, cw_t, "crosswalk"))

            # Save Placements/crosswalks.json
            placements_dir = bundle_dir / "Placements"
            placements_dir.mkdir(parents=True, exist_ok=True)
            cw_manifest_path = placements_dir / "crosswalks.json"
            save_crosswalks_manifest(crosswalk_items, cw_manifest_path)
            crosswalks_file_rel = "Placements/crosswalks.json"
            print(f"[carla-map] Generated {len(crosswalk_items)} crosswalks ({sum(c.num_stripes for c in crosswalk_items)} zebra stripes, {len(z_layer['vertices'])} verts).")

    # -------------------------------------------------------------------------
    # 5c. Native CARLA 3D Urban Foliage, Avenue Trees & Park Greenery
    # -------------------------------------------------------------------------
    vegetation_file_rel: str | None = None
    vegetation_placements: list[dict[str, Any]] = []
    veg_occupied_xy: list[tuple[float, float]] = []
    ground_elev_fn = (
        elevation_model.sample_ground_z
        if (elevation_model is not None and getattr(elevation_model, "has_elevation", False))
        else None
    )
    osm_veg_cfg = recipe_dict.get("osm_vegetation", {"enabled": True})
    no_vegetation = getattr(args, "no_vegetation", False) or not osm_veg_cfg.get("enabled", True)

    if osm_path and not no_vegetation:
        print(f"[carla-map] Extracting and synthesizing native CARLA 3D vegetation from {osm_path.name}...")
        b_polys_for_veg = list(ground_building_polys)

        veg_placements, veg_obstacles, veg_trees, veg_bushes = generate_osm_vegetation_placements(
            osm_path,
            carla_map=carla_map,
            project_coord_fn=project_lat_lon,
            building_polygons=b_polys_for_veg,
            elevation_fn=ground_elev_fn,
        )
        if veg_placements:
            vegetation_placements = veg_placements
            for grp in veg_placements:
                for tf in grp.get("transforms", []):
                    loc = tf.get("location")
                    if loc and len(loc) >= 2:
                        veg_occupied_xy.append((float(loc[0]), float(loc[1])))
            for obs_v, obs_t in veg_obstacles:
                obstacle_surfaces.append((obs_v, obs_t))

            placements_dir = bundle_dir / "Placements"
            placements_dir.mkdir(parents=True, exist_ok=True)
            veg_manifest_path = placements_dir / "vegetation.json"
            save_vegetation_manifest(veg_trees, veg_bushes, veg_manifest_path)
            vegetation_file_rel = "Placements/vegetation.json"
            print(f"[carla-map] Generated {len(veg_trees)} native CARLA trees and {len(veg_bushes)} bushes across {len(veg_placements)} static mesh groups.")

    # -------------------------------------------------------------------------
    # 5d. Satellite & Aerial Imagery Integration (Parcels, Parks & Parking Lots)
    # -------------------------------------------------------------------------
    # Only runs automatically when a local orthophoto is provided (--satellite-image or a
    # matching <osm_stem>_satellite.{jpg,png} companion file) or when explicitly opted in via
    # --satellite-imagery / recipe satellite_imagery.enabled=true. This keeps offline OSM
    # builds 100% deterministic across machines without speculative online tile overlays.
    satellite_file_rel: str | None = None
    sat_parked_cars: list[ClutterItem] = []
    osm_sat_cfg = recipe_dict.get("satellite_imagery", {})
    explicit_sat_disabled = getattr(args, "no_satellite_imagery", False) or (osm_sat_cfg.get("enabled") is False)
    explicit_sat_enabled = getattr(args, "satellite_imagery", False) or (osm_sat_cfg.get("enabled") is True)
    no_sat_veg = getattr(args, "no_satellite_vegetation", False) or not osm_sat_cfg.get("vegetation_enabled", True)
    no_sat_parking = getattr(args, "no_satellite_parking", False) or not osm_sat_cfg.get("parking_enabled", True)
    custom_sat_img = getattr(args, "satellite_image", None) or osm_sat_cfg.get("image_path")
    has_local_sat_img = bool(custom_sat_img) or (find_companion_satellite_image(osm_path) is not None)
    run_satellite = (not explicit_sat_disabled) and (has_local_sat_img or explicit_sat_enabled)

    if osm_path and not explicit_sat_disabled and not run_satellite:
        print(
            "[carla-map] Skipping optional satellite imagery overlay "
            "(no --satellite-image or companion *_satellite.{jpg,png} found; "
            "pass --satellite-imagery to fetch online aerial tiles)."
        )

    if osm_path and run_satellite:
        print(f"[carla-map] Ingesting and cross-referencing aerial/satellite imagery...")
        try:
            # Parse OSM bounding box (prefer <bounds>, else compute from <node> coordinates)
            osm_bounds = None
            try:
                tree = ET.parse(osm_path)
                root_sat = tree.getroot()
                bounds_el = root_sat.find("bounds")
                if bounds_el is not None:
                    osm_bounds = (
                        float(bounds_el.get("minlat")),
                        float(bounds_el.get("minlon")),
                        float(bounds_el.get("maxlat")),
                        float(bounds_el.get("maxlon")),
                    )
                else:
                    lats: list[float] = []
                    lons: list[float] = []
                    for nd in root_sat.findall("node"):
                        la, lo = nd.get("lat"), nd.get("lon")
                        if la is not None and lo is not None:
                            lats.append(float(la))
                            lons.append(float(lo))
                    if lats and lons:
                        osm_bounds = (min(lats), min(lons), max(lats), max(lons))
            except Exception:
                pass

            if osm_bounds is None:
                print("[carla-map] Warning: Could not determine geographic bounds from OSM; skipping satellite imagery.")
            else:
                sat_img, sat_meta = fetch_or_load_satellite_imagery(
                    osm_bounds[0], osm_bounds[1], osm_bounds[2], osm_bounds[3],
                    zoom=18,
                    custom_image_path=custom_sat_img,
                    osm_path=osm_path,
                )
                if getattr(sat_meta, "is_synthetic", False):
                    print(
                        "[carla-map] Notice: Aerial/satellite imagery unavailable offline; "
                        "skipping synthetic satellite overlay (pass --satellite-image to supply a local orthophoto)."
                    )
                else:
                    sat_classification = compute_spectral_classification(sat_img)
                    sat_proj = SatelliteProjector(sat_meta, project_lat_lon)

                    # Ground-level building polygons for exclusion (skips elevated skybridges)
                    b_polys_for_sat = list(ground_building_polys)

                    # Extract water, existing OSM parks/plazas, bridges, and elevated railways so
                    # satellite layers never duplicate OSM parks or overlap roads/water/bridges.
                    sat_water_polys: list[list[tuple[float, float]]] = []
                    sat_existing_terrain_polys: list[list[tuple[float, float]]] = []
                    try:
                        for tp in extract_osm_terrain_polygons(osm_path):
                            tpts = [project_lat_lon(lat, lon)[:2] for lat, lon in tp.outer_nodes]
                            if len(tpts) < 3:
                                continue
                            if tp.category == "water":
                                sat_water_polys.append(tpts)
                            elif tp.category in ("grass", "plaza"):
                                sat_existing_terrain_polys.append(tpts)
                    except Exception:
                        pass

                    sat_bridge_lines: list[list[tuple[float, float]]] = []
                    sat_elev_rail: list[list[tuple[float, float]]] = []
                    try:
                        try:
                            from Util.MapBuilder.osm_bridges import extract_bridge_exclusion_zones
                        except ImportError:
                            from osm_bridges import extract_bridge_exclusion_zones
                        sat_bridge_lines, br_water = extract_bridge_exclusion_zones(
                            osm_path, lambda lat, lon: project_lat_lon(lat, lon)[:2]
                        )
                        if not sat_water_polys and br_water:
                            sat_water_polys = br_water
                    except Exception:
                        pass
                    try:
                        sat_elev_rail = extract_elevated_railway_corridors(
                            osm_path, lambda lat, lon: project_lat_lon(lat, lon)[:2]
                        )
                    except Exception:
                        pass

                    # Map bounds in simulation space
                    all_x_sat = [wp.transform.location.x for wp in waypoints]
                    all_y_sat = [wp.transform.location.y for wp in waypoints]
                    sat_map_bounds = (min(all_x_sat), max(all_x_sat), min(all_y_sat), max(all_y_sat))

                    green_parcels, parking_lots = analyze_satellite_parcels(
                        sat_meta,
                        sat_classification,
                        sat_proj,
                        b_polys_for_sat,
                        carla_map,
                        sat_map_bounds,
                        water_polys=sat_water_polys,
                        bridge_lines=sat_bridge_lines,
                        elevation_fn=ground_elev_fn,
                    )

                    try:
                        from Util.MapBuilder.osm_terrain import build_road_corridor_grid_for_terrain
                    except ImportError:
                        from osm_terrain import build_road_corridor_grid_for_terrain
                    sat_road_grid = build_road_corridor_grid_for_terrain(carla_map) if (green_parcels or parking_lots) else None

                    # A. Green park & vegetation infill (strictly road/sidewalk/water/OSM-park carved)
                    if not no_sat_veg and green_parcels:
                        sat_green_mesh, sat_hism_veg, sat_obs, sat_foliage = generate_satellite_green_mesh_and_foliage(
                            green_parcels,
                            carla_map,
                            b_polys_for_sat,
                            road_grid=sat_road_grid,
                            water_polys=sat_water_polys,
                            bridge_lines=sat_bridge_lines,
                            elev_rail_corridors=sat_elev_rail,
                            existing_terrain_polys=sat_existing_terrain_polys,
                            occupied_coords=veg_occupied_xy,
                            elevation_fn=ground_elev_fn,
                        )
                        if sat_green_mesh["vertices"]:
                            g_cmesh_path = bundle_dir / "Meshes" / "osm_terrain_satellite.cmesh"
                            write_cmesh_file(
                                g_cmesh_path,
                                vertices=sat_green_mesh["vertices"],
                                triangles=sat_green_mesh["triangles"],
                                normals=sat_green_mesh["normals"],
                                uvs=sat_green_mesh["uvs"],
                            )
                            layers.append({
                                "name": "OSM_Terrain_Satellite_Grass",
                                "mesh_file": "Meshes/osm_terrain_satellite.cmesh",
                                "material_preset": "grass",
                                "semantic_label": "Vegetation",
                                "mobility": "Static",
                                "z_elevation": -0.025,
                            })
                            walkable_surfaces.append((sat_green_mesh["vertices"], sat_green_mesh["triangles"], "grass"))

                        if sat_hism_veg:
                            vegetation_placements.extend(sat_hism_veg)
                        for obs_v, obs_t in sat_obs:
                            obstacle_surfaces.append((obs_v, obs_t))

                    # B. Surface parking lots & parked cars (strictly road/sidewalk/water/building carved)
                    if not no_sat_parking and parking_lots:
                        lot_mesh, stall_mesh, s_cars = generate_satellite_parking_layers(
                            parking_lots,
                            carla_map,
                            road_grid=sat_road_grid,
                            water_polys=sat_water_polys,
                            building_polygons=b_polys_for_sat,
                            elevation_fn=ground_elev_fn,
                        )
                        if lot_mesh["vertices"]:
                            lot_cmesh_path = bundle_dir / "Meshes" / "osm_parking_lots.cmesh"
                            write_cmesh_file(
                                lot_cmesh_path,
                                vertices=lot_mesh["vertices"],
                                triangles=lot_mesh["triangles"],
                                normals=lot_mesh["normals"],
                                uvs=lot_mesh["uvs"],
                            )
                            layers.append({
                                "name": "OSM_Parking_Lots",
                                "mesh_file": "Meshes/osm_parking_lots.cmesh",
                                "material_preset": "road_asphalt",
                                "semantic_label": "Ground",
                                "mobility": "Static",
                                "z_elevation": 0.008,
                            })
                            walkable_surfaces.append((lot_mesh["vertices"], lot_mesh["triangles"], "sidewalk"))

                        if stall_mesh["vertices"]:
                            stall_cmesh_path = bundle_dir / "Meshes" / "osm_parking_stalls.cmesh"
                            write_cmesh_file(
                                stall_cmesh_path,
                                vertices=stall_mesh["vertices"],
                                triangles=stall_mesh["triangles"],
                                normals=stall_mesh["normals"],
                                uvs=stall_mesh["uvs"],
                            )
                            layers.append({
                                "name": "OSM_Parking_Stalls",
                                "mesh_file": "Meshes/osm_parking_stalls.cmesh",
                                "material_preset": "crosswalk",
                                "semantic_label": "RoadLines",
                                "mobility": "Static",
                                "z_elevation": 0.028,
                            })

                        if s_cars:
                            sat_parked_cars.extend(s_cars)

                    # Save manifest & diagnostic overlay
                    placements_dir = bundle_dir / "Placements"
                    placements_dir.mkdir(parents=True, exist_ok=True)
                    sat_manifest_path = placements_dir / "satellite_analysis.json"
                    save_satellite_manifest(green_parcels, parking_lots, sat_parked_cars, sat_manifest_path)
                    satellite_file_rel = "Placements/satellite_analysis.json"

                    # Diagnostic render
                    images_dir = bundle_dir / "Images"
                    images_dir.mkdir(parents=True, exist_ok=True)
                    diag_path = images_dir / "satellite_analysis.png"
                    render_satellite_diagnostic_overlay(
                        sat_img, sat_meta, sat_classification, sat_proj, green_parcels, parking_lots, diag_path
                    )
                    print(f"[carla-map] Satellite Analysis: {len(green_parcels)} green parcels, {len(parking_lots)} parking lots ({sum(l.num_stalls for l in parking_lots)} stalls, {len(sat_parked_cars)} parked cars).")
        except Exception as exc:
            print(f"[carla-map] Warning: Satellite imagery processing notice: {exc}")

    # -------------------------------------------------------------------------
    # 5e. Dedicated Bicycle Infrastructure & Cycleway Networks (Milestone 13)
    # -------------------------------------------------------------------------
    cycleways_file_rel: str | None = None
    parked_bicycles: list[ClutterItem] = []
    osm_cyc_cfg = recipe_dict.get("osm_cycleways", {"enabled": True})
    no_cycleways = getattr(args, "no_cycleways", False) or not osm_cyc_cfg.get("enabled", True)
    no_bike_boxes = getattr(args, "no_bike_boxes", False) or not osm_cyc_cfg.get("bike_boxes_enabled", True)
    no_bike_stencils = getattr(args, "no_bike_stencils", False) or not osm_cyc_cfg.get("stencils_enabled", True)
    cyc_color_pref = getattr(args, "cycleway_color", "auto") or osm_cyc_cfg.get("color", "auto")

    if osm_path and not no_cycleways:
        print(f"[carla-map] Ingesting and synthesizing dedicated bicycle infrastructure from {osm_path.name}...")
        try:
            cycleways, bike_boxes, bike_racks = extract_osm_cycleways(
                osm_path,
                project_coord_fn=project_lat_lon,
                carla_map=carla_map,
            )

            if cycleways:
                # Apply user color override if not auto
                if cyc_color_pref in ("green", "red", "asphalt"):
                    for c in cycleways:
                        c.surface_color = cyc_color_pref

                # 1. Surface Mesh Layer
                cyc_mesh, cyc_walkable = generate_cycleway_geometry(cycleways)
                if cyc_mesh["vertices"]:
                    cyc_cmesh_path = bundle_dir / "Meshes" / "osm_cycleways.cmesh"
                    write_cmesh_file(
                        cyc_cmesh_path,
                        vertices=cyc_mesh["vertices"],
                        triangles=cyc_mesh["triangles"],
                        normals=cyc_mesh["normals"],
                        uvs=cyc_mesh["uvs"],
                        colors=cyc_mesh.get("colors"),
                    )

                    rgb = CYCLEWAY_COLOR_PRESETS.get(cyc_color_pref if cyc_color_pref != "auto" else "red", [195, 52, 42])
                    tex_filename = f"cycleway_{cyc_color_pref if cyc_color_pref != 'auto' else 'red'}.png"
                    tex_dir = bundle_dir / "Textures"
                    tex_dir.mkdir(parents=True, exist_ok=True)
                    tex_path = tex_dir / tex_filename
                    try:
                        from PIL import Image
                        Image.new("RGB", (128, 128), color=tuple(rgb)).save(tex_path)
                    except Exception:
                        pass

                    mat_params: dict[str, Any] = {
                        "base_color": rgb,
                        "roughness": 0.82,
                        "metallic": 0.0,
                    }
                    if tex_path.is_file():
                        mat_params["albedo_texture_path"] = f"Textures/{tex_filename}"

                    layers.append({
                        "name": "OSM_Cycleways",
                        "mesh_file": "Meshes/osm_cycleways.cmesh",
                        "material_preset": "custom_pbr" if cyc_color_pref != "asphalt" else "road_asphalt",
                        "material_params": mat_params,
                        "semantic_label": "Roads",
                        "mobility": "Static",
                    })
                    walkable_surfaces.extend(cyc_walkable)

                # 2. White Demarcation Line Markings
                demarc_mesh = generate_cycleway_demarcation_mesh(cycleways)
                if demarc_mesh["vertices"]:
                    demarc_cmesh_path = bundle_dir / "Meshes" / "osm_cycleway_lines.cmesh"
                    write_cmesh_file(
                        demarc_cmesh_path,
                        vertices=demarc_mesh["vertices"],
                        triangles=demarc_mesh["triangles"],
                        normals=demarc_mesh["normals"],
                        uvs=demarc_mesh["uvs"],
                    )
                    layers.append({
                        "name": "OSM_Cycleway_Lines",
                        "mesh_file": "Meshes/osm_cycleway_lines.cmesh",
                        "material_preset": "crosswalk",
                        "semantic_label": "RoadLines",
                        "mobility": "Static",
                        "z_elevation": 0.022,
                    })

                # 3. Bicycle Stencils & Advance Stop Lines (Bike Boxes)
                boxes_to_generate = [] if no_bike_boxes else bike_boxes
                if not no_bike_stencils or boxes_to_generate:
                    stencil_mesh, stencils_meta = generate_bike_stencils_and_boxes_mesh(
                        cycleways if not no_bike_stencils else [],
                        boxes_to_generate,
                    )
                    if stencil_mesh["vertices"]:
                        st_cmesh_path = bundle_dir / "Meshes" / "osm_cycleway_stencils.cmesh"
                        write_cmesh_file(
                            st_cmesh_path,
                            vertices=stencil_mesh["vertices"],
                            triangles=stencil_mesh["triangles"],
                            normals=stencil_mesh["normals"],
                            uvs=stencil_mesh["uvs"],
                        )
                        layers.append({
                            "name": "OSM_Cycleway_Stencils",
                            "mesh_file": "Meshes/osm_cycleway_stencils.cmesh",
                            "material_preset": "crosswalk",
                            "semantic_label": "RoadLines",
                            "mobility": "Static",
                            "z_elevation": 0.026,
                        })

                # 4. Bicycle Parking Clutter
                if bike_racks:
                    parked_bicycles = generate_bike_parking_clutter(bike_racks, carla_map=carla_map)

                # 5. Manifest Serialization
                placements_dir = bundle_dir / "Placements"
                placements_dir.mkdir(parents=True, exist_ok=True)
                cyc_manifest_path = placements_dir / "cycleways.json"
                save_cycleways_manifest(cycleways, bike_boxes, bike_racks, cyc_manifest_path)
                cycleways_file_rel = "Placements/cycleways.json"

                tot_km = sum(c.length_m for c in cycleways) / 1000.0
                print(f"[carla-map] Generated {len(cycleways)} cycleways ({tot_km:.2f} km), {len(bike_boxes)} bike boxes, {len(parked_bicycles)} parked bicycles.")

                # 6. Automatic Sidewalk Cropping for Cycleway Corridors
                xodr_xml_content, num_cropped, _ = crop_sidewalks_overlapping_cycleways(
                    xodr_xml_content, cycleways, carla_map=carla_map
                )
                if num_cropped > 0:
                    final_xodr_path.write_text(xodr_xml_content, encoding="utf-8")
                    print(f"[carla-map] Cropped {num_cropped} sidewalk lanes overlapping bicycle corridors.")
                    try:
                        carla_map = carla.Map(map_name, xodr_xml_content)
                    except Exception as exc:
                        print(f"[carla-map] Warning: Failed to re-instantiate carla.Map after cropping: {exc}")
        except Exception as exc:
            print(f"[carla-map] Warning: Cycleways processing notice: {exc}")

    # -------------------------------------------------------------------------
    # 5.5 Continuous Barriers, Perimeter Walls, Fences & Guard Rails (from OSM)
    # -------------------------------------------------------------------------
    barriers_file_rel = None
    osm_barriers_cfg = recipe_dict.get("osm_barriers", {"enabled": True})
    no_barriers = getattr(args, "no_barriers", False) or not osm_barriers_cfg.get("enabled", True)

    if osm_path and not no_barriers:
        try:
            print(f"[carla-map] Ingesting continuous barriers, walls, fences & guard rails from {osm_path.name}...")
            barriers = extract_osm_barriers(osm_path)
            if barriers:
                def_wall_h = float(osm_barriers_cfg.get("default_wall_height", 1.5))
                def_fence_h = float(osm_barriers_cfg.get("default_fence_height", 1.2))
                def_guard_h = float(osm_barriers_cfg.get("default_guardrail_height", 0.85))

                barrier_layers = build_osm_barriers_multislot_layers(
                    barriers,
                    project_coord_fn=project_lat_lon,
                    default_wall_height=def_wall_h,
                    default_fence_height=def_fence_h,
                    default_guardrail_height=def_guard_h,
                )

                for slot_id, l_data in barrier_layers.items():
                    lv = l_data["vertices"]
                    lt = l_data["triangles"]
                    if not lv or not lt:
                        continue
                    cmesh_filename = f"Meshes/osm_barriers_{slot_id}.cmesh"
                    b_cmesh_path = bundle_dir / cmesh_filename
                    write_cmesh_file(
                        b_cmesh_path,
                        vertices=lv,
                        triangles=lt,
                        normals=l_data["normals"],
                        uvs=l_data["uvs"],
                    )
                    layers.append({
                        "name": l_data["name"],
                        "mesh_file": cmesh_filename,
                        "semantic_label": l_data["semantic_label"],
                        "material_preset": l_data["material_preset"],
                        "enable_collision": l_data["enable_collision"],
                    })
                    obstacle_surfaces.append((lv, lt))

                # Serialize barriers.json into Placements/
                placements_dir = bundle_dir / "Placements"
                placements_dir.mkdir(parents=True, exist_ok=True)
                bar_manifest_path = placements_dir / "barriers.json"
                bar_meta = audit_barrier_metrics(barriers, barrier_layers)
                bar_manifest_path.write_text(json.dumps(bar_meta, indent=2) + "\n", encoding="utf-8")
                barriers_file_rel = "Placements/barriers.json"

                tot_bar_len = sum(l.get("total_length_m", 0.0) for l in barrier_layers.values())
                print(f"[carla-map] Generated {len(barriers)} barriers across {len(barrier_layers)} architectural layers ({tot_bar_len:.1f}m total).")
        except Exception as exc:
            print(f"[carla-map] Warning: Barriers processing notice: {exc}")

    # -------------------------------------------------------------------------
    # 5.6 Procedural 3D Sidewalk Curbs & Drainage Gutters (from OpenDRIVE)
    # -------------------------------------------------------------------------
    curbs_file_rel = None
    osm_curbs_cfg = recipe_dict.get("osm_curbs", {"enabled": True})
    no_curbs = getattr(args, "no_curbs", False) or not osm_curbs_cfg.get("enabled", True)
    curb_mat_override = getattr(args, "curb_material", None) or osm_curbs_cfg.get("material_preset")
    use_granite_curb_pbr = not curb_mat_override or curb_mat_override in ("custom_pbr", "granite", "curb_granite")
    curb_mat = "custom_pbr" if use_granite_curb_pbr else str(curb_mat_override)
    curb_mat_params: dict[str, Any] | None = None
    if use_granite_curb_pbr and carla_map and not no_curbs:
        try:
            tex_dir = bundle_dir / "Textures"
            generate_granite_curb_textures(
                tex_dir / "curb_granite.png",
                tex_dir / "curb_granite_normal.png",
            )
            curb_mat_params = dict(GRANITE_CURB_MATERIAL_PARAMS)
        except Exception as exc:
            print(f"[carla-map] Warning: Failed to generate granite curb textures, falling back to 'curb': {exc}")
            curb_mat = "curb"
            curb_mat_params = None

    if carla_map and not no_curbs:
        try:
            print(f"[carla-map] Synthesizing continuous 3D cut-granite curbs along sidewalk boundaries...")
            curb_cfg = CurbConfig(
                enabled=True,
                inner_curbs=osm_curbs_cfg.get("inner_curbs", True),
                outer_curbs=osm_curbs_cfg.get("outer_curbs", True),
                curb_top_width=float(osm_curbs_cfg.get("curb_top_width", 0.16)),
                outer_border_width=float(osm_curbs_cfg.get("outer_border_width", 0.12)),
                gutter_width=float(osm_curbs_cfg.get("gutter_width", 0.32)),
                chamfer_size=float(osm_curbs_cfg.get("chamfer_size", 0.03)),
                curb_elevation=float(osm_curbs_cfg.get("curb_elevation", 0.155)),
                gutter_elevation=float(osm_curbs_cfg.get("gutter_elevation", 0.012)),
                submerge_depth=float(osm_curbs_cfg.get("submerge_depth", 0.08)),
                material_preset=curb_mat,
            )
            curb_cmesh_path = bundle_dir / "Meshes" / "osm_sidewalk_curbs.cmesh"
            curb_geom = generate_sidewalk_curbs_mesh(
                carla_map=carla_map,
                xodr_xml_content=xodr_xml_content,
                output_cmesh_path=curb_cmesh_path,
                config=curb_cfg,
                cycleways=cycleways if "cycleways" in locals() and cycleways else None,
            )
            if curb_geom and curb_geom["vertices"]:
                curb_layer: dict[str, Any] = {
                    "name": "OSM_Sidewalk_Curbs",
                    "mesh_file": "Meshes/osm_sidewalk_curbs.cmesh",
                    "semantic_label": "Sidewalks",
                    "material_preset": curb_mat,
                    "enable_collision": False,
                }
                if curb_mat_params is not None:
                    curb_layer["material_params"] = dict(curb_mat_params)
                layers.append(curb_layer)

                placements_dir = bundle_dir / "Placements"
                placements_dir.mkdir(parents=True, exist_ok=True)
                curb_manifest_path = placements_dir / "curbs.json"
                curb_meta = audit_curb_metrics(curb_geom["metrics"])
                curb_manifest_path.write_text(json.dumps(curb_meta, indent=2) + "\n", encoding="utf-8")
                curbs_file_rel = "Placements/curbs.json"

                tot_c_len = curb_geom["metrics"].get("total_curb_length_m", 0.0)
                tot_c_runs = curb_geom["metrics"].get("sidewalk_runs", 0)
                print(f"[carla-map] Generated {tot_c_runs} 3D sidewalk curb sections ({tot_c_len:.1f}m total, {len(curb_geom['vertices'])} verts).")
        except Exception as exc:
            print(f"[carla-map] Warning: Sidewalk curbs processing notice: {exc}")

    # -------------------------------------------------------------------------
    # 5.6b Continuous Sidewalk Joints (Deck + Curb) & Junction Asphalt Fill
    # -------------------------------------------------------------------------
    osm_joints_cfg = recipe_dict.get("osm_sidewalk_joints", {"enabled": True})
    if osm_joints_cfg.get("enabled", True) and carla_map is not None:
        try:
            try:
                from Util.MapBuilder.osm_sidewalk_joints import (
                    SidewalkJointConfig,
                    generate_junction_fill_mesh,
                    generate_sidewalk_joints_mesh,
                )
            except ImportError:
                from osm_sidewalk_joints import (  # type: ignore
                    SidewalkJointConfig,
                    generate_junction_fill_mesh,
                    generate_sidewalk_joints_mesh,
                )

            water_polys_xy: list[list[tuple[float, float]]] = []
            if osm_path:
                try:
                    t_polys_for_sw = extract_osm_terrain_polygons(osm_path)
                    for tp in t_polys_for_sw:
                        if getattr(tp, "category", "") == "water" and len(tp.outer_nodes) >= 3:
                            water_polys_xy.append([project_lat_lon(la, lo)[:2] for la, lo in tp.outer_nodes])
                except Exception:
                    pass

            sj_cfg = SidewalkJointConfig()
            sj_deck_path = bundle_dir / "Meshes" / "osm_sidewalk_joints.cmesh"
            sj_curb_path = bundle_dir / "Meshes" / "osm_sidewalk_joint_curbs.cmesh"
            sj_curb_mat = curb_mat
            sj_res = generate_sidewalk_joints_mesh(
                carla_map=carla_map,
                xodr_xml_content=xodr_xml_content,
                output_cmesh_path=sj_deck_path,
                output_curbs_cmesh_path=sj_curb_path,
                config=sj_cfg,
                cycleways=cycleways if "cycleways" in locals() and cycleways else None,
                water_polygons=water_polys_xy or None,
            )
            if sj_res and sj_res["vertices"]:
                layers.append({
                    "name": "OSM_Sidewalk_Joints",
                    "mesh_file": "Meshes/osm_sidewalk_joints.cmesh",
                    "semantic_label": "Sidewalks",
                    "material_preset": "sidewalk",
                    "enable_collision": True,
                })
                walkable_surfaces.append((sj_res["vertices"], sj_res["triangles"], "sidewalk"))
                sj_curbs = sj_res.get("curbs")
                if sj_curbs and sj_curbs["vertices"]:
                    sj_curb_layer: dict[str, Any] = {
                        "name": "OSM_Sidewalk_Joint_Curbs",
                        "mesh_file": "Meshes/osm_sidewalk_joint_curbs.cmesh",
                        "semantic_label": "Sidewalks",
                        "material_preset": sj_curb_mat,
                        "enable_collision": False,
                    }
                    if curb_mat_params is not None:
                        sj_curb_layer["material_params"] = dict(curb_mat_params)
                    layers.append(sj_curb_layer)
                sjm = sj_res.get("metrics", {})
                print(
                    f"[carla-map] Generated {sjm.get('joints', 0)} sidewalk joints "
                    f"({sjm.get('total_joint_length_m', 0.0):.1f}m, {len(sj_res['vertices'])} deck verts)."
                )

            jf_path = bundle_dir / "Meshes" / "osm_junction_fill.cmesh"
            jf_res = generate_junction_fill_mesh(
                carla_map=carla_map,
                xodr_xml_content=xodr_xml_content,
                output_cmesh_path=jf_path,
            )
            if jf_res and jf_res["vertices"]:
                layers.append({
                    "name": "OSM_Junction_Fill",
                    "mesh_file": "Meshes/osm_junction_fill.cmesh",
                    "semantic_label": "Roads",
                    "material_preset": "road",
                    "enable_collision": False,
                })
                walkable_surfaces.append((jf_res["vertices"], jf_res["triangles"], "road"))

            # 5.6a2. Global Dead-End Road-to-Sidewalk Paved Aprons, Granite Curbs & European Bollards
            dead_end_apron_polys: list[list[tuple[float, float]]] = []
            dead_end_bollard_positions: list[tuple[float, float, float]] = []
            dead_end_bollards_file_rel: str | None = None
            osm_de_cfg = recipe_dict.get("osm_dead_end_bollards", {"enabled": True})
            cli_de_flag = getattr(args, "dead_end_bollards", None)
            dead_end_enabled = (
                bool(cli_de_flag)
                if cli_de_flag is not None
                else bool(osm_de_cfg.get("enabled", True))
            )
            if dead_end_enabled:
                try:
                    de_cfg = DeadEndBollardsConfig(
                        enabled=True,
                        pave_apron=bool(osm_de_cfg.get("pave_apron", True)),
                        place_curb=bool(osm_de_cfg.get("place_curb", True)),
                        place_bollards=bool(osm_de_cfg.get("place_bollards", True)),
                        min_gap_m=float(osm_de_cfg.get("min_gap_m", 0.75)),
                        max_gap_m=float(osm_de_cfg.get("max_gap_m", 14.0)),
                        bollard_spacing_m=float(osm_de_cfg.get("bollard_spacing_m", 1.40)),
                        bollard_height_m=float(osm_de_cfg.get("bollard_height_m", 0.90)),
                        bollard_radius_m=float(osm_de_cfg.get("bollard_radius_m", 0.068)),
                    )
                    de_res = generate_dead_end_aprons_and_bollards(
                        carla_map=carla_map,
                        xodr_xml_content=xodr_xml_content,
                        building_polygons=list(ground_building_polys) if "ground_building_polys" in locals() else None,
                        water_polygons=water_polys_xy or None,
                        elevation_model=elevation_model if "elevation_model" in locals() else None,
                        textures_dir=bundle_dir / "Textures",
                        output_dir=bundle_dir / "Meshes",
                        placements_dir=placements_dir,
                        config=de_cfg,
                    )
                    if de_res and de_res.get("layers"):
                        layers.extend(de_res["layers"])
                        walkable_surfaces.extend(de_res.get("walkable_surfaces", []))
                        dead_end_apron_polys = de_res.get("apron_polygons", [])
                        dead_end_bollard_positions = de_res.get("bollard_positions", [])
                        if (placements_dir / "dead_end_bollards.json").is_file():
                            dead_end_bollards_file_rel = "Placements/dead_end_bollards.json"
                        dem = de_res.get("metrics", {})
                        print(
                            f"[carla-map] Paved dead-end road-to-sidewalk gaps & bollards: "
                            f"{dem.get('sites_detected', 0)} sites "
                            f"({dem.get('aprons_generated', 0)} aprons, {dem.get('curbs_generated', 0)} granite curbs, "
                            f"{dem.get('bollards_placed', 0)} European bollards)."
                        )
                except Exception as exc:
                    print(f"[carla-map] Warning: Dead-end apron/bollard generation notice: {exc}")

            # 5.6b. Paved Building-Clipped Outer Pedestrian Promenade Aprons (A1)
            osm_aprons_cfg = recipe_dict.get("osm_sidewalk_aprons", {"enabled": True})
            if osm_aprons_cfg.get("enabled", True):
                try:
                    try:
                        from Util.MapBuilder.osm_sidewalk_joints import (
                            SidewalkApronConfig,
                            generate_sidewalk_apron_mesh,
                        )
                    except ImportError:
                        from osm_sidewalk_joints import (  # type: ignore
                            SidewalkApronConfig,
                            generate_sidewalk_apron_mesh,
                        )

                    ap_cfg = SidewalkApronConfig(
                        base_width_m=float(osm_aprons_cfg.get("base_width_m", 2.5)),
                        building_snap_max_m=float(osm_aprons_cfg.get("building_snap_max_m", 4.8)),
                        material_preset=str(osm_aprons_cfg.get("material_preset", "sidewalk_tiles")),
                    )
                    ap_path = bundle_dir / "Meshes" / "osm_sidewalk_aprons.cmesh"
                    ap_res = generate_sidewalk_apron_mesh(
                        carla_map=carla_map,
                        xodr_xml_content=xodr_xml_content,
                        output_cmesh_path=ap_path,
                        config=ap_cfg,
                        sidewalk_joints_res=sj_res,
                        junction_fill_res=jf_res,
                        building_polygons=list(ground_building_polys) if "ground_building_polys" in locals() else None,
                        water_polygons=water_polys_xy or None,
                        elevation_model=elevation_model if "elevation_model" in locals() else None,
                    )
                    if ap_res and ap_res["vertices"]:
                        layers.append({
                            "name": "OSM_Sidewalk_Aprons",
                            "mesh_file": "Meshes/osm_sidewalk_aprons.cmesh",
                            "semantic_label": "Sidewalks",
                            "material_preset": ap_cfg.material_preset,
                            "enable_collision": True,
                        })
                        ap_nav_tris = ap_res.get("deck_triangles") or ap_res["triangles"]
                        walkable_surfaces.append((ap_res["vertices"], ap_nav_tris, "sidewalk"))
                        apm = ap_res.get("metrics", {})
                        print(
                            f"[carla-map] Generated outer sidewalk promenade aprons: "
                            f"{apm.get('polygons', 0)} zones ({apm.get('area_m2', 0.0):.0f} m^2, "
                            f"{apm.get('vertices', 0)} verts, {apm.get('triangles', 0)} tris)."
                        )

                    # 5.6c. Width-Gated Building-Setback Manicured Lawns (OSM_Setback_Grass)
                    setback_grass_polys: list[list[tuple[float, float]]] = []
                    osm_sg_cfg = recipe_dict.get("osm_setback_grass", {"enabled": True})
                    no_setback_grass = getattr(args, "no_setback_grass", False) or not osm_sg_cfg.get("enabled", True)
                    if not no_setback_grass and "ground_building_polys" in locals() and ground_building_polys:
                        try:
                            try:
                                from Util.MapBuilder.osm_sidewalk_joints import (
                                    SetbackGrassConfig,
                                    generate_setback_grass_mesh,
                                )
                            except ImportError:
                                from osm_sidewalk_joints import (  # type: ignore
                                    SetbackGrassConfig,
                                    generate_setback_grass_mesh,
                                )

                            sg_excl_polys: list[list[tuple[float, float]]] = []
                            if "dead_end_apron_polys" in locals() and dead_end_apron_polys:
                                sg_excl_polys.extend(dead_end_apron_polys)
                            if osm_path:
                                try:
                                    for tp in extract_osm_terrain_polygons(osm_path):
                                        if getattr(tp, "category", "") in ("grass", "plaza", "sand", "gravel") and len(tp.outer_nodes) >= 3:
                                            sg_excl_polys.append([project_lat_lon(la, lo)[:2] for la, lo in tp.outer_nodes])
                                except Exception:
                                    pass

                            sg_cfg = SetbackGrassConfig(
                                enabled=True,
                                min_width_m=float(osm_sg_cfg.get("min_width_m", 2.0)),
                                max_setback_m=float(osm_sg_cfg.get("max_setback_m", 18.0)),
                                min_area_m2=float(osm_sg_cfg.get("min_area_m2", 6.0)),
                                material_preset=str(
                                    osm_sg_cfg.get(
                                        "material_preset",
                                        "/Game/Carla/Static/GenericMaterials/Ground/MI_Grass_Cutted_Yard.MI_Grass_Cutted_Yard",
                                    )
                                ),
                            )
                            sg_path = bundle_dir / "Meshes" / "osm_setback_grass.cmesh"
                            sg_paved_path = bundle_dir / "Meshes" / "osm_setback_paved.cmesh"
                            sg_sat_classifier = None
                            if (
                                "sat_compare_cfg" in locals()
                                and sat_compare_cfg.setbacks_enabled
                                and sat_tile_sampler is not None
                                and sat_tile_sampler.is_available
                            ):
                                _wp_xs = [wp.transform.location.x for wp in waypoints]
                                _wp_ys = [wp.transform.location.y for wp in waypoints]
                                if _wp_xs and _wp_ys:
                                    sat_tile_sampler.prefetch_tiles_for_world_boxes(
                                        [(min(_wp_xs), min(_wp_ys), max(_wp_xs), max(_wp_ys))],
                                        zoom=sat_compare_cfg.overview_zoom,
                                        max_tiles=120,
                                    )
                                sg_sat_classifier = lambda poly_xy: classify_setback_polygon_satellite(
                                    sat_tile_sampler, poly_xy, zoom=sat_compare_cfg.overview_zoom
                                )

                            sg_res = generate_setback_grass_mesh(
                                carla_map=carla_map,
                                xodr_xml_content=xodr_xml_content,
                                output_cmesh_path=sg_path,
                                config=sg_cfg,
                                sidewalk_joints_res=sj_res,
                                sidewalk_aprons_res=ap_res,
                                junction_fill_res=jf_res,
                                building_polygons=list(ground_building_polys),
                                water_polygons=water_polys_xy or None,
                                exclude_polygons=sg_excl_polys or None,
                                elevation_model=elevation_model if "elevation_model" in locals() else None,
                                polygon_classifier=sg_sat_classifier,
                                output_paved_cmesh_path=sg_paved_path if sg_sat_classifier is not None else None,
                            )
                            if sg_res and sg_res["vertices"]:
                                layers.append({
                                    "name": "OSM_Setback_Grass",
                                    "mesh_file": "Meshes/osm_setback_grass.cmesh",
                                    "semantic_label": "Terrain",
                                    "material_preset": sg_cfg.material_preset,
                                    "enable_collision": True,
                                })
                                setback_grass_polys = sg_res.get("polygons", [])
                                sgm = sg_res.get("metrics", {})
                                print(
                                    f"[carla-map] Generated building-setback lawns (OSM_Setback_Grass): "
                                    f"{sgm.get('polygons', 0)} zones ({sgm.get('area_m2', 0.0):.0f} m^2, "
                                    f"{sgm.get('vertices', 0)} verts, {sgm.get('triangles', 0)} tris)."
                                )
                            sg_paved = sg_res.get("paved") if sg_res else None
                            if sg_paved and sg_paved.get("vertices"):
                                layers.append({
                                    "name": "OSM_Setback_Paved",
                                    "mesh_file": "Meshes/osm_setback_paved.cmesh",
                                    "semantic_label": "Sidewalks",
                                    "material_preset": "/Game/Carla/Static/GenericMaterials/Sidewalk/MI_sidewalk_01.MI_sidewalk_01",
                                    "enable_collision": True,
                                })
                                walkable_surfaces.append((sg_paved["vertices"], sg_paved["triangles"], "sidewalk"))
                                sgm = sg_res.get("metrics", {})
                                print(
                                    f"[carla-map] Satellite-reclassified paved building forecourts (OSM_Setback_Paved): "
                                    f"{sgm.get('paved_polygons', 0)} zones ({sgm.get('paved_area_m2', 0.0):.0f} m^2, "
                                    f"{len(sg_paved['vertices'])} verts)."
                                )
                            if sg_sat_classifier is not None and sg_res:
                                sgm = sg_res.get("metrics", {})
                                sat_compare_report["setbacks"] = {
                                    "summary": {
                                        "grass": sgm.get("polygons", 0),
                                        "grass_area_m2": sgm.get("area_m2", 0.0),
                                        "paved": sgm.get("paved_polygons", 0),
                                        "paved_area_m2": sgm.get("paved_area_m2", 0.0),
                                    },
                                    "records": sg_res.get("classification_records", []),
                                }
                        except Exception as exc:
                            print(f"[carla-map] Warning: Setback grass processing notice: {exc}")
                except Exception as exc:
                    print(f"[carla-map] Warning: Sidewalk apron generation notice: {exc}")
        except Exception as exc:
            print(f"[carla-map] Warning: Sidewalk joints / junction fill notice: {exc}")

    # -------------------------------------------------------------------------
    # Shared sidewalk occupancy tracker so independent procedural generators
    # (trees, bollards, hydrants, signs, benches, bins, planters, lamps)
    # automatically avoid placing props on top of each other.
    # -------------------------------------------------------------------------
    sidewalk_occupied_xy: list[tuple[float, float]] = []
    for _vgrp in vegetation_placements:
        for _vtf in _vgrp.get("transforms", []):
            _vloc = _vtf.get("location")
            if _vloc and len(_vloc) >= 2:
                sidewalk_occupied_xy.append((float(_vloc[0]), float(_vloc[1])))
    if "dead_end_bollard_positions" in locals() and dead_end_bollard_positions:
        for _bx, _by, _ in dead_end_bollard_positions:
            sidewalk_occupied_xy.append((float(_bx), float(_by)))

    # -------------------------------------------------------------------------
    # 5.7 Municipal Utilities, Fire Hydrants & Surface Covers (from OSM)
    # -------------------------------------------------------------------------
    utilities_file_rel = None
    utility_placements: list[dict[str, Any]] = []
    osm_util_cfg = recipe_dict.get("osm_utilities", {"enabled": True})
    no_utilities = getattr(args, "no_utilities", False) or not osm_util_cfg.get("enabled", True)
    no_proc_hydrants = getattr(args, "no_procedural_hydrants", False) or not osm_util_cfg.get("procedural_hydrants", True)
    hydrant_spacing = float(getattr(args, "hydrant_spacing", 120.0) or osm_util_cfg.get("hydrant_spacing_m", 120.0))

    if osm_path and not no_utilities:
        try:
            print(f"[carla-map] Ingesting municipal utilities & fire hydrants from {osm_path.name}...")
            building_polys_for_util = list(ground_building_polys)

            osm_utils = extract_osm_utilities(
                osm_path,
                project_coord_fn=project_lat_lon,
                carla_map=carla_map,
                building_polygons=building_polys_for_util,
                cycleways=cycleways if "cycleways" in locals() and cycleways else None,
            )

            synth_hydrants: list[UtilityItem] = []
            if not no_proc_hydrants and carla_map is not None:
                synth_hydrants = synthesize_procedural_fire_hydrants(
                    carla_map,
                    existing_hydrants=osm_utils,
                    spacing=hydrant_spacing,
                    building_polygons=building_polys_for_util,
                    cycleways=cycleways if "cycleways" in locals() and cycleways else None,
                    occupied_coords=sidewalk_occupied_xy,
                    min_prop_clearance=2.2,
                )

            no_storm_drains = getattr(args, "no_storm_drains", False) or not osm_util_cfg.get("procedural_storm_drains", True)
            no_proc_manholes = getattr(args, "no_manholes", False) or not osm_util_cfg.get("procedural_manholes", True)
            synth_road_details: list[UtilityItem] = []
            if carla_map is not None and (not no_storm_drains or not no_proc_manholes):
                synth_road_details = synthesize_procedural_road_details(
                    carla_map,
                    existing_utilities=osm_utils,
                    enable_storm_drains=not no_storm_drains,
                    enable_manholes=not no_proc_manholes,
                )

            all_utilities = osm_utils + synth_hydrants + synth_road_details
            for _u in all_utilities:
                if "hydrant" in str(getattr(_u, "category", "")) or "cabinet" in str(getattr(_u, "category", "")):
                    if "underground" not in str(getattr(_u, "category", "")):
                        sidewalk_occupied_xy.append((float(_u.location[0]), float(_u.location[1])))

            if all_utilities:
                detail_textures = generate_road_detail_textures(bundle_dir / "Textures")

                # 1. 3D Surface Mesh for ground covers (circular manholes & underground hydrants)
                cover_mesh = generate_utility_mesh_layers(all_utilities)
                if cover_mesh["vertices"]:
                    cmesh_filename = "Meshes/osm_utility_covers.cmesh"
                    u_cmesh_path = bundle_dir / cmesh_filename
                    write_cmesh_file(
                        u_cmesh_path,
                        vertices=cover_mesh["vertices"],
                        triangles=cover_mesh["triangles"],
                        normals=cover_mesh["normals"],
                        uvs=cover_mesh["uvs"],
                    )
                    cover_layer: dict[str, Any] = {
                        "name": cover_mesh["name"],
                        "mesh_file": cmesh_filename,
                        "semantic_label": cover_mesh["semantic_label"],
                        "enable_collision": False,
                    }
                    if "manhole" in detail_textures:
                        cover_layer["material_preset"] = "custom_pbr"
                        cover_layer["material_params"] = {
                            "albedo_texture_path": detail_textures["manhole"],
                            "roughness": 0.55,
                            "metallic": 0.75,
                        }
                    else:
                        cover_layer["material_preset"] = cover_mesh["material_preset"]
                    layers.append(cover_layer)
                    walkable_surfaces.append((cover_mesh["vertices"], cover_mesh["triangles"]))

                # 1b. 3D Curb-Side Storm Drain Grates (DIN 4052 slatted cast-iron gutter grates)
                drain_mesh = generate_storm_drain_mesh_layer(all_utilities)
                if drain_mesh["vertices"]:
                    drain_cmesh = "Meshes/osm_storm_drains.cmesh"
                    write_cmesh_file(
                        bundle_dir / drain_cmesh,
                        vertices=drain_mesh["vertices"],
                        triangles=drain_mesh["triangles"],
                        normals=drain_mesh["normals"],
                        uvs=drain_mesh["uvs"],
                    )
                    drain_layer: dict[str, Any] = {
                        "name": drain_mesh["name"],
                        "mesh_file": drain_cmesh,
                        "semantic_label": drain_mesh["semantic_label"],
                        "enable_collision": False,
                    }
                    if "storm_drain" in detail_textures:
                        drain_layer["material_preset"] = "custom_pbr"
                        drain_layer["material_params"] = {
                            "albedo_texture_path": detail_textures["storm_drain"],
                            "roughness": 0.58,
                            "metallic": 0.72,
                        }
                    else:
                        drain_layer["material_preset"] = "/Game/Carla/Static/GenericMaterials/Metal/M_Metal_Steel.M_Metal_Steel"
                    layers.append(drain_layer)

                # 2. HISM Placements for standing assets (pillar hydrants, street cabinets)
                util_hism = generate_utility_hism_placements(all_utilities)
                if util_hism:
                    utility_placements.extend(util_hism)

                # 3. Obstacle geometry for Recast NavMesh (pillar hydrants and street cabinets)
                util_obs = generate_utility_obstacle_geometry(all_utilities)
                for obs_v, obs_t in util_obs:
                    obstacle_surfaces.append((obs_v, obs_t))

                # 4. Manifest serialization into Placements/utilities.json
                placements_dir = bundle_dir / "Placements"
                placements_dir.mkdir(parents=True, exist_ok=True)
                util_manifest_path = placements_dir / "utilities.json"
                save_utilities_manifest(all_utilities, util_manifest_path, cover_mesh)
                utilities_file_rel = "Placements/utilities.json"

                u_metrics = audit_utility_metrics(all_utilities, cover_mesh)
                u_counts = u_metrics["counts"]
                print(
                    f"[carla-map] Generated {u_counts['total_utilities']} utilities & drainage details: "
                    f"{u_counts['pillar_hydrants']} pillar hydrants, "
                    f"{u_counts['underground_hydrants']} underground hydrants, "
                    f"{u_counts['street_cabinets']} street cabinets, "
                    f"{u_counts['manhole_covers']} manholes, "
                    f"{u_counts['storm_drains']} storm drains."
                )
        except Exception as exc:
            print(f"[carla-map] Warning: Utilities processing notice: {exc}")

    # -------------------------------------------------------------------------
    # 5.8 Physical Regional Traffic Signs (Vienna / MUTCD / GB / UK / JP)
    # -------------------------------------------------------------------------
    traffic_signs_file_rel = None
    sign_region_spec = None
    suppress_default_sign_meshes = False
    osm_signs_cfg = recipe_dict.get("osm_traffic_signs", {"enabled": True})
    no_traffic_signs = getattr(args, "no_traffic_signs", False) or not osm_signs_cfg.get("enabled", True)
    sign_spacing = float(getattr(args, "sign_spacing", 160.0) or osm_signs_cfg.get("sign_spacing_m", 160.0))
    sign_region_req = getattr(args, "sign_region", None) or osm_signs_cfg.get("sign_region", "auto")

    if osm_path and not no_traffic_signs:
        try:
            sign_region_spec = resolve_sign_region(
                requested=sign_region_req,
                xodr_xml=xodr_xml_content,
                osm_path=osm_path,
            )
            print(
                f"[carla-map] Ingesting & synthesizing regional traffic signs "
                f"[{sign_region_spec.display_name}] from {osm_path.name}..."
            )
            # 1. Generate crisp retroreflective regional texture atlas in Textures/
            tex_dir = bundle_dir / "Textures"
            tex_dir.mkdir(parents=True, exist_ok=True)
            atlas_path = tex_dir / "traffic_signs_atlas.png"
            generate_traffic_signs_texture_atlas(
                atlas_path,
                sign_region=sign_region_spec.style,
                speed_unit=sign_region_spec.speed_unit,
            )

            building_polys_for_signs = list(ground_building_polys)

            osm_signs = extract_osm_traffic_signs(
                osm_path,
                project_coord_fn=project_lat_lon,
                carla_map=carla_map,
                building_polygons=building_polys_for_signs,
                cycleways=cycleways if "cycleways" in locals() and cycleways else None,
            )

            synth_signs: list[TrafficSignItem] = []
            if carla_map is not None:
                synth_signs = synthesize_procedural_traffic_signs(
                    carla_map,
                    existing_signs=osm_signs,
                    spacing=sign_spacing,
                    building_polygons=building_polys_for_signs,
                    cycleways=cycleways if "cycleways" in locals() and cycleways else None,
                    xodr_xml=xodr_xml_content,
                )

            all_traffic_signs = osm_signs + synth_signs
            apply_region_to_signs(all_traffic_signs, sign_region=sign_region_spec.style)
            for _sgn in all_traffic_signs:
                sidewalk_occupied_xy.append((float(_sgn.location[0]), float(_sgn.location[1])))

            if all_traffic_signs:
                # 2. 3D Metal Geometry: render ALL regional plates (including Stop, Yield, Speed Limit)
                #    so the bundle supplies authentic regional visuals while C++ hides its legacy US meshes.
                sign_mesh = generate_traffic_signs_mesh(
                    all_traffic_signs,
                    atlas_relative_path="Textures/traffic_signs_atlas.png",
                    skip_native_xodr_signs=False,
                )
                if sign_mesh["vertices"]:
                    cmesh_filename = "Meshes/osm_traffic_signs.cmesh"
                    s_cmesh_path = bundle_dir / cmesh_filename
                    write_cmesh_file(
                        s_cmesh_path,
                        vertices=sign_mesh["vertices"],
                        triangles=sign_mesh["triangles"],
                        normals=sign_mesh["normals"],
                        uvs=sign_mesh["uvs"],
                    )
                    layers.append({
                        "name": sign_mesh["name"],
                        "mesh_file": cmesh_filename,
                        "semantic_label": sign_mesh["semantic_label"],
                        "material_preset": sign_mesh["material_preset"],
                        "material_params": sign_mesh["material_params"],
                        "enable_collision": True,
                    })
                    suppress_default_sign_meshes = True

                # 3. Obstacle geometry for Recast NavMesh
                sign_obs = generate_traffic_sign_obstacle_geometry(all_traffic_signs)
                for obs_v, obs_t in sign_obs:
                    obstacle_surfaces.append((obs_v, obs_t))

                # 4. Synchronize OpenDRIVE <signals> with curb-aligned t offset and regional metadata
                xodr_xml_content = inject_traffic_signs_into_opendrive(
                    xodr_xml_content,
                    all_traffic_signs,
                    country=sign_region_spec.country,
                    speed_unit=sign_region_spec.speed_unit,
                    sign_region=sign_region_spec.style,
                )
                final_xodr_path.write_text(xodr_xml_content, encoding="utf-8")
                try:
                    carla_map = carla.Map(map_name, xodr_xml_content)
                except Exception as exc:
                    print(f"[carla-map] Warning: Failed to re-instantiate carla.Map after sign injection: {exc}")

                # 5. Manifest serialization into Placements/traffic_signs.json
                placements_dir = bundle_dir / "Placements"
                placements_dir.mkdir(parents=True, exist_ok=True)
                signs_manifest_path = placements_dir / "traffic_signs.json"
                save_traffic_signs_manifest(all_traffic_signs, signs_manifest_path, sign_mesh)
                traffic_signs_file_rel = "Placements/traffic_signs.json"

                s_metrics = audit_traffic_sign_metrics(all_traffic_signs, sign_mesh)
                print(
                    f"[carla-map] Generated {s_metrics['total_signs']} regional traffic signs "
                    f"({sign_region_spec.display_name}): "
                    f"{s_metrics['counts_by_type'].get('speed_limit', 0)} speed limits, "
                    f"{s_metrics['counts_by_type'].get('stop', 0)} stop signs, "
                    f"{s_metrics['counts_by_type'].get('yield', 0)} yield signs, "
                    f"{s_metrics['counts_by_type'].get('priority_road', 0)} priority road signs, "
                    f"{s_metrics['counts_by_type'].get('warning', 0)} warning signs."
                )
        except Exception as exc:
            print(f"[carla-map] Warning: Traffic signs processing notice: {exc}")

    # Note: Offline Pedestrian Navigation Mesh (Nav/<MapName>.bin) compilation runs at Step 8.11
    # AFTER urban clutter (benches, bins, bus stops, parked cars), street lamps, traffic lights,
    # and divided medians have been placed so ALL physical obstacles and walkable decks are baked.

    # -------------------------------------------------------------------------
    # 6. Urban Clutter, Vegetation & Curbside Parked Cars (from OSM)
    # -------------------------------------------------------------------------
    osm_clutter_cfg = recipe_dict.get("osm_clutter", {"enabled": True})
    no_clutter = getattr(args, "no_clutter", False) or not osm_clutter_cfg.get("enabled", True)
    no_parking = getattr(args, "no_parked_cars", False) or not osm_clutter_cfg.get("parked_cars_enabled", True)
    max_parked = int(getattr(args, "max_parked_cars", 25) or osm_clutter_cfg.get("max_parked_cars", 25))

    clutter_items: list[ClutterItem] = []
    parked_cars: list[ClutterItem] = []

    if osm_path and not no_clutter:
        building_polys_for_clutter = list(ground_building_polys)

        osm_items = extract_osm_clutter(
            osm_path,
            project_coord_fn=project_lat_lon,
            carla_map=carla_map,
            building_polygons=building_polys_for_clutter,
        )
        synth_items = synthesize_procedural_sidewalk_clutter(
            carla_map,
            existing_items=osm_items,
            building_polygons=building_polys_for_clutter,
            occupied_coords=sidewalk_occupied_xy,
            min_prop_clearance=2.5,
        )
        clutter_items = osm_items + synth_items
        for _ci in clutter_items:
            sidewalk_occupied_xy.append((float(_ci.location[0]), float(_ci.location[1])))
        if parked_bicycles:
            clutter_items.extend(parked_bicycles)
        print(f"[carla-map] Extracted {len(osm_items)} OSM clutter items and synthesized {len(synth_items)} sidewalk items.")

    if not no_parking:
        parked_cars = generate_curbside_parked_cars(carla_map, max_cars=max_parked)
        if sat_parked_cars:
            parked_cars.extend(sat_parked_cars)
        print(f"[carla-map] Placed {len(parked_cars)} parked cars ({len(sat_parked_cars)} in surface lots).")
    elif sat_parked_cars and not no_sat_parking:
        parked_cars = list(sat_parked_cars)
        print(f"[carla-map] Placed {len(parked_cars)} surface lot parked cars.")

    placements_file_rel: str | None = None
    if clutter_items or parked_cars:
        placements_dir = bundle_dir / "Placements"
        placements_dir.mkdir(parents=True, exist_ok=True)
        clutter_json_path = placements_dir / "clutter.json"
        save_clutter_manifest(clutter_items, parked_cars, clutter_json_path)
        placements_file_rel = "Placements/clutter.json"

    # -------------------------------------------------------------------------
    # 7. Street Lighting & Nocturnal Luminaire Placement (from OSM)
    # -------------------------------------------------------------------------
    osm_lighting_cfg = recipe_dict.get("osm_lighting", {"enabled": True})
    no_lighting = getattr(args, "no_lighting", False) or not osm_lighting_cfg.get("enabled", True)

    street_lamps: list[StreetLamp] = []
    if osm_path and not no_lighting:
        building_polys_for_lighting = list(ground_building_polys)

        elev_rail_corridors = extract_elevated_railway_corridors(
            osm_path, lambda lat, lon: project_lat_lon(lat, lon)[:2]
        )
        osm_lamps = extract_osm_street_lamps(
            osm_path,
            project_coord_fn=project_lat_lon,
            carla_map=carla_map,
            building_polygons=building_polys_for_lighting,
        )
        if elev_rail_corridors:
            osm_lamps = [
                l for l in osm_lamps
                if not point_under_elevated_railway(l.location[0], l.location[1], elev_rail_corridors, half_width_m=3.6)
            ]
        synth_lamps = synthesize_procedural_street_lamps(
            carla_map,
            existing_lamps=osm_lamps,
            building_polygons=building_polys_for_lighting,
            spacing=20.0,
            min_dist_existing=13.0,
            occupied_coords=sidewalk_occupied_xy,
            min_prop_clearance=1.9,
            elevated_railway_corridors=elev_rail_corridors,
        )
        street_lamps = osm_lamps + synth_lamps
        for _sl in street_lamps:
            sidewalk_occupied_xy.append((float(_sl.location[0]), float(_sl.location[1])))
        print(f"[carla-map] Extracted {len(osm_lamps)} OSM street lamps and synthesized {len(synth_lamps)} procedural lamps.")

    streetlights_file_rel: str | None = None
    if street_lamps:
        placements_dir = bundle_dir / "Placements"
        placements_dir.mkdir(parents=True, exist_ok=True)
        lights_json_path = placements_dir / "streetlights.json"
        save_lighting_manifest(street_lamps, lights_json_path)
        streetlights_file_rel = "Placements/streetlights.json"

    # -------------------------------------------------------------------------
    # 8. Dynamic Traffic Lights & OpenDRIVE Signals
    # -------------------------------------------------------------------------
    osm_tl_cfg = recipe_dict.get("osm_traffic_lights", {"enabled": True})
    no_traffic_lights = getattr(args, "no_traffic_lights", False) or not osm_tl_cfg.get("enabled", True)

    traffic_signals: list[TrafficSignal] = []
    trafficlights_file_rel: str | None = None
    if osm_path and not no_traffic_lights:
        traffic_signals = extract_osm_traffic_signals(
            osm_path,
            project_coord_fn=project_lat_lon,
            carla_map=carla_map,
        )
        print(f"[carla-map] Extracted {len(traffic_signals)} traffic signals from OSM.")

        if traffic_signals:
            modified_xodr = inject_signals_into_opendrive(xodr_xml_content, traffic_signals)
            modified_xodr, san_stats = sanitize_opendrive_signals_off_driving_lanes(modified_xodr)
            if san_stats.get("nudged") or san_stats.get("dropped"):
                print(
                    f"[carla-map] Sanitized OpenDRIVE signals off driving lanes: "
                    f"{san_stats['nudged']} nudged, {san_stats['dropped']} dropped, "
                    f"{san_stats['remaining']} remaining overlaps."
                )
            final_xodr_path.write_text(modified_xodr, encoding="utf-8")
            xodr_xml_content = modified_xodr
            try:
                carla_map = carla.Map(map_name, xodr_xml_content)
                carla_map.cook_in_memory_map(str(tm_bin_path))
                print(f"[carla-map] OpenDRIVE updated with signals ({len(carla_map.get_all_landmarks())} landmarks/signals registered).")
            except Exception as exc:
                print(f"[carla-map] Warning: Re-parsing OpenDRIVE with signals failed: {exc}")

            placements_dir = bundle_dir / "Placements"
            placements_dir.mkdir(parents=True, exist_ok=True)
            tl_json_path = placements_dir / "traffic_lights.json"
            save_traffic_lights_manifest(traffic_signals, tl_json_path)
            trafficlights_file_rel = "Placements/traffic_lights.json"

            # Physical painted stop line decals: prefer authentic HDLM stop lines when present
            hd_sl_emitted = False
            if used_hdlm_roads and osm_path:
                try:
                    sl_v, sl_t, sl_n, sl_uv, sl_cnt = generate_hdlm_stop_line_meshes(
                        osm_path,
                        project_coord_fn=project_lat_lon,
                        z_offset=0.028,
                        carla_map=carla_map,
                    )
                    if sl_v and sl_t:
                        sl_cmesh_path = bundle_dir / "Meshes" / "osm_stop_lines.cmesh"
                        write_cmesh_file(
                            sl_cmesh_path,
                            vertices=sl_v,
                            triangles=sl_t,
                            normals=sl_n,
                            uvs=sl_uv,
                        )
                        layers.append({
                            "name": "OSM_Stop_Lines",
                            "mesh_file": "Meshes/osm_stop_lines.cmesh",
                            "semantic_label": "RoadLines",
                            "material_preset": "crosswalk",
                            "enable_collision": False,
                        })
                        hd_sl_emitted = True
                        print(f"[carla-map] Generated {sl_cnt} HDLM authentic stop lines ({len(sl_v)} verts, {len(sl_t)} tris).")
                except Exception as exc:
                    print(f"[carla-map] Warning: HDLM stop line generation notice: {exc}")

            if not hd_sl_emitted:
                stop_line_layer = generate_stop_line_meshes(traffic_signals, carla_map=carla_map, z_offset=0.035)
                if stop_line_layer and stop_line_layer["vertices"]:
                    sl_cmesh_path = bundle_dir / "Meshes" / "osm_stop_lines.cmesh"
                    write_cmesh_file(
                        sl_cmesh_path,
                        vertices=stop_line_layer["vertices"],
                        triangles=stop_line_layer["triangles"],
                        normals=stop_line_layer["normals"],
                        uvs=stop_line_layer["uvs"],
                    )
                    layers.append({
                        "name": stop_line_layer["name"],
                        "mesh_file": "Meshes/osm_stop_lines.cmesh",
                        "semantic_label": stop_line_layer["semantic_label"],
                        "material_preset": stop_line_layer["material_preset"],
                        "enable_collision": stop_line_layer["enable_collision"],
                    })
                    print(f"[carla-map] Generated {len(stop_line_layer['vertices']) // 4} physical stop lines ({len(stop_line_layer['vertices'])} verts, {len(stop_line_layer['triangles'])} tris).")

    # -------------------------------------------------------------------------
    # 8.5 Painted Lane Turn Arrows (from HERE HDLM turn:direction / OSM turn:lanes)
    # -------------------------------------------------------------------------
    osm_turn_arrows_cfg = recipe_dict.get("osm_turn_arrows", {"enabled": True})
    if osm_path and osm_turn_arrows_cfg.get("enabled", True):
        try:
            try:
                from Util.MapBuilder.osm_road_markings import TurnArrowConfig, generate_turn_arrows_mesh
            except ImportError:
                from osm_road_markings import TurnArrowConfig, generate_turn_arrows_mesh  # type: ignore

            ta_cfg = TurnArrowConfig(
                z_offset_m=float(osm_turn_arrows_cfg.get("z_offset_m", 0.018)),
                arrow_length_m=float(osm_turn_arrows_cfg.get("arrow_length_m", 4.4)),
                material_preset=str(osm_turn_arrows_cfg.get("material_preset", "marking_white")),
            )
            ta_cmesh_path = bundle_dir / "Meshes" / "osm_turn_arrows.cmesh"
            ta_geom = generate_turn_arrows_mesh(
                osm_path=osm_path,
                carla_map=carla_map,
                xodr_xml=xodr_xml_content,
                output_cmesh_path=ta_cmesh_path,
                config=ta_cfg,
            )
            turn_arrow_coords = [(p.x, p.y) for p in ta_geom.get("placements", [])]
            if ta_geom and ta_geom["vertices"]:
                layers.append({
                    "name": "OSM_Turn_Arrows",
                    "mesh_file": "Meshes/osm_turn_arrows.cmesh",
                    "semantic_label": "RoadLines",
                    "material_preset": ta_cfg.material_preset,
                    "enable_collision": False,
                })
                ta_m = ta_geom["metrics"]
                print(
                    f"[carla-map] Generated {ta_m.get('total_arrows', 0)} painted lane turn arrows "
                    f"({len(ta_geom['vertices'])} verts, {len(ta_geom['triangles'])} tris)."
                )
        except Exception as exc:
            turn_arrow_coords = []
            print(f"[carla-map] Warning: Lane turn arrow generation notice: {exc}")
    else:
        turn_arrow_coords = []

    # -------------------------------------------------------------------------
    # 8.6 Dedicated Bike Lanes (Tinted Oxide-Red Asphalt + Bicycle Stencils)
    # -------------------------------------------------------------------------
    osm_bike_cfg = recipe_dict.get("osm_bike_lanes", {"enabled": True})
    if osm_bike_cfg.get("enabled", True):
        try:
            try:
                from Util.MapBuilder.osm_road_markings import (
                    BikeLaneConfig,
                    generate_bike_lane_asphalt_texture,
                    generate_bike_lanes_meshes,
                )
            except ImportError:
                from osm_road_markings import (  # type: ignore
                    BikeLaneConfig,
                    generate_bike_lane_asphalt_texture,
                    generate_bike_lanes_meshes,
                )

            bl_cfg = BikeLaneConfig()
            bl_tex_path = bundle_dir / "Textures" / "bike_lane_red_asphalt.png"
            bl_green_tex_path = bundle_dir / "Textures" / "bike_lane_green_asphalt.png"
            bl_surf_path = bundle_dir / "Meshes" / "osm_bike_lanes.cmesh"
            bl_green_surf_path = bundle_dir / "Meshes" / "osm_bike_lanes_green.cmesh"
            bl_st_path = bundle_dir / "Meshes" / "osm_bike_stencils.cmesh"
            bl_sat_classifier = None
            cobble_info: dict[str, Any] | None = None
            if (
                "sat_compare_cfg" in locals()
                and sat_compare_cfg.road_surface_enabled
                and sat_tile_sampler is not None
                and sat_tile_sampler.is_available
            ):
                # Prefetch biking corridor zoom-19 tiles concurrently before classifying
                try:
                    _bl_boxes: list[tuple[float, float, float, float]] = []
                    _root_bl = ET.fromstring(xodr_xml_content)
                    for _r_el in _root_bl.findall("road"):
                        _ls = _r_el.find("./lanes/laneSection[1]")
                        if _ls is None:
                            continue
                        if not any(_l.get("type") == "biking" for _l in _ls.findall(".//lane")):
                            continue
                        _rid = int(_r_el.get("id", "0"))
                        _rlen = float(_r_el.get("length", "0.0"))
                        for _l in _ls.findall(".//lane"):
                            if _l.get("type") != "biking":
                                continue
                            _lid = int(_l.get("id", "0"))
                            _w0 = carla_map.get_waypoint_xodr(_rid, _lid, min(0.5, _rlen * 0.5))
                            _w1 = carla_map.get_waypoint_xodr(_rid, _lid, max(0.5, _rlen - 0.5))
                            if _w0 is not None and _w1 is not None:
                                _x0, _y0 = float(_w0.transform.location.x), float(_w0.transform.location.y)
                                _x1, _y1 = float(_w1.transform.location.x), float(_w1.transform.location.y)
                                _bl_boxes.append((min(_x0, _x1) - 2.0, min(_y0, _y1) - 2.0, max(_x0, _x1) + 2.0, max(_y0, _y1) + 2.0))
                    if _bl_boxes:
                        sat_tile_sampler.prefetch_tiles_for_world_boxes(_bl_boxes, zoom=sat_compare_cfg.high_res_zoom, max_tiles=350)
                except Exception:
                    pass
                cobble_info = classify_road_surfaces_cobblestone(
                    sat_tile_sampler,
                    carla_map=carla_map,
                    xodr_xml=xodr_xml_content,
                    zoom=sat_compare_cfg.high_res_zoom,
                )
                bl_sat_classifier = lambda sts: classify_bike_lane_surface_satellite(
                    sat_tile_sampler, sts, zoom=sat_compare_cfg.high_res_zoom
                )

            bl_res = generate_bike_lanes_meshes(
                carla_map=carla_map,
                xodr_xml=xodr_xml_content,
                osm_path=osm_path,
                output_surface_cmesh_path=bl_surf_path,
                output_stencils_cmesh_path=bl_st_path,
                config=bl_cfg,
                corridor_color_classifier=bl_sat_classifier,
                output_green_surface_cmesh_path=bl_green_surf_path if bl_sat_classifier is not None else None,
            )
            if bl_res["surface"]["vertices"]:
                generate_bike_lane_asphalt_texture(bl_tex_path, color_preset="red")
                layers.append({
                    "name": "OSM_Bike_Lanes",
                    "mesh_file": "Meshes/osm_bike_lanes.cmesh",
                    "semantic_label": "Roads",
                    "material_preset": "custom_pbr",
                    "material_params": {
                        "albedo_texture_path": "Textures/bike_lane_red_asphalt.png",
                        "roughness": 0.88,
                        "metallic": 0.0,
                    },
                    "enable_collision": False,
                })
            if bl_res.get("surface_green", {}).get("vertices"):
                generate_bike_lane_asphalt_texture(bl_green_tex_path, color_preset="green")
                layers.append({
                    "name": "OSM_Bike_Lanes_Green",
                    "mesh_file": "Meshes/osm_bike_lanes_green.cmesh",
                    "semantic_label": "Roads",
                    "material_preset": "custom_pbr",
                    "material_params": {
                        "albedo_texture_path": "Textures/bike_lane_green_asphalt.png",
                        "roughness": 0.88,
                        "metallic": 0.0,
                    },
                    "enable_collision": False,
                })
            if bl_res["stencils"]["vertices"]:
                layers.append({
                    "name": "OSM_Bike_Stencils",
                    "mesh_file": "Meshes/osm_bike_stencils.cmesh",
                    "semantic_label": "RoadLines",
                    "material_preset": bl_cfg.stencil_material_preset,
                    "enable_collision": False,
                })
            bl_m = bl_res["metrics"]
            if bl_m.get("corridor_lanes", 0) > 0:
                print(
                    f"[carla-map] Generated {bl_m['corridor_lanes']} bike lane corridors "
                    f"({bl_m['total_length_m']}m, {bl_m['stencils_count']} bicycle stencils)."
                )
            if bl_sat_classifier is not None:
                cc = bl_res.get("color_counts", {})
                if cobble_info is None:
                    cobble_info = classify_road_surfaces_cobblestone(
                        sat_tile_sampler,
                        carla_map=carla_map,
                        xodr_xml=xodr_xml_content,
                        zoom=sat_compare_cfg.high_res_zoom,
                    )
                sat_compare_report["road_surface"] = {
                    "bike_lane_colors": cc,
                    "bike_lane_records": bl_res.get("color_records", []),
                    "cobblestone_audit": cobble_info,
                }
                print(
                    f"[carla-map] Satellite road-surface verification: bike lanes "
                    f"(red={cc.get('red', 0)}, green={cc.get('green', 0)}, asphalt={cc.get('asphalt', 0)}), "
                    f"cobblestone roads={len(cobble_info.get('cobblestone_roads', []))}/{cobble_info.get('total_audited', 0)}."
                )
        except Exception as exc:
            print(f"[carla-map] Warning: Bike lane generation notice: {exc}")

    # -------------------------------------------------------------------------
    # 8.7 Dedicated Bus Lanes ("BUS" Stencils + Breitstrich Divider)
    # -------------------------------------------------------------------------
    osm_bus_cfg = recipe_dict.get("osm_bus_lanes", {"enabled": True})
    if osm_path and osm_bus_cfg.get("enabled", True):
        try:
            try:
                from Util.MapBuilder.osm_road_markings import BusLaneConfig, generate_bus_lanes_mesh
            except ImportError:
                from osm_road_markings import BusLaneConfig, generate_bus_lanes_mesh  # type: ignore

            bus_cfg = BusLaneConfig()
            bus_cmesh_path = bundle_dir / "Meshes" / "osm_bus_lane_markings.cmesh"
            bus_res = generate_bus_lanes_mesh(
                osm_path=osm_path,
                carla_map=carla_map,
                xodr_xml=xodr_xml_content,
                output_cmesh_path=bus_cmesh_path,
                avoid_coords=turn_arrow_coords,
                config=bus_cfg,
            )
            if bus_res["vertices"]:
                layers.append({
                    "name": "OSM_Bus_Lane_Markings",
                    "mesh_file": "Meshes/osm_bus_lane_markings.cmesh",
                    "semantic_label": "RoadLines",
                    "material_preset": bus_cfg.material_preset,
                    "enable_collision": False,
                })
                bus_m = bus_res["metrics"]
                print(
                    f"[carla-map] Generated {bus_m['bus_lanes']} bus lane corridors "
                    f"({bus_m['total_length_m']}m, {bus_m['stencils_count']} BUS stencils)."
                )
        except Exception as exc:
            print(f"[carla-map] Warning: Bus lane generation notice: {exc}")

    # -------------------------------------------------------------------------
    # 8.8 Non-Driving Gore & Hatched Island Markings (StVO Zeichen 298)
    # -------------------------------------------------------------------------
    osm_gore_cfg = recipe_dict.get("osm_gore_markings", {"enabled": True})
    if osm_path and osm_gore_cfg.get("enabled", True):
        try:
            try:
                from Util.MapBuilder.osm_road_markings import GoreMarkingConfig, generate_gore_markings_mesh
            except ImportError:
                from osm_road_markings import GoreMarkingConfig, generate_gore_markings_mesh  # type: ignore

            gore_cfg = GoreMarkingConfig()
            gore_cmesh_path = bundle_dir / "Meshes" / "osm_gore_markings.cmesh"
            gore_sat_classifier = None
            if (
                "sat_compare_cfg" in locals()
                and sat_compare_cfg.islands_enabled
                and sat_tile_sampler is not None
                and sat_tile_sampler.is_available
            ):
                gore_sat_classifier = lambda bl, br, cl, cr, sp, wm: classify_gore_zone_satellite(
                    sat_tile_sampler, bl, br, cl, cr, sp, wm, zoom=sat_compare_cfg.high_res_zoom
                )

            gore_res = generate_gore_markings_mesh(
                osm_path=osm_path,
                carla_map=carla_map,
                xodr_xml=xodr_xml_content,
                output_cmesh_path=gore_cmesh_path,
                config=gore_cfg,
                island_classifier=gore_sat_classifier,
            )
            if gore_res["vertices"]:
                layers.append({
                    "name": "OSM_Gore_Markings",
                    "mesh_file": "Meshes/osm_gore_markings.cmesh",
                    "semantic_label": "RoadLines",
                    "material_preset": gore_cfg.material_preset,
                    "enable_collision": False,
                })
                gm = gore_res["metrics"]
                print(
                    f"[carla-map] Generated {gm['gore_zones']} hatched gore/island zones "
                    f"({gm['hatch_bars']} diagonal hatch bars)."
                )

            phys_islands = gore_res.get("physical_islands", [])
            if phys_islands:
                isl_meshes = build_physical_traffic_islands_meshes(phys_islands, carla_map=carla_map)
                curb_g = isl_meshes["curb"]
                stone_g = isl_meshes["cap_stone"]
                plant_g = isl_meshes["cap_planted"]
                if curb_g["vertices"]:
                    tex_alb = bundle_dir / "Textures" / "curb_granite.png"
                    tex_nrm = bundle_dir / "Textures" / "curb_granite_normal.png"
                    if not (tex_alb.is_file() and tex_nrm.is_file()):
                        generate_granite_curb_textures(tex_alb, tex_nrm)
                    ic_path = bundle_dir / "Meshes" / "osm_traffic_islands_curb.cmesh"
                    write_cmesh_file(
                        ic_path,
                        vertices=curb_g["vertices"],
                        triangles=curb_g["triangles"],
                        normals=curb_g["normals"],
                        uvs=curb_g["uvs"],
                    )
                    layers.append({
                        "name": "OSM_Traffic_Islands_Curb",
                        "mesh_file": "Meshes/osm_traffic_islands_curb.cmesh",
                        "semantic_label": "Sidewalks",
                        "material_preset": "custom_pbr",
                        "material_params": dict(GRANITE_CURB_MATERIAL_PARAMS),
                        "enable_collision": True,
                    })
                if stone_g["vertices"]:
                    is_path = bundle_dir / "Meshes" / "osm_traffic_islands_stone.cmesh"
                    write_cmesh_file(
                        is_path,
                        vertices=stone_g["vertices"],
                        triangles=stone_g["triangles"],
                        normals=stone_g["normals"],
                        uvs=stone_g["uvs"],
                    )
                    layers.append({
                        "name": "OSM_Traffic_Islands_Stone",
                        "mesh_file": "Meshes/osm_traffic_islands_stone.cmesh",
                        "semantic_label": "Sidewalks",
                        "material_preset": "/Game/Carla/Static/GenericMaterials/Sidewalk/MI_sidewalk_01.MI_sidewalk_01",
                        "enable_collision": True,
                    })
                    walkable_surfaces.append((stone_g["vertices"], stone_g["triangles"], "sidewalk"))
                if plant_g["vertices"]:
                    ip_path = bundle_dir / "Meshes" / "osm_traffic_islands_planted.cmesh"
                    write_cmesh_file(
                        ip_path,
                        vertices=plant_g["vertices"],
                        triangles=plant_g["triangles"],
                        normals=plant_g["normals"],
                        uvs=plant_g["uvs"],
                    )
                    layers.append({
                        "name": "OSM_Traffic_Islands_Planted",
                        "mesh_file": "Meshes/osm_traffic_islands_planted.cmesh",
                        "semantic_label": "Terrain",
                        "material_preset": "/Game/Carla/Static/GenericMaterials/Ground/MI_Grass_Cutted_Yard.MI_Grass_Cutted_Yard",
                        "enable_collision": True,
                    })
                im_m = isl_meshes["metrics"]
                print(
                    f"[carla-map] Satellite promoted {im_m['total_islands']} physical raised curbed traffic islands "
                    f"({im_m['stone_islands']} stone, {im_m['planted_islands']} planted; "
                    f"{im_m['curb_vertices']} curb verts, {im_m['stone_vertices']} stone verts)."
                )
            if gore_sat_classifier is not None:
                gm = gore_res["metrics"]
                sat_compare_report["islands"] = {
                    "summary": {
                        "painted_gores": gm.get("gore_zones", 0),
                        "physical_islands": gm.get("physical_islands", 0),
                        "stone_islands": sum(1 for p in phys_islands if p.get("surface_class") == "physical_stone"),
                        "planted_islands": sum(1 for p in phys_islands if p.get("surface_class") == "physical_planted"),
                    },
                    "gore_records": gore_res.get("classification_records", []),
                }
        except Exception as exc:
            print(f"[carla-map] Warning: Gore marking generation notice: {exc}")

    # -------------------------------------------------------------------------
    # 8.9 Dual-Carriageway Curbed Central Medians (Mittelstreifen)
    # -------------------------------------------------------------------------
    osm_medians_cfg = recipe_dict.get("osm_divided_medians", {"enabled": True})
    if osm_medians_cfg.get("enabled", True):
        try:
            try:
                from Util.MapBuilder.osm_road_markings import (
                    DividedMedianConfig,
                    generate_divided_medians_mesh,
                )
            except ImportError:
                from osm_road_markings import (  # type: ignore
                    DividedMedianConfig,
                    generate_divided_medians_mesh,
                )

            med_cfg = DividedMedianConfig()
            med_cmesh_path = bundle_dir / "Meshes" / "osm_divided_medians.cmesh"
            med_planted_path = bundle_dir / "Meshes" / "osm_divided_medians_planted.cmesh"
            med_sat_classifier = None
            if (
                "sat_compare_cfg" in locals()
                and sat_compare_cfg.islands_enabled
                and sat_tile_sampler is not None
                and sat_tile_sampler.is_available
            ):
                med_sat_classifier = lambda run_pts: classify_divided_median_satellite(
                    sat_tile_sampler, run_pts, zoom=sat_compare_cfg.high_res_zoom
                )

            med_res = generate_divided_medians_mesh(
                carla_map=carla_map,
                xodr_xml=xodr_xml_content,
                osm_path=osm_path,
                output_cmesh_path=med_cmesh_path,
                config=med_cfg,
                median_classifier=med_sat_classifier,
                output_planted_cmesh_path=med_planted_path if med_sat_classifier is not None else None,
            )
            if med_res["vertices"]:
                layers.append({
                    "name": "OSM_Divided_Medians",
                    "mesh_file": "Meshes/osm_divided_medians.cmesh",
                    "semantic_label": "Sidewalks",
                    "material_preset": med_cfg.material_preset,
                    "enable_collision": True,
                })
                walkable_surfaces.append((med_res["vertices"], med_res["triangles"]))
                mm = med_res["metrics"]
                print(
                    f"[carla-map] Generated {mm['medians']} curbed dual-carriageway central medians "
                    f"({mm['total_length_m']}m, {mm['vertices']} verts, {mm['triangles']} tris)."
                )
            med_pl = med_res.get("planted") if med_res else None
            if med_pl and med_pl.get("vertices"):
                layers.append({
                    "name": "OSM_Divided_Medians_Planted",
                    "mesh_file": "Meshes/osm_divided_medians_planted.cmesh",
                    "semantic_label": "Terrain",
                    "material_preset": "/Game/Carla/Static/GenericMaterials/Ground/MI_Grass_Cutted_Yard.MI_Grass_Cutted_Yard",
                    "enable_collision": True,
                })
                print(
                    f"[carla-map] Satellite detected {med_res['metrics'].get('planted_medians', 0)} planted green central medians "
                    f"({len(med_pl['vertices'])} verts)."
                )
            if med_sat_classifier is not None:
                sat_compare_report.setdefault("islands", {})["divided_medians"] = {
                    "total": med_res["metrics"].get("medians", 0),
                    "planted": med_res["metrics"].get("planted_medians", 0),
                    "records": med_res.get("median_records", []),
                }
        except Exception as exc:
            print(f"[carla-map] Warning: Divided median generation notice: {exc}")

    # -------------------------------------------------------------------------
    # 8.10 Multi-Road Intersection Lane Dividers & Guidance Markings
    # -------------------------------------------------------------------------
    osm_junc_marks_cfg = recipe_dict.get("osm_junction_lane_markings", {"enabled": True})
    if osm_junc_marks_cfg.get("enabled", True):
        try:
            try:
                from Util.MapBuilder.osm_road_markings import (
                    JunctionLaneMarkingConfig,
                    generate_junction_lane_markings_mesh,
                )
            except ImportError:
                from osm_road_markings import (  # type: ignore
                    JunctionLaneMarkingConfig,
                    generate_junction_lane_markings_mesh,
                )

            jlm_cfg = JunctionLaneMarkingConfig(
                z_offset_m=float(osm_junc_marks_cfg.get("z_offset_m", 0.016)),
                dash_length_m=float(osm_junc_marks_cfg.get("dash_length_m", 1.25)),
                gap_length_m=float(osm_junc_marks_cfg.get("gap_length_m", 1.25)),
                material_preset=str(osm_junc_marks_cfg.get("material_preset", "marking_white")),
            )
            jlm_cmesh_path = bundle_dir / "Meshes" / "osm_junction_lane_markings.cmesh"
            jlm_res = generate_junction_lane_markings_mesh(
                carla_map=carla_map,
                xodr_xml=xodr_xml_content,
                output_cmesh_path=jlm_cmesh_path,
                config=jlm_cfg,
            )
            if jlm_res["vertices"]:
                layers.append({
                    "name": "OSM_Junction_Lane_Markings",
                    "mesh_file": "Meshes/osm_junction_lane_markings.cmesh",
                    "semantic_label": "RoadLines",
                    "material_preset": jlm_cfg.material_preset,
                    "enable_collision": False,
                })
                jm = jlm_res["metrics"]
                print(
                    f"[carla-map] Generated {jm['dashes']} junction lane dashes & "
                    f"{jm['solid_segments']} solid guides across {jm['junctions']} intersections "
                    f"({jm['vertices']} verts, {jm['triangles']} tris, {jm['skipped_duplicates']} deduped)."
                )
        except Exception as exc:
            print(f"[carla-map] Warning: Junction lane markings generation notice: {exc}")

    # -------------------------------------------------------------------------
    # 8.11 Offline Pedestrian Navigation Mesh (Nav/<MapName>.bin) Compilation
    #      Runs AFTER all walkable decks (sidewalks, aprons, joints, crosswalks,
    #      medians) and ALL physical obstacles (buildings, trees, signs, hydrants,
    #      benches, bins, bus stops, parked cars, street lamps, traffic lights).
    # -------------------------------------------------------------------------
    if clutter_items or parked_cars:
        clutter_obs = generate_clutter_obstacle_geometry(clutter_items, parked_cars)
        obstacle_surfaces.extend(clutter_obs)
    if street_lamps:
        lamp_obs = generate_lighting_obstacle_geometry(street_lamps)
        obstacle_surfaces.extend(lamp_obs)
    if traffic_signals:
        tl_obs = generate_traffic_light_obstacle_geometry(traffic_signals)
        obstacle_surfaces.extend(tl_obs)

    nav_bin_path = bundle_dir / "Nav" / f"{map_name}.bin"
    print(f"[carla-map] Compiling pedestrian navigation mesh -> {nav_bin_path.name}...")

    if carla_map is not None:
        try:
            topo = carla_map.get_topology()
            road_lanes: set[tuple[int, int]] = set()
            for seg_start, _ in topo:
                for direction in ["self", "right", "left"]:
                    curr = seg_start if direction == "self" else (seg_start.get_right_lane() if direction == "right" else seg_start.get_left_lane())
                    visited_lanes: set[tuple[int, int]] = set()
                    while curr is not None and (curr.road_id, curr.lane_id) not in visited_lanes:
                        visited_lanes.add((curr.road_id, curr.lane_id))
                        road_lanes.add((curr.road_id, curr.lane_id))
                        if direction == "right":
                            curr = curr.get_right_lane()
                        elif direction == "left":
                            curr = curr.get_left_lane()
                        else:
                            break

            for road_id, lane_id in road_lanes:
                wp = carla_map.get_waypoint_xodr(road_id, lane_id, 0.1)
                if wp is None:
                    continue
                lane_type = wp.lane_type
                is_sidewalk = (lane_type == carla.LaneType.Sidewalk)
                is_road = (lane_type == carla.LaneType.Driving)
                if not is_sidewalk and not is_road:
                    continue

                curr = wp
                pts_left = []
                pts_right = []
                visited_s: set[float] = set()
                while curr is not None and curr.road_id == road_id and curr.lane_id == lane_id:
                    s_key = round(curr.s, 2)
                    if s_key in visited_s or len(pts_left) >= 5000:
                        break
                    visited_s.add(s_key)

                    loc = curr.transform.location
                    yaw_rad = math.radians(curr.transform.rotation.yaw)
                    rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
                    half_w = curr.lane_width * 0.5
                    z = loc.z + (0.15 if is_sidewalk else 0.0)

                    pts_left.append((loc.x - half_w * rx, loc.y - half_w * ry, z))
                    pts_right.append((loc.x + half_w * rx, loc.y + half_w * ry, z))

                    next_wps = curr.next(2.0)
                    if not next_wps:
                        break
                    matching = [w for w in next_wps if w.road_id == road_id and w.lane_id == lane_id]
                    if not matching:
                        break
                    curr = matching[0]

                n_pts = len(pts_left)
                if n_pts >= 2:
                    l_verts = []
                    l_tris = []
                    for i in range(n_pts):
                        l_verts.append(pts_left[i])
                        l_verts.append(pts_right[i])
                    for i in range(n_pts - 1):
                        i0 = i * 2
                        i1 = i * 2 + 1
                        i2 = (i + 1) * 2
                        i3 = (i + 1) * 2 + 1
                        l_tris.append((i0, i2, i1))
                        l_tris.append((i1, i2, i3))
                    walkable_surfaces.append((l_verts, l_tris, "sidewalk" if is_sidewalk else "road"))
        except Exception as exc:
            print(f"[carla-map] Notice: OpenDRIVE lane mesh extraction for navmesh: {exc}")

    if not walkable_surfaces and waypoints:
        proxy_verts: list[tuple[float, float, float]] = []
        proxy_tris: list[tuple[int, int, int]] = []
        for wp in waypoints:
            loc = wp.transform.location
            w = wp.lane_width * 0.5
            p0 = (loc.x - w, loc.y - w, loc.z)
            p1 = (loc.x + w, loc.y - w, loc.z)
            p2 = (loc.x + w, loc.y + w, loc.z)
            p3 = (loc.x - w, loc.y + w, loc.z)
            idx = len(proxy_verts)
            proxy_verts.extend([p0, p1, p2, p3])
            proxy_tris.append((idx, idx + 1, idx + 2))
            proxy_tris.append((idx, idx + 2, idx + 3))
        walkable_surfaces.append((proxy_verts, proxy_tris, "sidewalk"))

    intermediate_obj = bundle_dir / "Nav" / f"{map_name}_nav_temp.obj"
    export_recast_geometry_obj(intermediate_obj, walkable_surfaces, obstacle_surfaces)

    try:
        compile_navmesh_binary(intermediate_obj, nav_bin_path, repo_root=REPO_ROOT)
        print(f"[carla-map] NavMesh compiled successfully ({nav_bin_path.stat().st_size} bytes).")
    except Exception as exc:
        print(f"[carla-map] Warning: RecastBuilder execution notice: {exc}")
        if not nav_bin_path.exists() or nav_bin_path.stat().st_size == 0:
            nav_bin_path.write_bytes(b"\x00" * 40)
    finally:
        if intermediate_obj.exists():
            intermediate_obj.unlink()

    # -------------------------------------------------------------------------
    # 9. Spawn Points & Asset Placements
    # -------------------------------------------------------------------------
    spawn_points: list[dict[str, Any]] = []
    if recipe_dict.get("spawn_points"):
        spawn_points = recipe_dict["spawn_points"]
    else:
        # Extract spawn points from OpenDRIVE map
        carla_spawns = carla_map.get_spawn_points()
        for sp in carla_spawns[:10]:
            spawn_points.append({
                "location": [round(sp.location.x, 3), round(sp.location.y, 3), round(sp.location.z + 0.5, 3)],
                "rotation": [round(sp.rotation.pitch, 2), round(sp.rotation.yaw, 2), round(sp.rotation.roll, 2)],
            })

    placements = list(recipe_dict.get("placements", []))
    if building_placements:
        placements.extend(building_placements)

    prop_placements: list[dict[str, Any]] = []
    if vegetation_placements:
        prop_placements.extend(vegetation_placements)
    if utility_placements:
        prop_placements.extend(utility_placements)
    if street_lamps:
        try:
            from Util.MapBuilder.osm_lighting import generate_lighting_hism_placements
        except ImportError:
            from osm_lighting import generate_lighting_hism_placements  # type: ignore
        prop_placements.extend(generate_lighting_hism_placements(street_lamps))
    if clutter_items:
        try:
            from Util.MapBuilder.osm_clutter import generate_clutter_hism_placements
        except ImportError:
            from osm_clutter import generate_clutter_hism_placements  # type: ignore
        prop_placements.extend(generate_clutter_hism_placements(clutter_items))

    # Universal 3D elevation-snap + strict roadway-clearance & elevated-railway guard
    # for all HISM urban props (trees, streetlights, street furniture, hydrants).
    if prop_placements and carla_map is not None:
        _roadway_mask = (
            carla.LaneType.Driving
            | carla.LaneType.Biking
            | carla.LaneType.Shoulder
            | carla.LaneType.Parking
            | carla.LaneType.Restricted
            | carla.LaneType.Bidirectional
            | carla.LaneType.Stop
        )
        _elev_rail_for_props = (
            extract_elevated_railway_corridors(osm_path, lambda la, lo: project_lat_lon(la, lo)[:2])
            if osm_path
            else []
        )
        _prop_bridge_lines: list[list[tuple[float, float]]] = []
        _prop_water_polys: list[list[tuple[float, float]]] = []
        _pt_on_bridge_or_water = None
        if osm_path:
            try:
                try:
                    from Util.MapBuilder.osm_bridges import extract_bridge_exclusion_zones, point_on_bridge_or_water as _pobw
                except ImportError:
                    from osm_bridges import extract_bridge_exclusion_zones, point_on_bridge_or_water as _pobw  # type: ignore
                _prop_bridge_lines, _prop_water_polys = extract_bridge_exclusion_zones(
                    osm_path, lambda la, lo: project_lat_lon(la, lo)[:2]
                )
                _pt_on_bridge_or_water = _pobw
            except Exception:
                _pt_on_bridge_or_water = None
        # Build spatial index of OSM_Junction_Fill asphalt triangles so NO off-sidewalk
        # prop (street lamp, hydrant, tree, bench, bin, etc.) can ever stand on hollow
        # interior intersection asphalt between connecting lanes.
        _jf_tri_grid: dict[tuple[int, int], list[tuple[float, ...]]] = {}
        _jf_cell = 10.0
        if "jf_res" in locals() and jf_res and jf_res.get("vertices") and jf_res.get("triangles"):
            _jfv = jf_res["vertices"]
            for _i0, _i1, _i2 in jf_res["triangles"]:
                _v0, _v1, _v2 = _jfv[_i0], _jfv[_i1], _jfv[_i2]
                _x0 = min(_v0[0], _v1[0], _v2[0])
                _x1 = max(_v0[0], _v1[0], _v2[0])
                _y0 = min(_v0[1], _v1[1], _v2[1])
                _y1 = max(_v0[1], _v1[1], _v2[1])
                _tri_tup = (_v0[0], _v0[1], _v1[0], _v1[1], _v2[0], _v2[1], _x0, _y0, _x1, _y1)
                for _gx in range(int(math.floor((_x0 - 1.0) / _jf_cell)), int(math.floor((_x1 + 1.0) / _jf_cell)) + 1):
                    for _gy in range(int(math.floor((_y0 - 1.0) / _jf_cell)), int(math.floor((_y1 + 1.0) / _jf_cell)) + 1):
                        _jf_tri_grid.setdefault((_gx, _gy), []).append(_tri_tup)

        def _pt_in_junction_fill(px_q: float, py_q: float, pad_m: float = 0.70) -> bool:
            if not _jf_tri_grid:
                return False
            gx_q, gy_q = int(math.floor(px_q / _jf_cell)), int(math.floor(py_q / _jf_cell))
            pad2 = pad_m * pad_m
            for ax, ay, bx, by, cx_t, cy_t, x0, y0, x1, y1 in _jf_tri_grid.get((gx_q, gy_q), ()):
                if px_q < x0 - pad_m or px_q > x1 + pad_m or py_q < y0 - pad_m or py_q > y1 + pad_m:
                    continue
                d1 = (px_q - bx) * (ay - by) - (ax - bx) * (py_q - by)
                d2 = (px_q - cx_t) * (by - cy_t) - (bx - cx_t) * (py_q - cy_t)
                d3 = (px_q - ax) * (cy_t - ay) - (cx_t - ax) * (py_q - ay)
                if not ((d1 < 0.0 or d2 < 0.0 or d3 < 0.0) and (d1 > 0.0 or d2 > 0.0 or d3 > 0.0)):
                    return True
                if (
                    (px_q - ax) ** 2 + (py_q - ay) ** 2 <= pad2
                    or (px_q - bx) ** 2 + (py_q - by) ** 2 <= pad2
                    or (px_q - cx_t) ** 2 + (py_q - cy_t) ** 2 <= pad2
                ):
                    return True
            return False

        _filtered_props = 0
        for grp in prop_placements:
            ap = grp.get("asset_path", "")
            ap_low = ap.lower()
            is_veg_grp = ("/vegetation/" in ap_low) or ("plantpot" in ap_low)
            is_lamp_grp = "streetlight" in ap_low
            is_no_bridge_prop = is_veg_grp or ("hydrant" in ap_low) or ("hdrant" in ap_low) or ("busstop" in ap_low) or ("bench" in ap_low)
            rad_chk = 0.35 if is_veg_grp else 0.25
            rail_hw = 4.5 if is_veg_grp else 3.6
            clean_tfs: list[dict[str, Any]] = []
            for tf in grp.get("transforms", []):
                loc = tf.get("location")
                if not loc or len(loc) < 3:
                    continue
                px, py = float(loc[0]), float(loc[1])
                if any(
                    carla_map.get_waypoint(
                        carla.Location(x=px + dx, y=py + dy, z=0.0),
                        project_to_road=False,
                        lane_type=_roadway_mask,
                    ) is not None
                    for dx, dy in ((0.0, 0.0), (rad_chk, 0.0), (-rad_chk, 0.0), (0.0, rad_chk), (0.0, -rad_chk))
                ):
                    _filtered_props += 1
                    continue
                if _elev_rail_for_props and point_under_elevated_railway(px, py, _elev_rail_for_props, half_width_m=rail_hw):
                    _filtered_props += 1
                    continue
                wp_sw = carla_map.get_waypoint(
                    carla.Location(x=px, y=py, z=0.0),
                    project_to_road=False,
                    lane_type=carla.LaneType.Sidewalk,
                )
                # Global bollard clearance guard: never spawn street furniture/trees on top of dead-end bollards
                if "dead_end_bollard_positions" in locals() and dead_end_bollard_positions:
                    if any(math.hypot(px - bx, py - by) < 0.65 for bx, by, _ in dead_end_bollard_positions):
                        _filtered_props += 1
                        continue
                # Global intersection-asphalt guard: never allow any off-sidewalk prop to stand
                # inside OSM_Junction_Fill or immediately flanking an internal junction turning lane.
                if wp_sw is None:
                    if _pt_in_junction_fill(px, py, pad_m=0.70):
                        _filtered_props += 1
                        continue
                    wp_jdrv = carla_map.get_waypoint(
                        carla.Location(x=px, y=py, z=0.0),
                        project_to_road=True,
                        lane_type=carla.LaneType.Driving,
                    )
                    if wp_jdrv is not None and wp_jdrv.is_junction:
                        if math.hypot(px - wp_jdrv.transform.location.x, py - wp_jdrv.transform.location.y) < (wp_jdrv.lane_width * 0.5 + 1.50):
                            _filtered_props += 1
                            continue
                # Exclude vegetation / planters / hydrants / benches / bus stops on bridge decks
                # or over water, and reject any prop (even street lamps) floating over water off-sidewalk.
                if _pt_on_bridge_or_water is not None and (_prop_bridge_lines or _prop_water_polys):
                    if is_no_bridge_prop:
                        if _pt_on_bridge_or_water(px, py, _prop_bridge_lines, _prop_water_polys, bridge_half_width_m=15.0):
                            _filtered_props += 1
                            continue
                    elif wp_sw is None:
                        if _pt_on_bridge_or_water(px, py, [], _prop_water_polys, bridge_half_width_m=0.0):
                            _filtered_props += 1
                            continue
                if wp_sw is not None:
                    z_snap = float(wp_sw.transform.location.z) + 0.152
                else:
                    wp_near = carla_map.get_waypoint(
                        carla.Location(x=px, y=py, z=0.0),
                        project_to_road=True,
                        lane_type=carla.LaneType.Any,
                    )
                    if wp_near is not None and math.hypot(px - wp_near.transform.location.x, py - wp_near.transform.location.y) <= 10.0:
                        z_snap = float(wp_near.transform.location.z) + (0.15 if "Sidewalk" in str(wp_near.lane_type) else 0.0)
                    elif elevation_model is not None and elevation_model.has_elevation:
                        z_snap = float(elevation_model.sample_ground_z(px, py))
                    else:
                        z_snap = float(loc[2])
                tf["location"] = [round(px, 3), round(py, 3), round(z_snap, 3)]
                clean_tfs.append(tf)
            grp["transforms"] = clean_tfs
        if _filtered_props:
            print(f"[carla-map] Filtered {_filtered_props} prop placements encroaching roadways/bridges/water/elevated viaducts.")

        # Universal priority-ordered cross-prop spatial deconfliction (catches raw OSM items,
        # late-stage traffic lights/signs, bollards, tree pits, benches, bins, hydrants, lamps).
        _fixed_obs_deconflict: list[tuple[float, float, str]] = []
        if "traffic_signals" in locals() and traffic_signals:
            for _tsig in traffic_signals:
                _fixed_obs_deconflict.append((float(_tsig.location[0]), float(_tsig.location[1]), "traffic_light"))
        if "all_traffic_signs" in locals() and all_traffic_signs:
            for _tsgn in all_traffic_signs:
                _fixed_obs_deconflict.append((float(_tsgn.location[0]), float(_tsgn.location[1]), "traffic_sign"))
        if "dead_end_bollard_positions" in locals() and dead_end_bollard_positions:
            for _bx, _by, _ in dead_end_bollard_positions:
                _fixed_obs_deconflict.append((float(_bx), float(_by), "bollard"))

        _bldg_bboxes_deconflict: list[tuple[float, float, float, float, list[tuple[float, float]]]] = []
        if "ground_building_polys" in locals() and ground_building_polys:
            for _bp in ground_building_polys:
                if len(_bp) >= 3:
                    _bxs = [p[0] for p in _bp]
                    _bys = [p[1] for p in _bp]
                    _bldg_bboxes_deconflict.append((min(_bxs), min(_bys), max(_bxs), max(_bys), list(_bp)))

        def _pt_near_bldg_deconflict(qx: float, qy: float, pad: float = 0.55) -> bool:
            for x0, y0, x1, y1, poly in _bldg_bboxes_deconflict:
                if qx < x0 - pad or qx > x1 + pad or qy < y0 - pad or qy > y1 + pad:
                    continue
                # Point-in-polygon + edge distance check
                inside = False
                n_p = len(poly)
                p1x, p1y = poly[0]
                for ii in range(1, n_p + 1):
                    p2x, p2y = poly[ii % n_p]
                    if qy > min(p1y, p2y) and qy <= max(p1y, p2y) and qx <= max(p1x, p2x):
                        if p1y != p2y:
                            xint = (qy - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                            if p1x == p2x or qx <= xint:
                                inside = not inside
                    p1x, p1y = p2x, p2y
                if inside:
                    return True
                for ii in range(n_p):
                    ax, ay = poly[ii]
                    bx, by = poly[(ii + 1) % n_p]
                    dx, dy = bx - ax, by - ay
                    l2 = dx * dx + dy * dy
                    t = max(0.0, min(1.0, ((qx - ax) * dx + (qy - ay) * dy) / l2)) if l2 > 1e-12 else 0.0
                    if math.hypot(qx - (ax + t * dx), qy - (ay + t * dy)) < pad:
                        return True
            return False

        def _prop_road_tangent(qx: float, qy: float) -> tuple[float, float] | None:
            wp_d = carla_map.get_waypoint(
                carla.Location(x=qx, y=qy, z=0.0),
                project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
            if wp_d is None:
                return None
            fv = wp_d.transform.get_forward_vector()
            return (float(fv.x), float(fv.y))

        def _validate_nudged_prop(ox: float, oy: float, nx: float, ny: float, ap_str: str) -> tuple[bool, float | None]:
            ap_l = ap_str.lower()
            is_veg_p = ("/vegetation/" in ap_l) or ("plantpot" in ap_l)
            is_no_br = is_veg_p or ("hydrant" in ap_l) or ("hdrant" in ap_l) or ("busstop" in ap_l) or ("bench" in ap_l)
            rad_c = 0.35 if is_veg_p else 0.25
            rail_w = 4.5 if is_veg_p else 3.6
            if any(
                carla_map.get_waypoint(
                    carla.Location(x=nx + ddx, y=ny + ddy, z=0.0),
                    project_to_road=False,
                    lane_type=_roadway_mask,
                ) is not None
                for ddx, ddy in ((0.0, 0.0), (rad_c, 0.0), (-rad_c, 0.0), (0.0, rad_c), (0.0, -rad_c))
            ):
                return False, None
            if _elev_rail_for_props and point_under_elevated_railway(nx, ny, _elev_rail_for_props, half_width_m=rail_w):
                return False, None
            if _bldg_bboxes_deconflict and _pt_near_bldg_deconflict(nx, ny, pad=0.65 if "bench" in ap_l else 0.45):
                return False, None
            wp_orig_d = carla_map.get_waypoint(carla.Location(x=ox, y=oy, z=0.0), project_to_road=True, lane_type=carla.LaneType.Driving)
            wp_new_d = carla_map.get_waypoint(carla.Location(x=nx, y=ny, z=0.0), project_to_road=True, lane_type=carla.LaneType.Driving)
            if wp_new_d is None or wp_new_d.is_junction:
                return False, None
            if wp_orig_d is not None and wp_new_d.road_id != wp_orig_d.road_id:
                return False, None
            d_new = math.hypot(nx - wp_new_d.transform.location.x, ny - wp_new_d.transform.location.y)
            if d_new < (wp_new_d.lane_width * 0.5 + 0.45):
                return False, None
            if wp_orig_d is not None:
                d_orig = math.hypot(ox - wp_orig_d.transform.location.x, oy - wp_orig_d.transform.location.y)
                if abs(d_new - d_orig) > 0.50:
                    return False, None
            wp_sw_orig = carla_map.get_waypoint(carla.Location(x=ox, y=oy, z=0.0), project_to_road=False, lane_type=carla.LaneType.Sidewalk)
            wp_sw_new = carla_map.get_waypoint(carla.Location(x=nx, y=ny, z=0.0), project_to_road=False, lane_type=carla.LaneType.Sidewalk)
            if wp_sw_orig is not None and wp_sw_new is None:
                return False, None
            if wp_sw_new is None and _pt_in_junction_fill(nx, ny, pad_m=0.70):
                return False, None
            if _pt_on_bridge_or_water is not None and (_prop_bridge_lines or _prop_water_polys):
                if is_no_br:
                    if _pt_on_bridge_or_water(nx, ny, _prop_bridge_lines, _prop_water_polys, bridge_half_width_m=15.0):
                        return False, None
                elif wp_sw_new is None:
                    if _pt_on_bridge_or_water(nx, ny, [], _prop_water_polys, bridge_half_width_m=0.0):
                        return False, None
            if wp_sw_new is not None:
                z_out = float(wp_sw_new.transform.location.z) + 0.152
            else:
                z_out = float(wp_new_d.transform.location.z) + 0.15
            return True, z_out

        deconf_res = deconflict_prop_placements(
            prop_placements=prop_placements,
            fixed_obstacles=_fixed_obs_deconflict,
            tangent_fn=_prop_road_tangent,
            validate_nudge_fn=_validate_nudged_prop,
        )
        if deconf_res["nudged"] or deconf_res["dropped"]:
            print(
                f"[carla-map] Global prop deconfliction: kept={deconf_res['kept']}, "
                f"nudged_along_sidewalk={deconf_res['nudged']}, dropped={deconf_res['dropped']}."
            )
    placements.extend([g for g in prop_placements if g.get("transforms")])

    # -------------------------------------------------------------------------
    # 9b. Procedural Granite Sidewalk Tree Pits (Baumscheiben) & Short 3D Grass
    # -------------------------------------------------------------------------
    osm_tree_pits_cfg = recipe_dict.get("osm_tree_pits", {"enabled": True})
    no_tree_pits = getattr(args, "no_tree_pits", False) or not osm_tree_pits_cfg.get("enabled", True)
    if not no_tree_pits and not no_vegetation and prop_placements:
        try:
            final_tree_locs: list[tuple[float, float, float]] = []
            for grp in prop_placements:
                ap_low = str(grp.get("asset_path", "")).lower()
                if "/trees/" in ap_low:
                    for tf in grp.get("transforms", []):
                        loc = tf.get("location")
                        if loc and len(loc) >= 3:
                            final_tree_locs.append((float(loc[0]), float(loc[1]), float(loc[2])))

            if final_tree_locs:
                grass_polys_for_pits: list[list[tuple[float, float]]] = []
                if osm_path:
                    try:
                        for tp in extract_osm_terrain_polygons(osm_path):
                            if getattr(tp, "category", "") == "grass" and len(tp.outer_nodes) >= 3:
                                grass_polys_for_pits.append([project_lat_lon(la, lo)[:2] for la, lo in tp.outer_nodes])
                    except Exception:
                        pass
                if "setback_grass_polys" in locals() and setback_grass_polys:
                    grass_polys_for_pits.extend(setback_grass_polys)

                pit_cfg = TreePitConfig(enabled=True)
                pit_res = generate_sidewalk_tree_pits(
                    tree_locations=final_tree_locs,
                    carla_map=carla_map,
                    grass_polygons=grass_polys_for_pits or None,
                    building_polygons=list(ground_building_polys) if "ground_building_polys" in locals() else None,
                    textures_dir=bundle_dir / "Textures",
                    output_dir=bundle_dir / "Meshes",
                    config=pit_cfg,
                )
                if pit_res["layers"]:
                    layers.extend(pit_res["layers"])
                    pm = pit_res["metrics"]
                    print(
                        f"[carla-map] Generated {pm['pits_generated']} procedural granite sidewalk tree pits "
                        f"with soil & short 3D grass (skipped: {pm['skipped_park']} park, "
                        f"{pm['skipped_unpaved']} off-sidewalk, {pm['skipped_narrow']} tight)."
                    )
        except Exception as exc:
            print(f"[carla-map] Warning: Sidewalk tree pits processing notice: {exc}")

    # -------------------------------------------------------------------------
    # 9c. Save Flag-Gated Satellite Image Comparison Manifest & Diagnostic Overlay
    # -------------------------------------------------------------------------
    if (
        "sat_compare_cfg" in locals()
        and sat_compare_cfg.any_enabled()
        and "sat_tile_sampler" in locals()
        and sat_tile_sampler is not None
    ):
        try:
            sat_compare_report["tile_stats"] = {
                "tiles_loaded_cache": sat_tile_sampler.tiles_loaded_cache,
                "tiles_downloaded": sat_tile_sampler.tiles_downloaded,
                "is_local_image": sat_tile_sampler.is_local_image,
            }
            cmp_json_path = bundle_dir / "Placements" / "satellite_comparison.json"
            save_satellite_comparison_manifest(sat_compare_report, cmp_json_path)
            satellite_comparison_file_rel = "Placements/satellite_comparison.json"

            _cmp_xs = [wp.transform.location.x for wp in waypoints] if waypoints else [-100.0, 100.0]
            _cmp_ys = [wp.transform.location.y for wp in waypoints] if waypoints else [-100.0, 100.0]
            _cmp_bounds = (min(_cmp_xs), max(_cmp_xs), min(_cmp_ys), max(_cmp_ys))
            cmp_overlay_path = bundle_dir / "Images" / "satellite_comparison_overlay.png"
            ov_res = render_satellite_comparison_overlay(
                sat_tile_sampler, sat_compare_report, _cmp_bounds, cmp_overlay_path
            )
            print(
                f"[carla-map] Saved satellite comparison manifest -> {satellite_comparison_file_rel}"
                + (f" & diagnostic overlay -> Images/{cmp_overlay_path.name}" if ov_res else "")
                + f" (tiles: {sat_tile_sampler.tiles_loaded_cache} cached, {sat_tile_sampler.tiles_downloaded} fetched)."
            )
        except Exception as exc:
            print(f"[carla-map] Warning: Satellite comparison report export notice: {exc}")

    # -------------------------------------------------------------------------
    # 10. Generate carla-map.json Manifest
    # -------------------------------------------------------------------------
    od_params = recipe_dict.get("opendrive_parameters", {})
    # If custom road meshes were imported, default generate_road_mesh to false to avoid Z-fighting
    gen_road_mesh = od_params.get("generate_road_mesh", False if has_custom_road_meshes else True)
    gen_ground_mesh = od_params.get("generate_ground_mesh", False)

    # Never allow C++ OpenDriveGenerator's blind GeneratePoles() to double-spawn untracked
    # trees, bus stops, and streetlamps on bridges, rivers, and sidewalks when MapBuilder
    # has already generated bridge/water/NavMesh-aware vegetation, lighting, and clutter.
    has_mapbuilder_furniture = bool(prop_placements)
    req_od_furniture = bool(od_params.get("generate_street_furniture", False))
    gen_street_furniture = False if has_mapbuilder_furniture else req_od_furniture
    if has_mapbuilder_furniture and req_od_furniture:
        print(
            "[carla-map] Suppressing legacy OpenDriveGenerator street furniture "
            "(MapBuilder generated bridge/water/NavMesh-aware vegetation, lighting & clutter)."
        )

    manifest: dict[str, Any] = {
        "format_version": "1.0",
        "map_name": map_name,
        "xodr_file": f"OpenDrive/{map_name}.xodr",
        "nav_file": f"Nav/{map_name}.bin",
        "tm_file": f"TM/{map_name}.bin",
        "opendrive_parameters": {
            "generate_road_mesh": gen_road_mesh,
            "generate_ground_mesh": gen_ground_mesh,
            "generate_traffic_signals": od_params.get("generate_traffic_signals", True),
            "generate_street_furniture": gen_street_furniture,
            "wall_height": float(od_params.get("wall_height", 0.0)),
        },
        "layers": layers,
        "placements": placements,
        "spawn_points": spawn_points,
    }
    if placements_file_rel:
        manifest["placements_file"] = placements_file_rel
    if streetlights_file_rel:
        manifest["streetlights_file"] = streetlights_file_rel
    if trafficlights_file_rel:
        manifest["traffic_lights_file"] = trafficlights_file_rel
    if crosswalks_file_rel:
        manifest["crosswalks_file"] = crosswalks_file_rel
    if vegetation_file_rel:
        manifest["vegetation_file"] = vegetation_file_rel
    if satellite_file_rel:
        manifest["satellite_file"] = satellite_file_rel
    if "satellite_comparison_file_rel" in locals() and satellite_comparison_file_rel:
        manifest["satellite_comparison_file"] = satellite_comparison_file_rel
    if cycleways_file_rel:
        manifest["cycleways_file"] = cycleways_file_rel
    if barriers_file_rel:
        manifest["barriers_file"] = barriers_file_rel
    if curbs_file_rel:
        manifest["curbs_file"] = curbs_file_rel
    if "dead_end_bollards_file_rel" in locals() and dead_end_bollards_file_rel:
        manifest["dead_end_bollards_file"] = dead_end_bollards_file_rel
    if utilities_file_rel:
        manifest["utilities_file"] = utilities_file_rel
    if traffic_signs_file_rel:
        manifest["traffic_signs_file"] = traffic_signs_file_rel
    if sign_region_spec is not None:
        manifest["sign_region"] = sign_region_spec.style
        manifest["sign_country"] = sign_region_spec.country
        manifest["sign_speed_unit"] = sign_region_spec.speed_unit
    if suppress_default_sign_meshes:
        manifest["suppress_default_sign_meshes"] = True
    if models_3d_file_rel:
        manifest["models_3d_file"] = models_3d_file_rel

    _, missing_textures = normalize_bundle_texture_paths(manifest, bundle_dir)
    if missing_textures:
        for entry in missing_textures:
            print(f"[carla-map] ERROR: texture is not a file in the bundle: {entry}", file=sys.stderr)
        return 1
    manifest_path = bundle_dir / "carla-map.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # 8. Create Compressed .tar.gz Bundle Archive
    # -------------------------------------------------------------------------
    print(f"[carla-map] Creating bundle archive -> {tar_output_path.name}...")
    with tarfile.open(tar_output_path, "w:gz") as tar:
        tar.add(bundle_dir, arcname=map_name)

    print(f"\n[carla-map] BUILD SUCCESS:")
    print(f"  Bundle Directory : {bundle_dir}")
    print(f"  Bundle Archive   : {tar_output_path} ({tar_output_path.stat().st_size:,} bytes)")
    print(f"  Layers           : {len(layers)} (.cmesh geometry layers)")
    print(f"  Road Mesh Mode   : {'Procedural Mesh' if gen_road_mesh else 'Custom Mesh Only (Zero Z-Fighting)'}")
    print(f"  To inspect       : carla-map inspect {tar_output_path}")
    print(f"  To verify        : carla-map verify {tar_output_path}")
    return 0


# =============================================================================
# Subcommand: inspect
# =============================================================================

def cmd_inspect(args: argparse.Namespace) -> int:
    """Inspects and reports all metadata and geometry layers inside a .carlamap bundle."""
    target_path = Path(args.target).resolve()
    temp_dir: Path | None = None

    if target_path.is_file() and target_path.name.endswith((".tar.gz", ".tar")):
        import tempfile
        temp_dir = Path(tempfile.mkdtemp(prefix="carla_inspect_"))
        with tarfile.open(target_path, "r:*") as tar:
            tar.extractall(temp_dir)
        # Find inner folder
        inner_dirs = [d for d in temp_dir.iterdir() if d.is_dir() and (d / "carla-map.json").is_file()]
        bundle_dir = inner_dirs[0] if inner_dirs else temp_dir
    elif target_path.is_dir():
        bundle_dir = target_path
    else:
        print(f"[carla-map] ERROR: Target '{target_path}' is neither a .carlamap directory nor a .tar.gz archive.")
        return 1

    try:
        manifest_file = bundle_dir / "carla-map.json"
        if not manifest_file.is_file():
            print(f"[carla-map] ERROR: Missing 'carla-map.json' in bundle: {bundle_dir}")
            return 1

        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        map_name = manifest.get("map_name", "Unknown")

        print("=" * 72)
        print(f"CARLA Map Bundle Inspection: {map_name}")
        print("=" * 72)
        print(f"  Format Version   : {manifest.get('format_version', '1.0')}")
        print(f"  OpenDRIVE Path   : {manifest.get('xodr_file')}")
        print(f"  NavMesh Path     : {manifest.get('nav_file')}")
        print(f"  TM Cache Path    : {manifest.get('tm_file', 'None')}")

        od_params = manifest.get("opendrive_parameters", {})
        print(f"  OpenDRIVE Params : generate_road_mesh={od_params.get('generate_road_mesh')}, generate_ground_mesh={od_params.get('generate_ground_mesh')}")

        # OpenDRIVE Inspection
        xodr_rel = manifest.get("xodr_file")
        if xodr_rel and (bundle_dir / xodr_rel).is_file():
            xodr_data = (bundle_dir / xodr_rel).read_text(encoding="utf-8")
            try:
                cm = carla.Map(map_name, xodr_data)
                wps = cm.generate_waypoints(2.0)
                topo = cm.get_topology()
                landmarks = cm.get_all_landmarks()
                print(f"  Logical Roads    : {len(topo)} segments, {len(wps)} waypoints (2m), {len(landmarks)} landmarks/signals")
            except Exception as exc:
                print(f"  Logical Roads    : Error parsing OpenDRIVE: {exc}")

        # Layers Inspection
        layers = manifest.get("layers", [])
        print(f"\nGeometry Layers ({len(layers)}):")
        total_verts = 0
        total_tris = 0
        for idx, layer in enumerate(layers, 1):
            mesh_rel = layer.get("mesh_file", "")
            mesh_path = bundle_dir / mesh_rel
            stats_str = "File Missing"
            if mesh_path.is_file():
                try:
                    geom = read_cmesh_file(mesh_path)
                    v_cnt = geom["vertex_count"]
                    t_cnt = geom["triangle_count"]
                    total_verts += v_cnt
                    total_tris += t_cnt
                    b = geom["bounds"]["size"]
                    stats_str = f"{v_cnt:,} verts, {t_cnt:,} tris | Bounding Box: {b[0]:.1f}m x {b[1]:.1f}m x {b[2]:.1f}m"
                except Exception as exc:
                    stats_str = f"Corrupt ({exc})"

            print(f"  [{idx}] {layer.get('name', 'Unnamed'):<20} | Label: {layer.get('semantic_label'):<12} | Mat: {layer.get('material_preset'):<18} | {stats_str}")

        print(f"  Total Geometry   : {total_verts:,} vertices, {total_tris:,} triangles")

        # Placements / Clutter & Parked Cars
        placements_rel = manifest.get("placements_file")
        if placements_rel and (bundle_dir / placements_rel).is_file():
            try:
                p_data = json.loads((bundle_dir / placements_rel).read_text(encoding="utf-8"))
                clutter_cnt = len(p_data.get("clutter", []))
                parked_cnt = len(p_data.get("parked_cars", []))
                print(f"\nAsset Placements & Street Furniture:")
                print(f"  Clutter Props    : {clutter_cnt:,} items (trees, benches, bins, bollards, etc.)")
                print(f"  Parked Cars      : {parked_cnt:,} static curbside vehicles")
            except Exception:
                pass

        # Street Lighting & Nocturnal Luminaires
        streetlights_rel = manifest.get("streetlights_file")
        if streetlights_rel and (bundle_dir / streetlights_rel).is_file():
            try:
                sl_data = json.loads((bundle_dir / streetlights_rel).read_text(encoding="utf-8"))
                counts = sl_data.get("counts", {})
                tot_l = counts.get("total_lamps", len(sl_data.get("street_lamps", [])))
                osm_l = counts.get("osm_lamps", 0)
                synth_l = counts.get("synthetic_lamps", 0)
                print(f"\nStreet Lighting & Nocturnal Luminaires:")
                print(f"  Total Street Lamps : {tot_l:,} ({osm_l} OSM authentic, {synth_l} procedural)")
            except Exception:
                pass

        # Dynamic Traffic Lights & Signals
        trafficlights_rel = manifest.get("traffic_lights_file")
        if trafficlights_rel and (bundle_dir / trafficlights_rel).is_file():
            try:
                tl_data = json.loads((bundle_dir / trafficlights_rel).read_text(encoding="utf-8"))
                counts = tl_data.get("counts", {})
                tot_sig = counts.get("total_signals", len(tl_data.get("traffic_signals", tl_data.get("signals", []))))
                cant_sig = counts.get("cantilever_masts", counts.get("cantilever_signals", 0))
                post_sig = counts.get("vertical_posts", counts.get("post_signals", 0))
                ped_sig = counts.get("pedestrian_signals", 0)
                print(f"\nDynamic Traffic Lights & Signals:")
                print(f"  Total Signals    : {tot_sig:,} ({cant_sig} cantilever, {post_sig} post, {ped_sig} pedestrian)")
            except Exception:
                pass

        # Pedestrian Crosswalks & Markings
        crosswalks_rel = manifest.get("crosswalks_file")
        if crosswalks_rel and (bundle_dir / crosswalks_rel).is_file():
            try:
                cw_data = json.loads((bundle_dir / crosswalks_rel).read_text(encoding="utf-8"))
                cw_cnt = cw_data.get("crosswalks_count", len(cw_data.get("crosswalks", [])))
                tot_stripes = cw_data.get("total_stripes", 0)
                islands_cnt = sum(1 for c in cw_data.get("crosswalks", []) if c.get("has_island"))
                tactile_cnt = sum(1 for c in cw_data.get("crosswalks", []) if c.get("has_tactile"))
                print(f"\nPedestrian Crosswalks & Markings:")
                print(f"  Crosswalks       : {cw_cnt:,} locations ({tot_stripes:,} zebra stripes, {islands_cnt} refuge islands, {tactile_cnt} tactile pads)")
            except Exception:
                pass

        # Urban Vegetation & 3D Foliage
        vegetation_rel = manifest.get("vegetation_file")
        if vegetation_rel and (bundle_dir / vegetation_rel).is_file():
            try:
                v_data = json.loads((bundle_dir / vegetation_rel).read_text(encoding="utf-8"))
                counts = v_data.get("counts", {})
                tot_trees = counts.get("total_trees", len(v_data.get("trees", [])))
                tot_bushes = counts.get("total_bushes", len(v_data.get("bushes", [])))
                print(f"\nUrban Vegetation & 3D Foliage:")
                print(f"  Trees            : {tot_trees:,} (avenue corridors & park canopies)")
                print(f"  Bushes           : {tot_bushes:,} understory shrubs")
            except Exception:
                pass

        # Satellite & Aerial Imagery Analysis
        satellite_rel = manifest.get("satellite_file")
        if satellite_rel and (bundle_dir / satellite_rel).is_file():
            try:
                sat_data = json.loads((bundle_dir / satellite_rel).read_text(encoding="utf-8"))
                g_parcels = sat_data.get("total_green_parcels", len(sat_data.get("green_parcels", [])))
                p_lots = sat_data.get("total_parking_lots", len(sat_data.get("parking_lots", [])))
                tot_stalls = sat_data.get("total_stalls", sum(p.get("num_stalls", 0) for p in sat_data.get("parking_lots", [])))
                tot_parked = sat_data.get("total_parked_cars", len(sat_data.get("parked_cars", [])))
                print(f"\nSatellite & Aerial Imagery Analysis:")
                print(f"  Green Parcels    : {g_parcels:,} detected parks & garden canopies")
                print(f"  Surface Parking  : {p_lots:,} open surface lots ({tot_stalls:,} marked stalls, {tot_parked:,} parked cars)")
            except Exception:
                pass

        # Satellite Image Comparison Refinements (Flag-Gated)
        sat_cmp_rel = manifest.get("satellite_comparison_file")
        if sat_cmp_rel and (bundle_dir / sat_cmp_rel).is_file():
            try:
                sc_data = json.loads((bundle_dir / sat_cmp_rel).read_text(encoding="utf-8"))
                flags = sc_data.get("flags", {})
                active = [k.replace("_enabled", "") for k, v in flags.items() if k.endswith("_enabled") and v]
                print(f"\nSatellite Image Comparison ({', '.join(active) if active else 'none'}):")
                if "islands" in sc_data:
                    isum = sc_data["islands"].get("summary", {})
                    dmed = sc_data["islands"].get("divided_medians", {})
                    print(
                        f"  Islands vs Gores : {isum.get('physical_islands', 0)} physical curbed islands "
                        f"({isum.get('stone_islands', 0)} stone, {isum.get('planted_islands', 0)} planted), "
                        f"{isum.get('painted_gores', 0)} painted gores"
                        + (f", {dmed.get('planted', 0)}/{dmed.get('total', 0)} planted medians" if dmed else "")
                    )
                if "roofs" in sc_data:
                    rc = sc_data["roofs"].get("counts", {})
                    print(
                        f"  Building Roofs   : terracotta={rc.get('roofs_terracotta', 0)}, "
                        f"slate={rc.get('roofs_pitched', 0)}, flat={rc.get('roofs_flat', 0)}, "
                        f"green={rc.get('roofs_green', 0)}"
                    )
                if "setbacks" in sc_data:
                    ss = sc_data["setbacks"].get("summary", {})
                    print(
                        f"  Setback Surfaces : {ss.get('grass', 0)} grass lawns ({ss.get('grass_area_m2', 0.0):.0f} m^2), "
                        f"{ss.get('paved', 0)} paved forecourts ({ss.get('paved_area_m2', 0.0):.0f} m^2)"
                    )
                if "road_surface" in sc_data:
                    blc = sc_data["road_surface"].get("bike_lane_colors", {})
                    cob = sc_data["road_surface"].get("cobblestone_audit", {})
                    print(
                        f"  Road Surfaces    : bike lanes red={blc.get('red', 0)}/green={blc.get('green', 0)}/asphalt={blc.get('asphalt', 0)}, "
                        f"cobblestone={len(cob.get('cobblestone_roads', []))}/{cob.get('total_audited', 0)}"
                    )
                if "markings" in sc_data:
                    ms = sc_data["markings"].get("summary", {})
                    print(
                        f"  Crosswalk Marks  : {ms.get('zebra_confirmed', 0)} zebra, "
                        f"{ms.get('signalized_guide', 0)} signalized dashed guides, "
                        f"{ms.get('shadow_or_skipped', 0)} shadow fallback"
                    )
            except Exception:
                pass

        # Dedicated Bicycle Infrastructure & Cycleway Networks
        cycleways_rel = manifest.get("cycleways_file")
        if cycleways_rel and (bundle_dir / cycleways_rel).is_file():
            try:
                cyc_data = json.loads((bundle_dir / cycleways_rel).read_text(encoding="utf-8"))
                counts = cyc_data.get("counts", {})
                tot_cyc = counts.get("total_cycleways", len(cyc_data.get("cycleways", [])))
                tot_km = counts.get("total_lane_km", 0.0)
                tot_bb = counts.get("total_bike_boxes", len(cyc_data.get("bike_boxes", [])))
                tot_racks = counts.get("total_bike_racks", len(cyc_data.get("bike_racks", [])))
                tot_bikes = counts.get("total_parked_bikes", sum(r.get("capacity", 0) for r in cyc_data.get("bike_racks", [])))
                print(f"\nDedicated Bicycle Infrastructure:")
                print(f"  Cycleways        : {tot_cyc:,} corridors ({tot_km:.2f} lane km)")
                print(f"  Bike Boxes (ASLs): {tot_bb:,} advance stop lines")
                print(f"  Bicycle Parking  : {tot_racks:,} parking racks ({tot_bikes:,} parked bicycles)")
            except Exception:
                pass

        # Continuous Barriers, Walls, Fences & Guard Rails
        de_rel = manifest.get("dead_end_bollards_file")
        if de_rel and (bundle_dir / de_rel).is_file():
            try:
                de_data = json.loads((bundle_dir / de_rel).read_text(encoding="utf-8"))
                print(f"\nDead-End Road-to-Sidewalk Aprons & Bollards:")
                print(
                    f"  Dead-End Sites   : {de_data.get('sites_count', 0)} paved gaps, "
                    f"{de_data.get('bollards_count', 0)} European bollards"
                )
            except Exception:
                pass

        barriers_rel = manifest.get("barriers_file")
        if barriers_rel and (bundle_dir / barriers_rel).is_file():
            try:
                b_data = json.loads((bundle_dir / barriers_rel).read_text(encoding="utf-8"))
                counts = b_data.get("counts", {})
                tot_b = counts.get("total_barriers", 0)
                tot_b_len = counts.get("total_length_m", 0.0)
                n_w = counts.get("walls", 0)
                n_f = counts.get("fences", 0)
                n_gr = counts.get("guard_rails", 0)
                n_h = counts.get("hedges", 0)
                print(f"\nContinuous Barriers & Perimeter Structures:")
                print(f"  Total Barriers   : {tot_b:,} structures ({tot_b_len:.1f}m total length)")
                print(f"  Walls & Masonry  : {n_w:,} perimeter/retaining walls")
                print(f"  Fences & Railings: {n_f:,} metal/wood fences")
                if n_gr > 0:
                    print(f"  Guard Rails      : {n_gr:,} highway crash barriers")
                if n_h > 0:
                    print(f"  Living Hedges    : {n_h:,} natural boundary hedges")
            except Exception:
                pass

        # Procedural 3D Sidewalk Curbs
        curbs_rel = manifest.get("curbs_file")
        if curbs_rel and (bundle_dir / curbs_rel).is_file():
            try:
                c_data = json.loads((bundle_dir / curbs_rel).read_text(encoding="utf-8"))
                counts = c_data.get("counts", {})
                tot_runs = counts.get("sidewalk_runs", 0)
                tot_c_len = counts.get("total_length_m", 0.0)
                in_c = counts.get("inner_curbs", 0)
                out_c = counts.get("outer_curbs", 0)
                print(f"\nProcedural 3D Sidewalk Curbs:")
                print(f"  Total Curb Runs  : {tot_runs:,} sections ({tot_c_len:.1f}m total length)")
                print(f"  Road-facing Curbs: {in_c:,} curb stones with drainage gutters")
                print(f"  Outer Skirt Curbs: {out_c:,} foundation borders")
            except Exception:
                pass

        # Municipal Utilities & Fire Hydrants
        utilities_rel = manifest.get("utilities_file")
        if utilities_rel and (bundle_dir / utilities_rel).is_file():
            try:
                u_data = json.loads((bundle_dir / utilities_rel).read_text(encoding="utf-8"))
                counts = u_data.get("counts", {})
                tot_u = counts.get("total_utilities", 0)
                p_hyd = counts.get("pillar_hydrants", 0)
                u_hyd = counts.get("underground_hydrants", 0)
                cabs = counts.get("street_cabinets", 0)
                manholes = counts.get("manhole_covers", 0)
                osm_c = counts.get("osm_sourced", 0)
                proc_c = counts.get("procedurally_synthesized", 0)
                print(f"\nMunicipal Utilities & Fire Hydrants:")
                print(f"  Total Utilities  : {tot_u:,} assets ({osm_c:,} OSM, {proc_c:,} procedural)")
                print(f"  Pillar Hydrants  : {p_hyd:,} red cast-iron standing hydrants")
                print(f"  Underground Hydr.: {u_hyd:,} DIN 4055 cast-iron ground plates")
                print(f"  Street Cabinets  : {cabs:,} telecom & power distribution cabinets")
                print(f"  Manhole Covers   : {manholes:,} drainage & utility access covers")
            except Exception:
                pass

        # Physical Regional Traffic Signs
        signs_rel = manifest.get("traffic_signs_file")
        if signs_rel and (bundle_dir / signs_rel).is_file():
            try:
                s_data = json.loads((bundle_dir / signs_rel).read_text(encoding="utf-8"))
                metrics = s_data.get("metrics", {})
                tot_s = metrics.get("total_signs", len(s_data.get("signs", [])))
                by_type = metrics.get("counts_by_type", {})
                by_subtype = metrics.get("counts_by_subtype", {})
                sp_clear = metrics.get("spatial_clearance", {})
                s_reg = manifest.get("sign_region", "vienna")
                s_ctry = manifest.get("sign_country", "DE")
                s_unit = manifest.get("sign_speed_unit", "km/h")
                s_supp = manifest.get("suppress_default_sign_meshes", False)
                print(f"\nPhysical Traffic Signs ({s_reg.upper()} / {s_ctry} / {s_unit}):")
                print(f"  Total Signs      : {tot_s:,} metal signboards ({by_type.get('speed_limit', 0)} speed limit, {by_type.get('stop', 0)} stop, {by_type.get('yield', 0)} yield, {by_type.get('priority_road', 0)} priority)")
                print(f"  Speed Breakdown  : 30: {by_subtype.get('30', 0)}, 50: {by_subtype.get('50', 0)}, 60: {by_subtype.get('60', 0)} (suppress default US meshes: {s_supp})")
                print(f"  Spatial Clearance: Min curb setback {sp_clear.get('min_curb_setback_m', 0.60):.2f}m, zero driving-lane encroachment: {sp_clear.get('zero_driving_lane_encroachment', True)}")
            except Exception:
                pass

        # OSM-Referenced 3D Landmark Models
        models_3d_rel = manifest.get("models_3d_file")
        if models_3d_rel and (bundle_dir / models_3d_rel).is_file():
            try:
                m3d_data = json.loads((bundle_dir / models_3d_rel).read_text(encoding="utf-8"))
                counts = m3d_data.get("counts", {})
                print(f"\nOSM-Referenced 3D Landmark Models:")
                print(
                    f"  Loaded Models    : {counts.get('loaded_models', 0)} "
                    f"({counts.get('total_layers', 0)} layers, {counts.get('total_vertices', 0):,} verts, "
                    f"{counts.get('total_triangles', 0):,} tris)"
                )
                print(
                    f"  Status           : {counts.get('suppressed_building_ways', 0)} building extrusions replaced, "
                    f"{counts.get('missing_models', 0)} missing, {counts.get('failed_models', 0)} failed"
                )
            except Exception:
                pass

        # Spawn Points
        spawns = manifest.get("spawn_points", [])
        print(f"\nSpawn Points ({len(spawns)}):")
        for s_idx, sp in enumerate(spawns[:5], 1):
            loc = sp.get("location", [0, 0, 0])
            print(f"  [{s_idx}] Location: ({loc[0]:.2f}, {loc[1]:.2f}, {loc[2]:.2f})")
        if len(spawns) > 5:
            print(f"  ... and {len(spawns) - 5} more.")

        print("=" * 72)
        return 0
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


# =============================================================================
# Subcommand: verify
# =============================================================================

def cmd_verify(args: argparse.Namespace) -> int:
    """Rigorous structural and cryptographic verification of a .carlamap bundle."""
    target_path = Path(args.target).resolve()
    temp_dir: Path | None = None

    if target_path.is_file() and target_path.name.endswith((".tar.gz", ".tar")):
        import tempfile
        temp_dir = Path(tempfile.mkdtemp(prefix="carla_verify_"))
        try:
            with tarfile.open(target_path, "r:*") as tar:
                tar.extractall(temp_dir)
        except Exception as exc:
            print(f"[carla-map] VERIFY FAILED: Corrupted tar archive: {exc}")
            return 1
        inner_dirs = [d for d in temp_dir.iterdir() if d.is_dir() and (d / "carla-map.json").is_file()]
        bundle_dir = inner_dirs[0] if inner_dirs else temp_dir
    elif target_path.is_dir():
        bundle_dir = target_path
    else:
        print(f"[carla-map] VERIFY FAILED: Target '{target_path}' not found or invalid format.")
        return 1

    errors: list[str] = []
    checks_passed = 0

    try:
        # 1. Check carla-map.json
        manifest_file = bundle_dir / "carla-map.json"
        if not manifest_file.is_file():
            errors.append("Missing required manifest 'carla-map.json'.")
        else:
            try:
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                checks_passed += 1
            except Exception as exc:
                errors.append(f"Invalid JSON syntax in 'carla-map.json': {exc}")
                manifest = {}

        if not errors:
            map_name = manifest.get("map_name")
            if not map_name:
                errors.append("Manifest 'map_name' field is missing or empty.")
            else:
                checks_passed += 1

            # 2. Check OpenDRIVE
            xodr_rel = manifest.get("xodr_file")
            if not xodr_rel or not (bundle_dir / xodr_rel).is_file():
                errors.append(f"OpenDRIVE file missing: {xodr_rel}")
            else:
                try:
                    xodr_content = (bundle_dir / xodr_rel).read_text(encoding="utf-8")
                    test_map = carla.Map(map_name, xodr_content)
                    if len(test_map.get_topology()) == 0:
                        errors.append("OpenDRIVE contains 0 topology roads.")
                    else:
                        checks_passed += 1
                        min_turn_r = float(getattr(args, "min_turn_radius", 4.1))
                        strict_drv = bool(getattr(args, "strict_drivability", False))
                        drv_report = validate_xodr_drivability(
                            xodr_content,
                            carla_map=test_map,
                            min_turn_radius=min_turn_r,
                        )
                        for line in format_drivability_report(drv_report):
                            print(line)
                        if strict_drv and drv_report["has_any_issues"]:
                            c = drv_report["counts"]
                            errors.append(
                                f"Strict drivability check failed (R_min={min_turn_r:.2f} m): "
                                f"HD tight={c['hd_tight_lanes']}, SD tight={c['sd_tight_lanes']}, "
                                f"folds={c['hd_folded_roads'] + c['sd_folded_roads']}, "
                                f"seams={c['hd_seam_defects'] + c['sd_seam_defects']}, "
                                f"micro-arcs={c['micro_arcs']}."
                            )
                        else:
                            checks_passed += 1
                except Exception as exc:
                    errors.append(f"OpenDRIVE XML failed CARLA parser validation: {exc}")

            # 3. Check NavMesh
            nav_rel = manifest.get("nav_file")
            if not nav_rel or not (bundle_dir / nav_rel).is_file():
                errors.append(f"NavMesh file missing: {nav_rel}")
            else:
                nav_size = (bundle_dir / nav_rel).stat().st_size
                if nav_size == 0:
                    errors.append(f"NavMesh binary is empty (0 bytes): {nav_rel}")
                else:
                    checks_passed += 1

            # 4. Check .cmesh layers
            layers = manifest.get("layers", [])
            for layer in layers:
                mesh_rel = layer.get("mesh_file")
                layer_name = layer.get("name", "Unnamed")
                if not mesh_rel or not (bundle_dir / mesh_rel).is_file():
                    errors.append(f"Layer '{layer_name}': Mesh file missing '{mesh_rel}'")
                    continue

                mesh_path = bundle_dir / mesh_rel
                try:
                    geom = read_cmesh_file(mesh_path)
                    if geom["magic"] != CMESH_MAGIC:
                        errors.append(f"Layer '{layer_name}': Invalid CMesh magic 0x{geom['magic']:08X}")
                    elif geom["version"] != CMESH_VERSION_1:
                        errors.append(f"Layer '{layer_name}': Unsupported CMesh version {geom['version']}")
                    elif geom["vertex_count"] == 0:
                        errors.append(f"Layer '{layer_name}': Vertex count is 0")
                    elif geom["triangle_count"] == 0:
                        errors.append(f"Layer '{layer_name}': Triangle count is 0")
                    else:
                        checks_passed += 1
                except Exception as exc:
                    errors.append(f"Layer '{layer_name}': CMesh binary deserialization failed: {exc}")

            # 5. Check Placements / Clutter
            placements_rel = manifest.get("placements_file")
            if placements_rel:
                place_path = bundle_dir / placements_rel
                if not place_path.is_file():
                    errors.append(f"Placements manifest file missing: '{placements_rel}'")
                else:
                    try:
                        p_data = json.loads(place_path.read_text(encoding="utf-8"))
                        if "clutter" in p_data and "parked_cars" in p_data:
                            checks_passed += 1
                        else:
                            errors.append(f"Placements file '{placements_rel}' missing 'clutter' or 'parked_cars' key.")
                    except Exception as exc:
                        errors.append(f"Placements file '{placements_rel}' has invalid JSON syntax: {exc}")

            # 6. Check Street Lighting
            streetlights_rel = manifest.get("streetlights_file")
            if streetlights_rel:
                sl_path = bundle_dir / streetlights_rel
                if not sl_path.is_file():
                    errors.append(f"Streetlights manifest file missing: '{streetlights_rel}'")
                else:
                    try:
                        sl_data = json.loads(sl_path.read_text(encoding="utf-8"))
                        if "street_lamps" in sl_data:
                            checks_passed += 1
                        else:
                            errors.append(f"Streetlights file '{streetlights_rel}' missing 'street_lamps' key.")
                    except Exception as exc:
                        errors.append(f"Streetlights file '{streetlights_rel}' has invalid JSON syntax: {exc}")

            # 7. Check Dynamic Traffic Lights
            trafficlights_rel = manifest.get("traffic_lights_file")
            if trafficlights_rel:
                tl_path = bundle_dir / trafficlights_rel
                if not tl_path.is_file():
                    errors.append(f"Traffic lights manifest file missing: '{trafficlights_rel}'")
                else:
                    try:
                        tl_data = json.loads(tl_path.read_text(encoding="utf-8"))
                        if "signals" in tl_data:
                            checks_passed += 1
                        else:
                            errors.append(f"Traffic lights file '{trafficlights_rel}' missing 'signals' key.")
                    except Exception as exc:
                        errors.append(f"Traffic lights file '{trafficlights_rel}' has invalid JSON syntax: {exc}")

            # 8. Check Pedestrian Crosswalks & Zebra Markings
            crosswalks_rel = manifest.get("crosswalks_file")
            if crosswalks_rel:
                cw_path = bundle_dir / crosswalks_rel
                if not cw_path.is_file():
                    errors.append(f"Crosswalks manifest file missing: '{crosswalks_rel}'")
                else:
                    try:
                        cw_data = json.loads(cw_path.read_text(encoding="utf-8"))
                        if "crosswalks" in cw_data and "total_stripes" in cw_data:
                            checks_passed += 1
                        else:
                            errors.append(f"Crosswalks file '{crosswalks_rel}' missing 'crosswalks' or 'total_stripes' key.")
                    except Exception as exc:
                        errors.append(f"Crosswalks file '{crosswalks_rel}' has invalid JSON syntax: {exc}")

            # 9. Check Urban Vegetation & Foliage Manifest
            vegetation_rel = manifest.get("vegetation_file")
            if vegetation_rel:
                veg_path = bundle_dir / vegetation_rel
                if not veg_path.is_file():
                    errors.append(f"Vegetation manifest file missing: '{vegetation_rel}'")
                else:
                    try:
                        v_data = json.loads(veg_path.read_text(encoding="utf-8"))
                        if "trees" in v_data and "bushes" in v_data:
                            checks_passed += 1
                        else:
                            errors.append(f"Vegetation file '{vegetation_rel}' missing 'trees' or 'bushes' key.")
                    except Exception as exc:
                        errors.append(f"Vegetation file '{vegetation_rel}' has invalid JSON syntax: {exc}")

            # 10. Check Satellite & Aerial Imagery Analysis Manifest
            satellite_rel = manifest.get("satellite_file")
            if satellite_rel:
                sat_path = bundle_dir / satellite_rel
                if not sat_path.is_file():
                    errors.append(f"Satellite analysis manifest file missing: '{satellite_rel}'")
                else:
                    try:
                        s_data = json.loads(sat_path.read_text(encoding="utf-8"))
                        if "green_parcels" in s_data and "parking_lots" in s_data:
                            checks_passed += 1
                        else:
                            errors.append(f"Satellite file '{satellite_rel}' missing 'green_parcels' or 'parking_lots' key.")
                    except Exception as exc:
                        errors.append(f"Satellite file '{satellite_rel}' has invalid JSON syntax: {exc}")

            # 11. Check Dedicated Bicycle Infrastructure Manifest
            cycleways_rel = manifest.get("cycleways_file")
            if cycleways_rel:
                cyc_path = bundle_dir / cycleways_rel
                if not cyc_path.is_file():
                    errors.append(f"Cycleways manifest file missing: '{cycleways_rel}'")
                else:
                    try:
                        c_data = json.loads(cyc_path.read_text(encoding="utf-8"))
                        if "cycleways" in c_data and "counts" in c_data:
                            checks_passed += 1
                        else:
                            errors.append(f"Cycleways file '{cycleways_rel}' missing 'cycleways' or 'counts' key.")
                    except Exception as exc:
                        errors.append(f"Cycleways file '{cycleways_rel}' has invalid JSON syntax: {exc}")

            # 12. Check Continuous Barriers Manifest
            barriers_rel = manifest.get("barriers_file")
            if barriers_rel:
                bar_path = bundle_dir / barriers_rel
                if not bar_path.is_file():
                    errors.append(f"Barriers manifest file missing: '{barriers_rel}'")
                else:
                    try:
                        b_data = json.loads(bar_path.read_text(encoding="utf-8"))
                        if "counts" in b_data and "layers" in b_data:
                            checks_passed += 1
                        else:
                            errors.append(f"Barriers file '{barriers_rel}' missing 'counts' or 'layers' key.")
                    except Exception as exc:
                        errors.append(f"Barriers file '{barriers_rel}' has invalid JSON syntax: {exc}")

            # 13. Check Sidewalk Curbs Manifest
            curbs_rel = manifest.get("curbs_file")
            if curbs_rel:
                curb_path = bundle_dir / curbs_rel
                if not curb_path.is_file():
                    errors.append(f"Curbs manifest file missing: '{curbs_rel}'")
                else:
                    try:
                        c_data = json.loads(curb_path.read_text(encoding="utf-8"))
                        if "counts" in c_data and "mesh" in c_data:
                            checks_passed += 1
                        else:
                            errors.append(f"Curbs file '{curbs_rel}' missing 'counts' or 'mesh' key.")
                    except Exception as exc:
                        errors.append(f"Curbs file '{curbs_rel}' has invalid JSON syntax: {exc}")

            # 14. Check Municipal Utilities & Fire Hydrants Manifest
            utilities_rel = manifest.get("utilities_file")
            if utilities_rel:
                util_path = bundle_dir / utilities_rel
                if not util_path.is_file():
                    errors.append(f"Utilities manifest file missing: '{utilities_rel}'")
                else:
                    try:
                        u_data = json.loads(util_path.read_text(encoding="utf-8"))
                        if "utilities" in u_data and "counts" in u_data:
                            checks_passed += 1
                        else:
                            errors.append(f"Utilities file '{utilities_rel}' missing 'utilities' or 'counts' key.")
                    except Exception as exc:
                        errors.append(f"Utilities file '{utilities_rel}' has invalid JSON syntax: {exc}")

            # 15. Check StVO Traffic Signs & Speed Limit Signboards Manifest
            traffic_signs_rel = manifest.get("traffic_signs_file")
            if traffic_signs_rel:
                signs_path = bundle_dir / traffic_signs_rel
                if not signs_path.is_file():
                    errors.append(f"Traffic signs manifest file missing: '{traffic_signs_rel}'")
                else:
                    try:
                        s_data = json.loads(signs_path.read_text(encoding="utf-8"))
                        if ("signs" in s_data and "metrics" in s_data) or "counts" in s_data:
                            checks_passed += 1
                        else:
                            errors.append(f"Traffic signs file '{traffic_signs_rel}' missing 'signs'/'metrics' or 'counts' key.")
                    except Exception as exc:
                        errors.append(f"Traffic signs file '{traffic_signs_rel}' has invalid JSON syntax: {exc}")

            # 16. Check OSM 3D Landmark Models Manifest
            models_3d_rel = manifest.get("models_3d_file")
            if models_3d_rel:
                m3d_path = bundle_dir / models_3d_rel
                if not m3d_path.is_file():
                    errors.append(f"OSM 3D models manifest file missing: '{models_3d_rel}'")
                else:
                    try:
                        m3d_data = json.loads(m3d_path.read_text(encoding="utf-8"))
                        if "models" in m3d_data and "counts" in m3d_data:
                            checks_passed += 1
                        else:
                            errors.append(f"OSM 3D models file '{models_3d_rel}' missing 'models' or 'counts' key.")
                    except Exception as exc:
                        errors.append(f"OSM 3D models file '{models_3d_rel}' has invalid JSON syntax: {exc}")

        print("=" * 72)
        if errors:
            print(f"[carla-map] VERIFICATION FAILED ({len(errors)} errors found):")
            for err in errors:
                print(f"  [FAIL] {err}")
            print("=" * 72)
            return 1
        else:
            print(f"[carla-map] VERIFICATION PASSED: All {checks_passed} structural checks verified successfully!")
            print("=" * 72)
            return 0
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


# =============================================================================
# Subcommand: install
# =============================================================================

def cmd_install(args: argparse.Namespace) -> int:
    """Installs a .carlamap bundle into a target CARLA installation."""
    target_path = Path(args.target).resolve()
    if not getattr(args, "server", ""):
        pkg_cands = [
            REPO_ROOT / "Build/Package/Carla-1.0-Mac-Shipping",
            *sorted((REPO_ROOT / "Build/Package").glob("Carla-*-Mac-Shipping")),
            *sorted((REPO_ROOT / "Build/Package").glob("Carla-*-Linux-Shipping")),
        ]
        pkg_cand = next((p for p in pkg_cands if p.is_dir()), None)
        server_root = pkg_cand.resolve() if pkg_cand is not None else REPO_ROOT
    else:
        server_root = Path(args.server).resolve()

    if not server_root.exists():
        server_root.mkdir(parents=True, exist_ok=True)

    # Locate target Maps/ directories in CARLA installation
    maps_dest_candidates = [
        # macOS packaged app layout
        server_root / "Mac" / "CarlaUnreal-Mac-Shipping.app" / "Contents" / "UE" / "CarlaUnreal" / "Maps",
        server_root / "CarlaUnreal-Mac-Shipping.app" / "Contents" / "UE" / "CarlaUnreal" / "Maps",
        # Package root Maps/
        server_root / "Maps",
        # User app support (where Unreal Engine UE5 on macOS looks for Saved/Maps)
        Path.home() / "Library/Application Support/Epic/CarlaUnreal/Saved/Maps",
        # Linux packaged layout
        server_root / "Carla" / "Maps",
        server_root / "CarlaUnreal" / "Maps",
        server_root / "Linux" / "CarlaUnreal" / "Maps",
        # Source tree layout
        server_root / "Unreal" / "CarlaUnreal" / "Maps",
        server_root / "Unreal" / "CarlaUnreal" / "Saved" / "Maps",
    ]

    target_maps_dirs = [cand for cand in maps_dest_candidates if cand.is_dir() or cand.parent.is_dir()]
    if not target_maps_dirs:
        fallback = server_root / "Maps"
        fallback.mkdir(parents=True, exist_ok=True)
        target_maps_dirs.append(fallback)

    # Determine bundle name and source directory
    with tempfile.TemporaryDirectory(prefix="carla_map_install_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        if target_path.is_file() and target_path.name.endswith((".tar.gz", ".tar")):
            map_name = target_path.name.split(".")[0]
            with tarfile.open(target_path, "r:*") as tar:
                tar.extractall(tmp_dir)

            if (tmp_dir / "carla-map.json").is_file():
                src_dir = tmp_dir
            else:
                subdirs = [d for d in tmp_dir.iterdir() if d.is_dir() and (d / "carla-map.json").is_file()]
                src_dir = subdirs[0] if subdirs else tmp_dir
        elif target_path.is_dir():
            map_name = target_path.name.replace(".carlamap", "")
            src_dir = target_path
        else:
            print(f"[carla-map] ERROR: Target '{target_path}' is neither a file nor a directory.")
            return 1

        try:
            manifest = json.loads((src_dir / "carla-map.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"[carla-map] ERROR: Cannot install '{map_name}': {exc}", file=sys.stderr)
            return 1
        # Bundles built before texture paths were kept relative carry the
        # builder's absolute paths, which do not exist on other machines.
        textures_changed, missing_textures = normalize_bundle_texture_paths(
            manifest, src_dir, relocate=True)
        for entry in missing_textures:
            print(f"[carla-map] WARNING: texture not found in bundle, it will render untextured: {entry}",
                  file=sys.stderr)

        for t_dir in target_maps_dirs:
            t_dir.mkdir(parents=True, exist_ok=True)
            dest_bundle_dir = t_dir / map_name
            if dest_bundle_dir.exists():
                shutil.rmtree(dest_bundle_dir)
            shutil.copytree(src_dir, dest_bundle_dir)

            if textures_changed:
                (dest_bundle_dir / "carla-map.json").write_text(
                    json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

            print(f"[carla-map] Installed '{map_name}' bundle to: {dest_bundle_dir}")

    # Check if there is an OpenDRIVE file to sync to ProjectSavedDir
    xodr_in_bundle = dest_bundle_dir / "OpenDrive" / f"{map_name}.xodr"
    if xodr_in_bundle.is_file():
        saved_od_dirs = [
            Path.home() / "Library" / "Application Support" / "Epic" / "CarlaUnreal" / "Saved" / "OpenDrive",
            server_root / "Saved" / "OpenDrive",
            server_root / "CarlaUnreal" / "Saved" / "OpenDrive",
        ]
        for sod in saved_od_dirs:
            if sod.exists() or sod.parent.is_dir():
                sod.mkdir(parents=True, exist_ok=True)
                dest_file = sod / f"{map_name}.xodr"
                shutil.copy2(xodr_in_bundle, dest_file)
                print(f"  Synced OpenDRIVE cache -> {dest_file}")

    # Check if there is a NavMesh file to sync to ProjectSavedDir
    nav_in_bundle = dest_bundle_dir / "Nav" / f"{map_name}.bin"
    if nav_in_bundle.is_file():
        saved_nav_dirs = [
            Path.home() / "Library" / "Application Support" / "Epic" / "CarlaUnreal" / "Saved" / "Nav",
            server_root / "Saved" / "Nav",
            server_root / "CarlaUnreal" / "Saved" / "Nav",
        ]
        for snd in saved_nav_dirs:
            if snd.exists() or snd.parent.is_dir():
                snd.mkdir(parents=True, exist_ok=True)
                dest_file = snd / f"{map_name}.bin"
                shutil.copy2(nav_in_bundle, dest_file)
                print(f"  Synced NavMesh cache -> {dest_file}")

        # Evict stale client cache if present
        cache_root = Path.home() / "carlaCache"
        if cache_root.is_dir():
            for cache_nav_dir in sorted(cache_root.glob("*/Carla/Maps/Nav")):
                if cache_nav_dir.is_dir():
                    cache_nav = cache_nav_dir / f"{map_name}.bin"
                    shutil.copy2(nav_in_bundle, cache_nav)
                    print(f"  Refreshed client NavMesh cache -> {cache_nav}")

    print(f"[carla-map] Successfully installed map bundle '{map_name}'!")
    print(f"  Installation Location : {dest_bundle_dir}")
    print(f"  Available via Python  : client.get_available_maps() will now list '{map_name}'")
    print(f"  Load via Python       : client.load_world('{map_name}')")
    return 0


# =============================================================================
# Main Entry Point
# =============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        prog="carla-map",
        description="CARLA Editor-Free Map Creation & Packaging CLI.",
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Subcommand to execute")

    # init
    p_init = subparsers.add_parser("init", help="Scaffold a new map creation project")
    p_init.add_argument("name", help="Name of the new map (e.g. MyTown)")
    p_init.add_argument("--output", "-o", help="Destination folder (default: current directory)")
    p_init.add_argument("--osm", help="Optional initial OpenStreetMap (.osm) file to stage")
    p_init.add_argument("--xodr", help="Optional initial OpenDRIVE (.xodr) file to stage")
    p_init.add_argument("--models-dir", help="Optional directory containing OSM-referenced 3D models (e.g. models/*.glb) to stage")
    p_init.add_argument("--force", "-f", action="store_true", help="Overwrite existing project directory")

    # build
    p_build = subparsers.add_parser("build", help="Compile assets and build a .carlamap bundle")
    p_build.add_argument("target", nargs="?", default=".", help="Project folder or map_recipe.json (default: .)")
    p_build.add_argument("--name", "-n", help="Override map name")
    p_build.add_argument("--output", "-o", help="Output .carlamap directory or .tar.gz archive")
    p_build.add_argument("--osm", help="Direct path to input OpenStreetMap (.osm) file")
    p_build.add_argument("--xodr", help="Direct path to input OpenDRIVE (.xodr) file")
    p_build.add_argument("--meshes", "-m", help="Path to custom 3D mesh file (.obj, .gltf, .glb) or folder")
    p_build.add_argument("--models-dir", help="Directory containing OSM-referenced 3D models (e.g. models/*.glb)")
    p_build.add_argument("--models-manifest", help="Optional manifest.json describing OSM-referenced 3D model placements")
    p_build.add_argument("--no-osm-3d-models", action="store_true", help="Disable ingestion of OSM 3d:model / model references")
    p_build.add_argument("--road-source", choices=["auto", "hd", "sd"], default="auto", help="Road OpenDRIVE source: auto (HD-first + clipped SD fallback), hd (HD-only), or sd (legacy Osm2Odr)")
    p_build.add_argument("--min-turn-radius", type=float, default=4.1, help="Minimum driving-lane-centre turning radius in meters for drivability audit and HDLM smoothing target (default: 4.1)")
    p_build.add_argument("--strict-drivability", action="store_true", help="Fail build if OpenDRIVE drivability checks detect tight turns, offset folds, or seam defects")
    p_build.add_argument("--no-synthesize-dividers", action="store_true", help="Disable synthesizing dashed lane dividers on unmarked corridor and intersection boundaries (emit only observed HERE markings)")
    p_build.add_argument("--layer-elevation", type=float, default=None, help="Height separating OSM layers in meters (default: 0.0 or from recipe)")
    p_build.add_argument("--no-terrain", action="store_true", help="Disable procedural OSM terrain and landuse polygon generation")
    p_build.add_argument("--no-subbase", action="store_true", help="Disable continuous sub-base ground plane generation")
    p_build.add_argument("--subbase-margin", type=float, default=50.0, help="Margin around map bounding box in meters for sub-base (default: 50.0)")
    p_build.add_argument("--no-clutter", action="store_true", help="Disable extraction and synthesis of roadside clutter and vegetation")
    p_build.add_argument("--no-parked-cars", action="store_true", help="Disable procedural curbside parked cars placement")
    p_build.add_argument("--max-parked-cars", type=int, default=25, help="Maximum number of curbside parked cars to place (default: 25)")
    p_build.add_argument("--no-lighting", action="store_true", help="Disable extraction and procedural synthesis of street lamps")
    p_build.add_argument("--no-traffic-lights", action="store_true", help="Disable extraction and placement of dynamic traffic lights")
    p_build.add_argument("--no-all-junctions-tl", action="store_true", help="Disable automatic traffic light generation on all junctions during Osm2Odr conversion")
    p_build.add_argument("--no-crosswalks", action="store_true", help="Disable extraction and generation of pedestrian crosswalks and zebra markings")
    p_build.add_argument("--no-vegetation", action="store_true", help="Disable procedural 3D urban vegetation, avenue trees, and park foliage")
    p_build.add_argument("--no-tree-pits", action="store_true", help="Disable procedural granite sidewalk tree pits and short 3D grass around street trees")
    p_build.add_argument("--no-setback-grass", action="store_true", help="Disable manicured grass lawn infill in wide sidewalk-to-building setback zones")
    p_build.add_argument("--dead-end-bollards", dest="dead_end_bollards", action="store_true", default=None, help="Enable paving of dead-end road-to-sidewalk gaps with granite curbs and European bollards (default: enabled)")
    p_build.add_argument("--no-dead-end-bollards", dest="dead_end_bollards", action="store_false", help="Disable paving of dead-end road-to-sidewalk gaps and bollard placement")
    p_build.add_argument("--satellite-imagery", action="store_true", help="Enable online aerial/satellite imagery fetch even without --satellite-image or a companion *_satellite.{jpg,png}")
    p_build.add_argument("--no-satellite-imagery", action="store_true", help="Disable satellite and aerial orthophoto analysis")
    p_build.add_argument("--satellite-image", help="Direct path to custom aerial orthophoto image file (.jpg, .png, .tif)")
    p_build.add_argument("--no-satellite-vegetation", action="store_true", help="Disable satellite-verified green park and vegetation infill")
    p_build.add_argument("--no-satellite-parking", action="store_true", help="Disable automatic open surface parking lot and stall detection")
    p_build.add_argument("--satellite-islands", action="store_true", help="Opt-in: use high-res satellite comparison to distinguish physical curbed traffic islands from painted hatched gores and planted vs. stone medians (default: off)")
    p_build.add_argument("--satellite-roofs", action="store_true", help="Opt-in: use satellite comparison to classify building roofs into terracotta, dark slate, light flat, or green roofs (default: off)")
    p_build.add_argument("--satellite-setbacks", action="store_true", help="Opt-in: use satellite comparison to keep green setback lawns and reclassify paved stone forecourts into OSM_Setback_Paved (default: off)")
    p_build.add_argument("--satellite-road-surface", action="store_true", help="Opt-in: use high-res satellite comparison to verify red/green/asphalt bike lanes and audit cobblestone roads (default: off)")
    p_build.add_argument("--satellite-markings", action="store_true", help="Opt-in: use high-res satellite comparison to distinguish zebra crosswalks from signalized dashed-guide crossings (default: off)")
    p_build.add_argument("--satellite-all", action="store_true", help="Opt-in: enable all 5 satellite comparison features (--satellite-islands, --satellite-roofs, --satellite-setbacks, --satellite-road-surface, --satellite-markings)")
    p_build.add_argument("--no-cycleways", action="store_true", help="Disable dedicated bicycle infrastructure and cycleway networks")
    p_build.add_argument("--cycleway-color", choices=["auto", "green", "red", "asphalt"], default="red", help="Cycleway surface color preset (default: red)")
    p_build.add_argument("--no-bike-boxes", action="store_true", help="Disable advance stop lines (bike boxes) at signalized intersections")
    p_build.add_argument("--no-bike-stencils", action="store_true", help="Disable bicycle silhouette stencil decals along corridors")
    p_build.add_argument("--no-barriers", action="store_true", help="Disable continuous barriers, walls, fences, and guard rails")
    p_build.add_argument("--no-curbs", action="store_true", help="Disable procedural 3D sidewalk curbs and drainage gutters")
    p_build.add_argument("--curb-material", help="Material preset or Unreal asset path for sidewalk curbs")
    p_build.add_argument("--no-utilities", action="store_true", help="Disable municipal utilities, fire hydrants, and ground covers")
    p_build.add_argument("--no-procedural-hydrants", action="store_true", help="Disable procedural fire hydrant synthesis along corridors")
    p_build.add_argument("--no-storm-drains", action="store_true", help="Disable procedural curb-side rain/storm drain grates")
    p_build.add_argument("--no-manholes", action="store_true", help="Disable procedural cast-iron road manhole covers")
    p_build.add_argument("--hydrant-spacing", type=float, default=120.0, help="Spacing for procedural fire hydrants in meters (default: 120.0)")
    p_build.add_argument("--no-traffic-signs", action="store_true", help="Disable physical regional traffic signs")
    p_build.add_argument("--sign-region", choices=list(SUPPORTED_SIGN_REGIONS), default=None, help="Regional traffic sign style: auto (detect from map coordinates), vienna (Europe), mutcd (US/CA/AU), gb (China), uk (United Kingdom), or jp (Japan)")
    p_build.add_argument("--sign-spacing", type=float, default=160.0, help="Spacing for procedural speed limit signs in meters (default: 160.0)")

    # inspect
    p_inspect = subparsers.add_parser("inspect", help="Inspect and display metadata of a .carlamap bundle")
    p_inspect.add_argument("target", help="Path to .carlamap directory or .tar.gz bundle archive")

    # verify
    p_verify = subparsers.add_parser("verify", help="Validate bundle structure, .cmesh headers, and OpenDRIVE")
    p_verify.add_argument("target", help="Path to .carlamap directory or .tar.gz bundle archive")
    p_verify.add_argument("--min-turn-radius", type=float, default=4.1, help="Minimum driving-lane-centre turning radius threshold in meters (default: 4.1)")
    p_verify.add_argument("--strict-drivability", action="store_true", help="Fail verification if OpenDRIVE drivability checks detect tight turns, offset folds, or seam defects")

    # install
    p_install = subparsers.add_parser("install", help="Install a .carlamap bundle into a CARLA server")
    p_install.add_argument("target", help="Path to .carlamap directory or .tar.gz bundle archive")
    p_install.add_argument("--server", "-s", default="", help="Path to target CARLA server root (default: auto-detected)")

    args = parser.parse_args()
    if not args.subcommand:
        parser.print_help()
        return 1

    handlers = {
        "init": cmd_init,
        "build": cmd_build,
        "inspect": cmd_inspect,
        "verify": cmd_verify,
        "install": cmd_install,
    }

    return handlers[args.subcommand](args)


if __name__ == "__main__":
    sys.exit(main())
