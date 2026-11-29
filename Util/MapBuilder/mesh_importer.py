#!/usr/bin/env python3
"""
Multi-Format 3D Mesh Importer for CARLA Map Maker.

Supports Wavefront OBJ (.obj) and glTF 2.0 (.gltf, .glb) models — including
scene/node transform hierarchies, interleaved bufferViews, Draco mesh compression
(KHR_draco_mesh_compression), Basis Universal KTX2 textures (KHR_texture_basisu),
UV texture transforms (KHR_texture_transform), and embedded PBR materials/textures.

Parses vertices, normals, UVs, and vertex colors, performs coordinate
transformations, splits sub-meshes by semantic naming or material rules
(Roads, Sidewalks, Buildings, Terrain, Walls, etc.), and packs them into
binary .cmesh layers with Chaos physics collision and ground-truth semantics.
"""

from __future__ import annotations

import base64
import fnmatch
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
from typing import Any, Sequence

import numpy as np

try:
    from Util.MapBuilder.cmesh import write_cmesh_file
except ImportError:
    from cmesh import write_cmesh_file


class MeshSubpart:
    """Represents a discrete sub-mesh extracted from a 3D model."""

    def __init__(self, name: str, material: str = ""):
        self.name = name
        self.material = material
        self.vertices: list[tuple[float, float, float]] = []
        self.triangles: list[tuple[int, int, int]] = []
        self.normals: list[tuple[float, float, float]] = []
        self.uvs: list[tuple[float, float]] = []
        self.colors: list[tuple[int, int, int, int]] = []
        self.semantic_label: str = "Roads"
        self.material_preset: str = "road_asphalt"
        self.enable_collision: bool = True
        self.double_sided: bool = False
        # Optional PBR scalar/color parameters for carla-map.json material_params
        self.material_params: dict[str, Any] = {}
        # Optional extracted raw texture bytes keyed by slot ("albedo", "normal", "roughness")
        # Value is (extension_without_dot, raw_image_bytes)
        self.extracted_textures: dict[str, tuple[str, bytes]] = {}


DEFAULT_SEMANTIC_RULES = [
    {"pattern": "*road*", "label": "Roads", "material": "road_asphalt", "collision": True},
    {"pattern": "*street*", "label": "Roads", "material": "road_asphalt", "collision": True},
    {"pattern": "*asphalt*", "label": "Roads", "material": "road_asphalt", "collision": True},
    {"pattern": "*highway*", "label": "Roads", "material": "road_asphalt", "collision": True},
    {"pattern": "*sidewalk*", "label": "Sidewalks", "material": "sidewalk_concrete", "collision": True},
    {"pattern": "*walkway*", "label": "Sidewalks", "material": "sidewalk_concrete", "collision": True},
    {"pattern": "*pavement*", "label": "Sidewalks", "material": "sidewalk_concrete", "collision": True},
    {"pattern": "*curb*", "label": "Sidewalks", "material": "sidewalk_concrete", "collision": True},
    {"pattern": "*building*", "label": "Buildings", "material": "building_brick", "collision": True},
    {"pattern": "*house*", "label": "Buildings", "material": "building_brick", "collision": True},
    {"pattern": "*facade*", "label": "Buildings", "material": "building_concrete", "collision": True},
    {"pattern": "*wall*", "label": "Walls", "material": "wall_concrete", "collision": True},
    {"pattern": "*fence*", "label": "Fences", "material": "wall_concrete", "collision": True},
    {"pattern": "*barrier*", "label": "GuardRail", "material": "metal", "collision": True},
    {"pattern": "*guardrail*", "label": "GuardRail", "material": "metal", "collision": True},
    {"pattern": "*pole*", "label": "Poles", "material": "metal", "collision": True},
    {"pattern": "*lamp*", "label": "Poles", "material": "metal", "collision": True},
    {"pattern": "*tree*", "label": "Vegetation", "material": "wood", "collision": True},
    {"pattern": "*foliage*", "label": "Vegetation", "material": "grass", "collision": False},
    {"pattern": "*veg*", "label": "Vegetation", "material": "grass", "collision": False},
    {"pattern": "*terrain*", "label": "Terrain", "material": "grass", "collision": True},
    {"pattern": "*ground*", "label": "Terrain", "material": "grass", "collision": True},
    {"pattern": "*grass*", "label": "Terrain", "material": "grass", "collision": True},
    {"pattern": "*dirt*", "label": "Terrain", "material": "dirt", "collision": True},
]


def classify_submesh(
    name: str,
    material: str = "",
    custom_rules: Sequence[dict[str, Any]] | None = None,
    default_label: str = "Roads",
    default_material: str = "road_asphalt",
    default_collision: bool = True,
) -> tuple[str, str, bool]:
    """Matches a sub-mesh name/material against semantic rules to determine label, material, and collision."""
    rules = list(custom_rules or []) + DEFAULT_SEMANTIC_RULES

    combined_key = f"{name} {material}".lower()
    for rule in rules:
        pat = rule.get("pattern", "").lower()
        if fnmatch.fnmatch(name.lower(), pat) or fnmatch.fnmatch(material.lower(), pat) or fnmatch.fnmatch(combined_key, pat):
            label = rule.get("label", default_label)
            mat_preset = rule.get("material", default_material)
            col = bool(rule.get("collision", default_collision))
            return label, mat_preset, col

    return default_label, default_material, default_collision


def parse_obj_file(
    filepath: str | Path,
    scale: float = 1.0,
    swap_yz: bool = False,
    flip_winding: bool = False,
) -> list[MeshSubpart]:
    """
    Parses a Wavefront OBJ file, splitting sub-meshes by object 'o', group 'g', or material 'usemtl'.
    """
    path = Path(filepath)
    raw_verts: list[tuple[float, float, float]] = []
    raw_norms: list[tuple[float, float, float]] = []
    raw_uvs: list[tuple[float, float]] = []

    subparts: dict[str, MeshSubpart] = {}
    current_part_name = path.stem
    current_mat = ""
    current_subpart = MeshSubpart(current_part_name, current_mat)
    subparts[current_part_name] = current_subpart

    dedup_maps: dict[str, dict[tuple[int, int | None, int | None], int]] = {current_part_name: {}}

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        tokens = line.split()
        tag = tokens[0]

        if tag == "v" and len(tokens) >= 4:
            x, y, z = float(tokens[1]) * scale, float(tokens[2]) * scale, float(tokens[3]) * scale
            if swap_yz:
                y, z = z, y
            raw_verts.append((x, y, z))

        elif tag == "vn" and len(tokens) >= 4:
            nx, ny, nz = float(tokens[1]), float(tokens[2]), float(tokens[3])
            if swap_yz:
                ny, nz = nz, ny
            raw_norms.append((nx, ny, nz))

        elif tag == "vt" and len(tokens) >= 3:
            u, v = float(tokens[1]), float(tokens[2])
            raw_uvs.append((u, v))

        elif tag in ("o", "g"):
            new_name = tokens[1] if len(tokens) > 1 else path.stem
            current_part_name = new_name
            if current_part_name not in subparts:
                subparts[current_part_name] = MeshSubpart(current_part_name, current_mat)
                dedup_maps[current_part_name] = {}
            current_subpart = subparts[current_part_name]

        elif tag == "usemtl" and len(tokens) > 1:
            current_mat = tokens[1]
            if len(current_subpart.triangles) > 0:
                mat_part_name = f"{current_part_name}_{current_mat}"
                current_part_name = mat_part_name
                if current_part_name not in subparts:
                    subparts[current_part_name] = MeshSubpart(current_part_name, current_mat)
                    dedup_maps[current_part_name] = {}
                current_subpart = subparts[current_part_name]
            else:
                current_subpart.material = current_mat

        elif tag == "f" and len(tokens) >= 4:
            face_verts: list[tuple[int, int | None, int | None]] = []
            for face_tok in tokens[1:]:
                parts = face_tok.split("/")
                v_idx = int(parts[0]) - 1 if parts[0] else 0
                if v_idx < 0:
                    v_idx = len(raw_verts) + v_idx + 1

                vt_idx = int(parts[1]) - 1 if len(parts) > 1 and parts[1] else None
                if vt_idx is not None and vt_idx < 0:
                    vt_idx = len(raw_uvs) + vt_idx + 1

                vn_idx = int(parts[2]) - 1 if len(parts) > 2 and parts[2] else None
                if vn_idx is not None and vn_idx < 0:
                    vn_idx = len(raw_norms) + vn_idx + 1

                face_verts.append((v_idx, vt_idx, vn_idx))

            dedup = dedup_maps[current_part_name]
            for i in range(1, len(face_verts) - 1):
                poly_indices = [face_verts[0], face_verts[i], face_verts[i + 1]]
                if flip_winding:
                    poly_indices[1], poly_indices[2] = poly_indices[2], poly_indices[1]

                tri_indices: list[int] = []
                for vert_key in poly_indices:
                    if vert_key in dedup:
                        tri_indices.append(dedup[vert_key])
                    else:
                        new_local_idx = len(current_subpart.vertices)
                        v_i, vt_i, vn_i = vert_key
                        current_subpart.vertices.append(raw_verts[v_i])

                        if vn_i is not None and vn_i < len(raw_norms):
                            current_subpart.normals.append(raw_norms[vn_i])
                        else:
                            current_subpart.normals.append((0.0, 0.0, 1.0))

                        if vt_i is not None and vt_i < len(raw_uvs):
                            current_subpart.uvs.append(raw_uvs[vt_i])
                        else:
                            current_subpart.uvs.append((0.0, 0.0))

                        dedup[vert_key] = new_local_idx
                        tri_indices.append(new_local_idx)

                current_subpart.triangles.append((tri_indices[0], tri_indices[1], tri_indices[2]))

    return [sp for sp in subparts.values() if len(sp.vertices) > 0 and len(sp.triangles) > 0]


# =============================================================================
# glTF 2.0 / GLB Decoding Helpers (Hierarchy, Strides, Draco, KTX2, PBR)
# =============================================================================

_GLTF_COMP_DTYPE: dict[int, tuple[str, int]] = {
    5120: ("<i1", 1),  # BYTE
    5121: ("<u1", 1),  # UNSIGNED_BYTE
    5122: ("<i2", 2),  # SHORT
    5123: ("<u2", 2),  # UNSIGNED_SHORT
    5125: ("<u4", 4),  # UNSIGNED_INT
    5126: ("<f4", 4),  # FLOAT
}

_GLTF_TYPE_COMPONENTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _read_gltf_accessor(
    gltf_dict: dict[str, Any],
    bin_buffers: list[bytes],
    acc_idx: int,
) -> np.ndarray:
    """Reads a glTF accessor into a numpy array, honoring byteStride and normalization."""
    acc = gltf_dict["accessors"][acc_idx]
    count = int(acc["count"])
    comp_type = int(acc["componentType"])
    type_str = acc["type"]
    n_comp = _GLTF_TYPE_COMPONENTS[type_str]
    dtype_str, comp_size = _GLTF_COMP_DTYPE[comp_type]

    if "bufferView" not in acc:
        arr = np.zeros((count, n_comp) if n_comp > 1 else (count,), dtype=np.dtype(dtype_str))
        return arr

    bv = gltf_dict["bufferViews"][acc["bufferView"]]
    buf_data = bin_buffers[bv.get("buffer", 0)]
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    elem_bytes = n_comp * comp_size
    stride = int(bv.get("byteStride") or elem_bytes)

    dt = np.dtype(dtype_str)
    if stride == elem_bytes:
        raw = buf_data[start : start + count * elem_bytes]
        arr = np.frombuffer(raw, dtype=dt, count=count * n_comp)
        if n_comp > 1:
            arr = arr.reshape((count, n_comp))
    else:
        rows = []
        for i in range(count):
            off = start + i * stride
            rows.append(np.frombuffer(buf_data[off : off + elem_bytes], dtype=dt, count=n_comp))
        arr = np.stack(rows, axis=0) if rows else np.zeros((0, n_comp), dtype=dt)
        if n_comp == 1:
            arr = arr.reshape((count,))

    if acc.get("normalized", False) and comp_type != 5126:
        arr_f = arr.astype(np.float64)
        if comp_type == 5120:
            arr_f = np.maximum(arr_f / 127.0, -1.0)
        elif comp_type == 5121:
            arr_f = arr_f / 255.0
        elif comp_type == 5122:
            arr_f = np.maximum(arr_f / 32767.0, -1.0)
        elif comp_type == 5123:
            arr_f = arr_f / 65535.0
        return arr_f

    return arr


def _node_local_matrix(node: dict[str, Any]) -> np.ndarray:
    """Computes a glTF node's 4x4 local transform matrix (standard column-vector form)."""
    if "matrix" in node:
        # glTF stores 4x4 matrices in column-major order
        return np.array(node["matrix"], dtype=np.float64).reshape((4, 4), order="F")

    t = node.get("translation", [0.0, 0.0, 0.0])
    r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])  # [x, y, z, w]
    s = node.get("scale", [1.0, 1.0, 1.0])

    x, y, z, w = float(r[0]), float(r[1]), float(r[2]), float(r[3])
    rot = np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w), 0.0],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w), 0.0],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)

    scale_m = np.diag([float(s[0]), float(s[1]), float(s[2]), 1.0])
    trans_m = np.eye(4, dtype=np.float64)
    trans_m[0, 3], trans_m[1, 3], trans_m[2, 3] = float(t[0]), float(t[1]), float(t[2])
    return trans_m @ rot @ scale_m


def _collect_gltf_mesh_instances(gltf_dict: dict[str, Any]) -> list[tuple[int, np.ndarray, str]]:
    """
    Traverses glTF scenes/nodes to collect (mesh_index, world_matrix_4x4, node_name) pairs.
    Falls back to identity-transformed meshes if no scene/nodes are present.
    """
    nodes = gltf_dict.get("nodes", [])
    scenes = gltf_dict.get("scenes", [])
    meshes = gltf_dict.get("meshes", [])

    if not nodes:
        return [(i, np.eye(4, dtype=np.float64), m.get("name") or f"Mesh_{i}") for i, m in enumerate(meshes)]

    scene_idx = int(gltf_dict.get("scene", 0))
    if scenes and 0 <= scene_idx < len(scenes):
        root_indices = list(scenes[scene_idx].get("nodes", []))
    else:
        child_set: set[int] = set()
        for nd in nodes:
            child_set.update(nd.get("children", []))
        root_indices = [i for i in range(len(nodes)) if i not in child_set]

    instances: list[tuple[int, np.ndarray, str]] = []

    def _visit(node_idx: int, parent_mat: np.ndarray) -> None:
        if node_idx < 0 or node_idx >= len(nodes):
            return
        nd = nodes[node_idx]
        world_mat = parent_mat @ _node_local_matrix(nd)
        if "mesh" in nd:
            m_idx = int(nd["mesh"])
            m_name = nd.get("name") or (meshes[m_idx].get("name") if 0 <= m_idx < len(meshes) else None) or f"Node{node_idx}_Mesh{m_idx}"
            instances.append((m_idx, world_mat, m_name))
        for c_idx in nd.get("children", []):
            _visit(int(c_idx), world_mat)

    eye = np.eye(4, dtype=np.float64)
    for r_idx in root_indices:
        _visit(int(r_idx), eye)

    # If scenes had no mesh nodes at all, fall back to raw meshes list
    if not instances and meshes:
        return [(i, eye, m.get("name") or f"Mesh_{i}") for i, m in enumerate(meshes)]

    return instances


def _decode_ktx2_to_png(ktx2_bytes: bytes) -> bytes | None:
    """
    Transcodes a KTX2 / Basis Universal texture (KHR_texture_basisu) into a PNG image
    using `basisu` (basis_universal) or `ktx` (KTX-Software) if installed.
    """
    basisu_bin = shutil.which("basisu")
    ktx_bin = shutil.which("ktx")

    if basisu_bin:
        with tempfile.TemporaryDirectory(prefix="carla_ktx2_") as td:
            td_path = Path(td)
            in_path = td_path / "tex.ktx2"
            in_path.write_bytes(ktx2_bytes)
            res = subprocess.run(
                [basisu_bin, "-unpack", "-file", str(in_path), "-output_path", td, "-no_ktx"],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                # Prefer level 0 RGBA PNG output
                candidates = (
                    sorted(td_path.glob("tex*rgba*level_0*.png"))
                    or sorted(td_path.glob("tex*level_0*.png"))
                    or sorted(td_path.glob("tex*rgba*.png"))
                    or sorted(td_path.glob("tex*.png"))
                )
                if candidates:
                    return candidates[0].read_bytes()

    if ktx_bin:
        with tempfile.TemporaryDirectory(prefix="carla_ktx2_") as td:
            td_path = Path(td)
            in_path = td_path / "tex.ktx2"
            out_path = td_path / "tex.png"
            in_path.write_bytes(ktx2_bytes)
            res = subprocess.run(
                [ktx_bin, "extract", "--level", "0", str(in_path), str(out_path)],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and out_path.is_file():
                return out_path.read_bytes()

    return None


def _extract_gltf_image(
    gltf_dict: dict[str, Any],
    bin_buffers: list[bytes],
    gltf_dir: Path,
    texture_index: int,
    image_cache: dict[int, tuple[str, bytes] | None],
) -> tuple[str, bytes] | None:
    """Extracts and (if KTX2) decodes the image referenced by a glTF texture index."""
    textures = gltf_dict.get("textures", [])
    images = gltf_dict.get("images", [])
    if texture_index < 0 or texture_index >= len(textures):
        return None

    tex_obj = textures[texture_index]
    img_idx = tex_obj.get("source")
    if img_idx is None:
        basisu_ext = tex_obj.get("extensions", {}).get("KHR_texture_basisu")
        if basisu_ext and "source" in basisu_ext:
            img_idx = basisu_ext["source"]
    if img_idx is None or img_idx < 0 or img_idx >= len(images):
        return None

    img_idx = int(img_idx)
    if img_idx in image_cache:
        return image_cache[img_idx]

    img_obj = images[img_idx]
    mime = (img_obj.get("mimeType") or "").lower()
    raw_bytes: bytes | None = None

    if "bufferView" in img_obj:
        bv = gltf_dict["bufferViews"][int(img_obj["bufferView"])]
        buf_data = bin_buffers[bv.get("buffer", 0)]
        off = bv.get("byteOffset", 0)
        raw_bytes = buf_data[off : off + bv["byteLength"]]
    elif "uri" in img_obj:
        uri = str(img_obj["uri"])
        if uri.startswith("data:"):
            header, b64_str = uri.split(",", 1)
            if not mime and ";" in header:
                mime = header.split(":", 1)[1].split(";", 1)[0].lower()
            raw_bytes = base64.b64decode(b64_str)
        else:
            img_file = (gltf_dir / uri).resolve()
            if img_file.is_file():
                raw_bytes = img_file.read_bytes()
                if not mime:
                    ext = img_file.suffix.lower()
                    if ext == ".png":
                        mime = "image/png"
                    elif ext in (".jpg", ".jpeg"):
                        mime = "image/jpeg"
                    elif ext == ".ktx2":
                        mime = "image/ktx2"

    result: tuple[str, bytes] | None = None
    if raw_bytes:
        is_ktx2 = (mime == "image/ktx2") or raw_bytes[:12] == b"\xabKTX 20\xbb\r\n\x1a\n"
        if is_ktx2:
            png_bytes = _decode_ktx2_to_png(raw_bytes)
            if png_bytes:
                result = ("png", png_bytes)
        elif mime == "image/png" or raw_bytes[:8] == b"\x89PNG\r\n\x1a\n":
            result = ("png", raw_bytes)
        elif mime in ("image/jpeg", "image/jpg") or raw_bytes[:2] == b"\xff\xd8":
            result = ("jpg", raw_bytes)
        else:
            # Attempt Pillow conversion to PNG for other formats (e.g. WebP)
            try:
                import io
                from PIL import Image
                im = Image.open(io.BytesIO(raw_bytes))
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                result = ("png", buf.getvalue())
            except Exception:
                result = None

    image_cache[img_idx] = result
    return result


def _apply_khr_texture_transform(uvs: np.ndarray, tex_info: dict[str, Any]) -> np.ndarray:
    """Applies KHR_texture_transform (offset, scale, rotation) to UV coordinates if present."""
    ext = tex_info.get("extensions", {}).get("KHR_texture_transform")
    if not ext or uvs.size == 0:
        return uvs

    offset = ext.get("offset", [0.0, 0.0])
    scale = ext.get("scale", [1.0, 1.0])
    rot = float(ext.get("rotation", 0.0))

    u = uvs[:, 0] * float(scale[0])
    v = uvs[:, 1] * float(scale[1])
    if abs(rot) > 1e-8:
        c, s = math.cos(rot), math.sin(rot)
        u_rot = c * u + s * v
        v_rot = -s * u + c * v
        u, v = u_rot, v_rot
    u = u + float(offset[0])
    v = v + float(offset[1])
    return np.stack([u, v], axis=1)


def _decode_draco_primitive(
    gltf_dict: dict[str, Any],
    bin_buffers: list[bytes],
    prim: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """
    Decodes a KHR_draco_mesh_compression glTF primitive via DracoPy.
    Returns (positions Nx3, faces Mx3, normals Nx3|None, uvs Nx2|None, colors Nx4|None).
    """
    try:
        import DracoPy
    except ImportError as exc:
        raise RuntimeError(
            "GLB/glTF uses KHR_draco_mesh_compression, which requires 'DracoPy' "
            "(install with: pip install DracoPy)."
        ) from exc

    d_ext = prim["extensions"]["KHR_draco_mesh_compression"]
    bv = gltf_dict["bufferViews"][int(d_ext["bufferView"])]
    buf_data = bin_buffers[bv.get("buffer", 0)]
    off = bv.get("byteOffset", 0)
    raw = buf_data[off : off + bv["byteLength"]]

    mesh = DracoPy.decode(raw)
    positions = np.asarray(mesh.points, dtype=np.float64).reshape((-1, 3))
    faces = np.asarray(mesh.faces, dtype=np.int32).reshape((-1, 3))

    normals_raw = getattr(mesh, "normals", None)
    normals = None
    if normals_raw is not None and len(normals_raw) == len(positions):
        normals = np.asarray(normals_raw, dtype=np.float64).reshape((-1, 3))

    uv_raw = getattr(mesh, "tex_coord", None)
    uvs = None
    if uv_raw is not None and len(uv_raw) == len(positions):
        uvs = np.asarray(uv_raw, dtype=np.float64).reshape((-1, 2))

    colors_raw = getattr(mesh, "colors", None)
    colors = None
    if colors_raw is not None and len(colors_raw) == len(positions):
        col_arr = np.asarray(colors_raw)
        if col_arr.ndim == 2 and col_arr.shape[1] == 3:
            alpha = np.full((len(col_arr), 1), 255, dtype=np.uint8)
            colors = np.concatenate([col_arr.astype(np.uint8), alpha], axis=1)
        elif col_arr.ndim == 2 and col_arr.shape[1] >= 4:
            colors = col_arr[:, :4].astype(np.uint8)

    return positions, faces, normals, uvs, colors


def parse_gltf_file(
    filepath: str | Path,
    scale: float = 1.0,
    apply_node_transforms: bool = True,
    convert_yup_to_carla_zup: bool = False,
    extract_materials: bool = True,
) -> list[MeshSubpart]:
    """
    Parses a glTF 2.0 (.gltf or .glb) file, traversing its node hierarchy and
    extracting primitives (uncompressed or Draco-compressed) and embedded PBR
    materials/textures (PNG, JPEG, KTX2/BasisU) into MeshSubparts.

    When ``convert_yup_to_carla_zup`` is True, converts right-handed glTF ENU Y-up
    (+X East, +Y Up, +Z South) into CARLA left-handed Z-up (+X East, +Y South, +Z Up)
    via ``(x, y, z)_carla = (x, z, y)_gltf`` (preserving outward UE clockwise winding).
    """
    path = Path(filepath)
    is_glb = path.suffix.lower() == ".glb"

    data = path.read_bytes()
    bin_buffers: list[bytes] = []

    if is_glb:
        if len(data) < 12:
            raise ValueError(f"GLB file too short: {len(data)} bytes")
        magic, version, length = struct.unpack("<III", data[:12])
        if magic != 0x46546C67:  # 'glTF'
            raise ValueError(f"Invalid GLB magic: 0x{magic:08X}")

        offset = 12
        json_bytes = b""
        while offset < length:
            chunk_len, chunk_type = struct.unpack("<II", data[offset : offset + 8])
            offset += 8
            chunk_data = data[offset : offset + chunk_len]
            offset += chunk_len
            if chunk_type == 0x4E4F534A:  # 'JSON'
                json_bytes = chunk_data
            elif chunk_type == 0x004E4942:  # 'BIN'
                bin_buffers.append(chunk_data)

        gltf_dict = json.loads(json_bytes.decode("utf-8"))
    else:
        gltf_dict = json.loads(data.decode("utf-8"))
        for buf_info in gltf_dict.get("buffers", []):
            uri = buf_info.get("uri", "")
            if uri.startswith("data:"):
                b64_str = uri.split(",", 1)[1]
                bin_buffers.append(base64.b64decode(b64_str))
            else:
                bin_buffers.append((path.parent / uri).read_bytes())

    meshes = gltf_dict.get("meshes", [])
    materials = gltf_dict.get("materials", [])
    image_cache: dict[int, tuple[str, bytes] | None] = {}

    if apply_node_transforms:
        mesh_instances = _collect_gltf_mesh_instances(gltf_dict)
    else:
        eye = np.eye(4, dtype=np.float64)
        mesh_instances = [(i, eye, m.get("name") or f"Mesh_{i}") for i, m in enumerate(meshes)]

    subparts: list[MeshSubpart] = []

    for inst_idx, (mesh_idx, world_mat, inst_name) in enumerate(mesh_instances):
        if mesh_idx < 0 or mesh_idx >= len(meshes):
            continue
        mesh = meshes[mesh_idx]
        mesh_name = mesh.get("name") or inst_name or f"{path.stem}_{inst_idx}"

        linear_3x3 = world_mat[:3, :3]
        det3 = float(np.linalg.det(linear_3x3))
        if abs(det3) > 1e-12:
            normal_mat = np.linalg.inv(linear_3x3).T
        else:
            normal_mat = np.eye(3, dtype=np.float64)
        flip_for_negative_det = det3 < 0.0

        prims = mesh.get("primitives", [])
        for prim_idx, prim in enumerate(prims):
            mode = int(prim.get("mode", 4))
            if mode != 4:  # TRIANGLES only
                continue

            attrs = prim.get("attributes", {})
            has_draco = "KHR_draco_mesh_compression" in prim.get("extensions", {})
            if "POSITION" not in attrs and not has_draco:
                continue

            if has_draco:
                pos_arr, faces_arr, norm_arr, uv_arr, col_arr = _decode_draco_primitive(
                    gltf_dict, bin_buffers, prim
                )
            else:
                pos_arr = _read_gltf_accessor(gltf_dict, bin_buffers, attrs["POSITION"]).astype(np.float64)
                if pos_arr.ndim == 1:
                    pos_arr = pos_arr.reshape((-1, 3))

                norm_arr = None
                if "NORMAL" in attrs:
                    norm_arr = _read_gltf_accessor(gltf_dict, bin_buffers, attrs["NORMAL"]).astype(np.float64)
                    if norm_arr.ndim == 1:
                        norm_arr = norm_arr.reshape((-1, 3))

                uv_arr = None
                if "TEXCOORD_0" in attrs:
                    uv_arr = _read_gltf_accessor(gltf_dict, bin_buffers, attrs["TEXCOORD_0"]).astype(np.float64)
                    if uv_arr.ndim == 1:
                        uv_arr = uv_arr.reshape((-1, 2))

                col_arr = None
                if "COLOR_0" in attrs:
                    raw_col = _read_gltf_accessor(gltf_dict, bin_buffers, attrs["COLOR_0"])
                    if raw_col.dtype.kind == "f":
                        raw_col = np.clip(raw_col * 255.0, 0.0, 255.0).astype(np.uint8)
                    else:
                        raw_col = raw_col.astype(np.uint8)
                    if raw_col.ndim == 2 and raw_col.shape[1] == 3:
                        alpha = np.full((len(raw_col), 1), 255, dtype=np.uint8)
                        col_arr = np.concatenate([raw_col, alpha], axis=1)
                    elif raw_col.ndim == 2 and raw_col.shape[1] >= 4:
                        col_arr = raw_col[:, :4]

                if "indices" in prim:
                    idx_arr = _read_gltf_accessor(gltf_dict, bin_buffers, prim["indices"]).astype(np.int32).reshape((-1,))
                else:
                    idx_arr = np.arange(len(pos_arr), dtype=np.int32)
                n_tris = len(idx_arr) // 3
                faces_arr = idx_arr[: n_tris * 3].reshape((n_tris, 3))

            if len(pos_arr) == 0 or len(faces_arr) == 0:
                continue

            # Apply node world transform in glTF space
            if apply_node_transforms and not np.allclose(world_mat, np.eye(4)):
                rot_scale = np.ascontiguousarray(world_mat[:3, :3], dtype=np.float64)
                trans = np.ascontiguousarray(world_mat[:3, 3], dtype=np.float64)
                pos_arr = np.einsum("ij,kj->ik", pos_arr, rot_scale) + trans
                if norm_arr is not None:
                    nmat = np.ascontiguousarray(normal_mat, dtype=np.float64)
                    norm_arr = np.einsum("ij,kj->ik", norm_arr, nmat)
                    n_lens = np.linalg.norm(norm_arr, axis=1, keepdims=True)
                    n_lens = np.where(n_lens > 1e-8, n_lens, 1.0)
                    norm_arr = norm_arr / n_lens

            if scale != 1.0:
                pos_arr = pos_arr * float(scale)

            # Optional glTF Y-up ENU -> CARLA Z-up left-handed conversion:
            # (+X East, +Y Up, +Z South) -> (+X East, +Y South, +Z Up)
            if convert_yup_to_carla_zup:
                pos_arr = pos_arr[:, [0, 2, 1]]
                if norm_arr is not None:
                    norm_arr = norm_arr[:, [0, 2, 1]]

            if flip_for_negative_det:
                faces_arr = faces_arr[:, [0, 2, 1]]

            mat_name = ""
            mat_params: dict[str, Any] = {}
            extracted_textures: dict[str, tuple[str, bytes]] = {}
            double_sided = False

            if extract_materials and "material" in prim:
                mat_idx = int(prim["material"])
                if 0 <= mat_idx < len(materials):
                    mat_obj = materials[mat_idx]
                    mat_name = mat_obj.get("name", f"mat_{mat_idx}")
                    double_sided = bool(mat_obj.get("doubleSided", False))
                    pbr = mat_obj.get("pbrMetallicRoughness", {})

                    bcf = pbr.get("baseColorFactor")
                    if bcf and len(bcf) >= 3:
                        mat_params["base_color"] = [
                            int(round(max(0.0, min(1.0, float(bcf[0]))) * 255)),
                            int(round(max(0.0, min(1.0, float(bcf[1]))) * 255)),
                            int(round(max(0.0, min(1.0, float(bcf[2]))) * 255)),
                        ]
                    if "roughnessFactor" in pbr:
                        mat_params["roughness"] = float(pbr["roughnessFactor"])
                    if "metallicFactor" in pbr:
                        mat_params["metallic"] = float(pbr["metallicFactor"])

                    bct = pbr.get("baseColorTexture")
                    if bct and "index" in bct:
                        if uv_arr is not None:
                            uv_arr = _apply_khr_texture_transform(uv_arr, bct)
                        img_res = _extract_gltf_image(
                            gltf_dict, bin_buffers, path.parent, int(bct["index"]), image_cache
                        )
                        if img_res is not None:
                            extracted_textures["albedo"] = img_res
                            # Keep white base tint so texture colors are not darkened
                            mat_params.setdefault("base_color", [255, 255, 255])

                    nt = mat_obj.get("normalTexture")
                    if nt and "index" in nt:
                        img_res = _extract_gltf_image(
                            gltf_dict, bin_buffers, path.parent, int(nt["index"]), image_cache
                        )
                        if img_res is not None:
                            extracted_textures["normal"] = img_res

                    mrt = pbr.get("metallicRoughnessTexture")
                    if mrt and "index" in mrt:
                        img_res = _extract_gltf_image(
                            gltf_dict, bin_buffers, path.parent, int(mrt["index"]), image_cache
                        )
                        if img_res is not None:
                            extracted_textures["roughness"] = img_res

            suffix = f"_{prim_idx}" if len(prims) > 1 else ""
            if len(mesh_instances) > 1:
                subpart_name = f"{mesh_name}_inst{inst_idx}{suffix}"
            else:
                subpart_name = f"{mesh_name}{suffix}"

            subpart = MeshSubpart(subpart_name, mat_name)
            subpart.vertices = [tuple(map(float, row)) for row in pos_arr]
            subpart.triangles = [tuple(map(int, row)) for row in faces_arr]
            if norm_arr is not None:
                subpart.normals = [tuple(map(float, row)) for row in norm_arr]
            if uv_arr is not None:
                subpart.uvs = [tuple(map(float, row)) for row in uv_arr]
            if col_arr is not None:
                subpart.colors = [tuple(map(int, row)) for row in col_arr]
            subpart.double_sided = double_sided
            subpart.material_params = mat_params
            subpart.extracted_textures = extracted_textures

            subparts.append(subpart)

    return subparts


def write_subpart_textures(
    subpart: MeshSubpart,
    textures_dir: Path,
    prefix: str,
    rel_textures_dir: str = "Textures",
) -> dict[str, Any]:
    """
    Writes any extracted textures from a MeshSubpart to textures_dir and returns
    a material_params dict ready for carla-map.json.
    """
    mat_params = dict(subpart.material_params)
    if not subpart.extracted_textures:
        return mat_params

    textures_dir.mkdir(parents=True, exist_ok=True)
    slot_to_key = {
        "albedo": "albedo_texture_path",
        "normal": "normal_texture_path",
        "roughness": "roughness_texture_path",
    }
    for slot, (ext, raw_bytes) in subpart.extracted_textures.items():
        param_key = slot_to_key.get(slot)
        if not param_key or not raw_bytes:
            continue
        clean_prefix = re.sub(r"[^\w\-.]", "_", prefix)
        tex_filename = f"{clean_prefix}_{slot}.{ext}"
        (textures_dir / tex_filename).write_bytes(raw_bytes)
        mat_params[param_key] = f"{rel_textures_dir}/{tex_filename}"

    return mat_params


def import_and_pack_custom_meshes(
    model_paths: Sequence[str | Path],
    output_dir: str | Path,
    custom_rules: Sequence[dict[str, Any]] | None = None,
    scale: float = 1.0,
    textures_dir: str | Path | None = None,
    default_semantic_label: str = "Roads",
    default_material_preset: str = "road_asphalt",
    convert_gltf_yup_to_carla_zup: bool = False,
) -> list[dict[str, Any]]:
    """
    Imports all 3D mesh files (.obj, .gltf, .glb), splits sub-meshes, applies
    semantic classification, extracts embedded textures (if textures_dir is given),
    writes .cmesh binary files to output_dir, and returns layer declarations
    suitable for carla-map.json.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tex_out_path = Path(textures_dir) if textures_dir is not None else out_path.parent / "Textures"

    layer_declarations: list[dict[str, Any]] = []

    for m_path in model_paths:
        path = Path(m_path)
        ext = path.suffix.lower()

        subparts: list[MeshSubpart] = []
        if ext == ".obj":
            subparts = parse_obj_file(path, scale=scale)
        elif ext in (".gltf", ".glb"):
            subparts = parse_gltf_file(
                path,
                scale=scale,
                convert_yup_to_carla_zup=convert_gltf_yup_to_carla_zup,
            )
        else:
            raise ValueError(f"Unsupported 3D mesh format: '{ext}'. Supported: .obj, .gltf, .glb")

        for sp in subparts:
            label, mat_preset, collision = classify_submesh(
                sp.name,
                sp.material,
                custom_rules,
                default_label=default_semantic_label,
                default_material=default_material_preset,
            )
            sp.semantic_label = label
            sp.material_preset = mat_preset
            sp.enable_collision = collision

            clean_layer_name = re.sub(r"[^\w\-.]", "_", sp.name)
            cmesh_filename = f"{clean_layer_name}.cmesh"
            cmesh_filepath = out_path / cmesh_filename

            write_cmesh_file(
                cmesh_filepath,
                vertices=sp.vertices,
                triangles=sp.triangles,
                normals=sp.normals if sp.normals else None,
                uvs=sp.uvs if sp.uvs else None,
                colors=sp.colors if sp.colors else None,
            )

            mat_params = write_subpart_textures(sp, tex_out_path, prefix=clean_layer_name)
            if mat_params:
                mat_preset = "custom_pbr"

            layer_decl: dict[str, Any] = {
                "name": clean_layer_name,
                "mesh_file": f"Meshes/{cmesh_filename}",
                "semantic_label": label,
                "material_preset": mat_preset,
                "enable_collision": collision,
            }
            if mat_params:
                layer_decl["material_params"] = mat_params

            layer_declarations.append(layer_decl)

    return layer_declarations
