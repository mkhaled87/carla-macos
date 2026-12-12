"""Repair the material inputs reported by the Linux SM6 cook.

Run with UnrealEditor-Cmd and the PythonScriptPlugin. The affected materials
live in the separately versioned CARLA content checkout.
"""

import os
from pathlib import Path

import unreal


ROOT = "/Game/Carla/Static/GenericMaterials/"
MATERIALS = {
    "building": ROOT + "00_LegacyMaterials/Building/BuildingMaterialMaster",
    "details": ROOT + "00_LegacyMaterials/Building/M_BuildDetailsMaster",
    "divider": ROOT + "00_MastersOpt/TextureDivider",
    "masker": ROOT + "00_MastersOpt/TextureMasker",
}
FLAT_NORMAL = ROOT + "000_Masters/Textures/T_Flat_n.T_Flat_n"
FLAT_ORM = ROOT + "000_Masters/Textures/T_Flat_orm.T_Flat_orm"
DANDELION = (
    "/Game/Carla/Static/Vegetation/PlantsAndFlowers/Materials/Dandelion/"
    "T_Dandelion_d.T_Dandelion_d"
)


def load_asset(path, asset_type):
    asset = unreal.load_asset(path)
    if not isinstance(asset, asset_type):
        raise RuntimeError(f"Expected {asset_type.__name__} at {path}")
    return asset


def find_sample(material, name):
    samples = [
        expression
        for expression in unreal.MaterialEditingLibrary.get_material_expressions(material)
        if expression.get_name() == name
        and isinstance(expression, unreal.MaterialExpressionTextureSampleParameter2D)
    ]
    if len(samples) != 1:
        raise RuntimeError(f"{material.get_path_name()}: expected one {name}")
    return samples[0]


def texture_path(node):
    texture = node.get_editor_property("texture")
    return texture.get_path_name() if texture else None


def main():
    materials = {
        key: load_asset(path, unreal.Material) for key, path in MATERIALS.items()
    }
    normal = load_asset(FLAT_NORMAL, unreal.Texture2D)
    dandelion = load_asset(DANDELION, unreal.Texture2D)

    texture_fixes = [
        ("building", "MaterialExpressionTextureSampleParameter2D_12", normal),
        ("divider", "MaterialExpressionTextureSampleParameter2D_0", dandelion),
        ("masker", "MaterialExpressionTextureSampleParameter2D_1", dandelion),
    ]
    changes = {}
    for key, name, replacement in texture_fixes:
        node = find_sample(materials[key], name)
        current = texture_path(node)
        if current not in (None, replacement.get_path_name()):
            raise RuntimeError(f"{MATERIALS[key]}: unexpected texture {current}")
        if current is None:
            changes.setdefault(key, []).append((node, "texture", replacement))

    node = find_sample(materials["details"], "MaterialExpressionTextureSampleParameter2D_2")
    if texture_path(node) != FLAT_ORM:
        raise RuntimeError(f"{MATERIALS['details']}: unexpected ORM texture {texture_path(node)}")
    sampler = node.get_editor_property("sampler_type")
    color = unreal.MaterialSamplerType.SAMPLERTYPE_COLOR
    linear = unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR
    if sampler not in (color, linear):
        raise RuntimeError(f"{MATERIALS['details']}: unexpected sampler {sampler}")
    if sampler == color:
        changes.setdefault("details", []).append((node, "sampler_type", linear))

    for key, edits in changes.items():
        material = materials[key]
        for node, prop, value in edits:
            node.set_editor_property(prop, value)
        unreal.MaterialEditingLibrary.recompile_material(material)
        if not unreal.EditorAssetLibrary.save_loaded_asset(material, only_if_is_dirty=False):
            raise RuntimeError(f"Failed to save {MATERIALS[key]}")
        unreal.log(f"RELEASE_MATERIAL_FIXED {MATERIALS[key]}")

    unreal.log(f"RELEASE_MATERIAL_REPAIR_COMPLETE changed={len(changes)}")


if __name__ == "__main__":
    main()
    result = os.environ.get("CARLA_RELEASE_MATERIAL_REPAIR_RESULT")
    if result:
        Path(result).write_text("ok\n", encoding="utf-8")
