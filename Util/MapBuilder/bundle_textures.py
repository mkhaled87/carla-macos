"""Keep carla-map.json texture references inside the portable bundle."""

from pathlib import Path
from typing import Any

TEXTURE_KEYS = ("albedo_texture_path", "normal_texture_path", "roughness_texture_path")


def normalize_bundle_texture_paths(
    manifest: dict[str, Any], bundle_dir: Path, *, relocate: bool = False
) -> tuple[bool, list[str]]:
    """Rewrite texture references as paths relative to bundle_dir.

    The server resolves relative paths against the installed bundle, so a
    relative manifest works on any machine and install location; an absolute
    path only works where it was written. With relocate, an absolute path
    that does not resolve inside the bundle (one recorded on the machine that
    built or installed it) is matched to the same file under the bundle's
    Textures/ directory.

    Returns whether the manifest changed, and a description of every
    reference that is not a file in the bundle (left unchanged).
    """
    bundle_dir = bundle_dir.resolve()
    changed = False
    missing: list[str] = []
    for layer in manifest.get("layers", []):
        params = layer.get("material_params") or {}
        for key in TEXTURE_KEYS:
            value = params.get(key)
            if not value:
                continue
            path = Path(value)
            candidate = (bundle_dir / path).resolve()
            in_bundle = candidate.is_relative_to(bundle_dir) and candidate.is_file()
            if not in_bundle and relocate and path.is_absolute() and "Textures" in path.parts:
                last = len(path.parts) - 1 - path.parts[::-1].index("Textures")
                candidate = bundle_dir.joinpath(*path.parts[last:]).resolve()
                in_bundle = candidate.is_relative_to(bundle_dir) and candidate.is_file()
            if not in_bundle:
                missing.append(f"layer {layer.get('name', '<unnamed>')!r}: {key} {value!r}")
                continue
            relative = candidate.relative_to(bundle_dir).as_posix()
            if relative != value:
                params[key] = relative
                changed = True
    return changed, missing
