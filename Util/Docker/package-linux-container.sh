#!/usr/bin/env bash
set -euo pipefail

jobs=$1
maps=$2
dlss=$3
engine="${CARLA_UNREAL_ENGINE_PATH:?CARLA_UNREAL_ENGINE_PATH must be set}"

if [[ "$dlss" == disabled ]]; then
  export DLSS_SDK=disabled
else
  export DLSS_SDK="${HOME}/SDKs/DLSS"
  bash Util/SetupUtils/SetupDLSS.sh
fi

if [[ ! -x "$engine/Engine/Binaries/Linux/UnrealEditor" ]]; then
  echo "Building Unreal Engine (make controls its own parallelism)..."
  (cd "$engine" && ./Setup.sh && ./GenerateProjectFiles.sh && make)
fi
[[ -x "$engine/Engine/Binaries/Linux/UnrealEditor" && -x "$engine/Engine/Binaries/Linux/UnrealEditor-Cmd" ]] || {
  echo "Unreal Editor binaries are missing after engine build." >&2; exit 1;
}

echo "Configuring CARLA: ROS 2 ON, DLSS=$DLSS_SDK, maps=$maps"
cmake --preset Release \
  -DCARLA_UNREAL_ENGINE_PATH="$engine" \
  -DENABLE_ROS2=ON \
  -DBUILD_PYTHON_API=ON \
  -DCARLA_UNREAL_PACKAGE_BUILD_TYPE=Shipping \
  -DCARLA_UNREAL_PACKAGE_NO_COMPRESSION=OFF \
  -DCARLA_IGNORE_COOK_ERRORS=OFF \
  -DCARLA_DLSS_SDK_PATH="$DLSS_SDK" \
  -DCARLA_MAPS_TO_COOK="$maps"
echo "Building CARLA and Python API..."
cmake --build Build/Release --target carla-server carla-client carla-python-api carla-unreal-editor --parallel "$jobs"
echo "Cooking and packaging Shipping..."
bash Util/Docker/run-uat-logged.sh cmake --build Build/Release --target package --parallel "$jobs"

shopt -s nullglob
archives=(Build/Release/Package/Carla-*-Linux-Shipping.tar.gz)
packages=(Build/Release/Package/Carla-*-Linux-Shipping)
[[ ${#archives[@]} -eq 1 && ${#packages[@]} -eq 1 && -d "${packages[0]}" ]] || {
  echo "Expected exactly one Shipping archive and package directory." >&2; exit 1;
}
package="${packages[0]}"
[[ -x "$package/CarlaUnreal.sh" && -f "$package/VERSION" ]] || {
  echo "Packaged launcher or VERSION is missing." >&2; exit 1;
}
for file in pakchunk0-Linux.pak pakchunk0-Linux.ucas pakchunk0-Linux.utoc global.ucas global.utoc; do
  [[ -s "$package/CarlaUnreal/Content/Paks/$file" ]] || { echo "Missing or empty $file" >&2; exit 1; }
done
wheels=("$package"/PythonAPI/carla/dist/carla-*.whl)
[[ ${#wheels[@]} -gt 0 ]] || { echo "Packaged Python wheel is missing." >&2; exit 1; }
[[ -x "$package/CarlaUnreal/Binaries/Linux/CarlaUnreal-Linux-Shipping" ]] || {
  echo "Packaged Shipping binary is missing or not executable." >&2; exit 1;
}
[[ -f "$package/CarlaUnreal/Plugins/Carla/Binaries/Linux/libddsc.so.0" ]] || {
  echo "Packaged CycloneDDS library is missing." >&2; exit 1;
}
pak_dir="$package/CarlaUnreal/Content/Paks"
oldest=$(stat -c %Y "$pak_dir/pakchunk0-Linux.pak")
for file in pakchunk0-Linux.ucas pakchunk0-Linux.utoc; do
  modified=$(stat -c %Y "$pak_dir/$file")
  (( modified >= oldest - 600 && modified <= oldest + 600 )) || {
    echo "Package container timestamps differ by more than ten minutes." >&2; exit 1;
  }
done
listing=Build/Release/docker-package-iostore.log
"$engine/Engine/Binaries/Linux/UnrealPak" "$pak_dir/pakchunk0-Linux.utoc" -List > "$listing" 2>&1
IFS='+' read -r -a map_list <<< "$maps"
for map in "${map_list[@]}"; do
  grep -Fq "/${map#/Game/}.umap\"" "$listing" || {
    echo "Cooked map $map is missing from IoStore; see $listing." >&2; exit 1;
  }
done
gzip -t "${archives[0]}"
sha256sum "${archives[0]}"
echo "Shipping archive integrity verified: ${archives[0]}"
