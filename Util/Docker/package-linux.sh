#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Build a Linux Shipping package in the CARLA development container.

Usage: bash Util/Docker/package-linux.sh --engine /absolute/path/to/UnrealEngine [options]

  --engine PATH          Engine checkout (cloned if absent; GitHub access required)
  --jobs N               CARLA build parallelism (default: 8)
  --maps PATHS           '+'-separated Unreal map package paths
                         (default: Town10HD_Opt and OpenDriveMap)
  --no-dlss              Build without NVIDIA DLSS
  --ubuntu-distro VER    Development image Ubuntu version (default: 22.04)
  -h, --help             Show this help

Existing engine and content checkouts are never reset or updated. Fresh clones
default to the pinned revisions in CarlaSetup.sh (override with CARLA_UE5_REF
and CARLA_CONTENT_REF). Existing Shipping package output must be moved aside
before running this script. The development launcher uses host networking, the
NVIDIA runtime, and the Docker socket. Its fixed container name must not
already be in use.
EOF
}

engine="${CARLA_UNREAL_ENGINE_PATH:-}"
ue5_ref="${CARLA_UE5_REF:-e674858b867908a990a538d33aebb2ed5cbecbc0}"
content_ref="${CARLA_CONTENT_REF:-da08b01d7ffb13042a62536c02c32c07e448fac9}"
jobs=8
maps='/Game/Carla/Maps/Town10HD_Opt+/Game/Carla/Maps/OpenDriveMap'
dlss=enabled
distro=22.04
while (($#)); do
  case "$1" in
    --engine|--jobs|--maps|--ubuntu-distro)
      (($# >= 2)) || { echo "Missing value for $1" >&2; exit 2; }
      case "$1" in
        --engine) engine=$2 ;;
        --jobs) jobs=$2 ;;
        --maps) maps=$2 ;;
        --ubuntu-distro) distro=$2 ;;
      esac
      shift 2 ;;
    --no-dlss) dlss=disabled; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

[[ "$engine" = /* ]] || { echo "Specify an absolute engine path with --engine." >&2; exit 2; }
[[ "$(uname -s)" == Linux ]] || { echo "This workflow requires a Linux host." >&2; exit 1; }
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || { echo "--jobs must be a positive integer." >&2; exit 2; }
[[ "$distro" =~ ^[0-9]+[.][0-9]+$ ]] || { echo "Invalid Ubuntu version: $distro" >&2; exit 2; }
[[ -n "$maps" && "$maps" != *';'* && "$maps" != *Town15* ]] || {
  echo "Specify '+'-separated map package paths; Town15 is not cookable." >&2; exit 2;
}
IFS='+' read -r -a map_list <<< "$maps"
[[ "$maps" != +* && "$maps" != *+ && "$maps" != *++* ]] || { echo "Empty map in --maps." >&2; exit 2; }
for map in "${map_list[@]}"; do
  [[ "$map" == /Game/* ]] || { echo "Invalid Unreal map package: $map" >&2; exit 2; }
done

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$script_dir/../.." && pwd)"
content="$root/Unreal/CarlaUnreal/Content/Carla"
package_dir="$root/Build/Release/Package"
for cmd in docker git script flock; do
  command -v "$cmd" >/dev/null || { echo "Missing required command: $cmd" >&2; exit 1; }
done
git lfs version >/dev/null || { echo "Git LFS is required on the host." >&2; exit 1; }
docker info >/dev/null

for path in "$root" "$engine"; do
  [[ ! "$path" =~ [[:space:]:\*\?\[] ]] || {
    echo "The existing Docker scripts cannot safely handle spaces, colons, or glob characters in paths: $path" >&2
    exit 1
  }
done
mkdir -p "$root/Build"
exec 9>"$root/Build/.docker-package-linux.lock"
flock -n 9 || { echo "Another package-linux.sh is already running." >&2; exit 1; }
container="carla-development-ue5-$distro"
if docker container inspect "$container" >/dev/null 2>&1; then
  echo "Container $container already exists; stop or rename it before continuing." >&2
  exit 1
fi

# UAT archives over old files. Refuse rather than deleting or mixing releases.
if [[ -d "$package_dir" ]] && find "$package_dir" -mindepth 1 -maxdepth 1 \
    \( -name 'Carla-*-Linux-Shipping*' -o -name 'carla-*-Linux-release-metadata.tar.gz' -o -name StagedBuilds \) -print -quit | grep -q .; then
  echo "Existing Shipping or staging output in $package_dir; move it aside before building." >&2
  exit 1
fi

if [[ ! -e "$engine" ]]; then
  [[ -d "$(dirname "$engine")" ]] || { echo "Engine parent directory does not exist." >&2; exit 1; }
  clone_dir="${engine}.clone-$$"
  [[ ! -e "$clone_dir" ]] || { echo "Clone path already exists: $clone_dir" >&2; exit 1; }
  # Keep new clones aligned with CarlaSetup.sh; never change an existing checkout.
  if ! (
    git init "$clone_dir" &&
    git -C "$clone_dir" remote add origin https://github.com/CarlaUnreal/UnrealEngine.git &&
    git -C "$clone_dir" fetch --depth 1 origin "$ue5_ref" &&
    git -C "$clone_dir" checkout --detach FETCH_HEAD
  ); then
    rm -rf "$clone_dir"
    exit 1
  fi
  mv -T --no-clobber "$clone_dir" "$engine"
  [[ ! -e "$clone_dir" ]] || { echo "Engine path became occupied: $engine" >&2; exit 1; }
fi
[[ -f "$engine/Setup.sh" && -f "$engine/Engine/Build/Build.version" ]] || {
  echo "Invalid Unreal Engine checkout: $engine" >&2; exit 1;
}
grep -Eq '"MajorVersion"[[:space:]]*:[[:space:]]*5[[:space:]]*,' "$engine/Engine/Build/Build.version" &&
  grep -Eq '"MinorVersion"[[:space:]]*:[[:space:]]*8[[:space:]]*[,}]' "$engine/Engine/Build/Build.version" || {
  echo "Expected Unreal Engine 5.8 at $engine." >&2; exit 1;
}
engine="$(cd "$engine" && pwd)"
[[ ! "$engine" =~ [[:space:]:\*\?\[] ]] || {
  echo "The resolved engine path is incompatible with the existing Docker scripts: $engine" >&2; exit 1;
}
if [[ ! -e "$content" ]]; then
  mkdir -p "$(dirname "$content")"
  # Keep new clones aligned with CarlaSetup.sh; never change an existing checkout.
  git clone --branch ue58-dev-carla --single-branch \
    https://bitbucket.org/carla-simulator/carla-content.git "$content"
  if [[ "$content_ref" != "ue58-dev-carla" ]]; then
    git -C "$content" checkout --detach "$content_ref"
  fi
fi
[[ -d "$content/Blueprints" && -d "$content/Maps" ]] || {
  echo "CARLA content is incomplete at $content; existing files were not changed." >&2; exit 1;
}

# CMake cannot reconfigure a cache whose source directory is outside this mount.
cache="$root/Build/Release/CMakeCache.txt"
if [[ -f "$cache" ]]; then
  cache_home="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$cache")"
  [[ -n "$cache_home" && "$cache_home" != *$'\n'* ]] || {
    echo "Cannot determine source directory from $cache; inspect the cache before continuing." >&2; exit 1;
  }
  if [[ "$cache_home" != /workspaces/carla ]]; then
    backup="$root/Build/Release.host-cache-$(date +%Y%m%d-%H%M%S)-$$"
    [[ ! -e "$backup" ]] || { echo "Backup path already exists: $backup" >&2; exit 1; }
    echo "Preserving incompatible build directory at $backup"
    mv -T --no-clobber "$root/Build/Release" "$backup"
    [[ ! -e "$root/Build/Release" ]] || {
      echo "Could not move the incompatible build directory; no build was started." >&2; exit 1;
    }
  fi
fi

export CARLA_UNREAL_ENGINE_PATH="$engine"
container_id=
launcher_pid=
launch_tmp=
cleanup() {
  if [[ -n "$container_id" ]]; then
    docker stop "$container_id" >/dev/null || echo "Warning: could not stop container $container_id" >&2
  fi
  if [[ -n "$launcher_pid" ]]; then
    if kill -0 "$launcher_pid" 2>/dev/null; then
      kill "$launcher_pid" 2>/dev/null || true
    fi
    wait "$launcher_pid" || true
  fi
  if [[ -n "$launch_tmp" ]]; then
    rm -f "$launch_tmp/input"
    rmdir "$launch_tmp" || echo "Warning: could not remove $launch_tmp" >&2
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Building development image..."
# build.sh replaces this directory unconditionally.
if [[ -e "$script_dir/.tmp" ]]; then
  context_backup="$root/Build/docker-context.saved-$(date +%Y%m%d-%H%M%S)-$$"
  mv -T --no-clobber "$script_dir/.tmp" "$context_backup"
  [[ ! -e "$script_dir/.tmp" ]] || { echo "Could not preserve Docker build context." >&2; exit 1; }
  echo "Preserved previous Docker build context at $context_backup"
fi
bash "$script_dir/build.sh" --ubuntu-distro "$distro"
mkdir -p "$root/Build/Release"
log="$root/Build/Release/docker-package-linux-$(date +%Y%m%d-%H%M%S)-$$.log"
launcher_log="${log%.log}.launcher.log"
launch_tmp="$(mktemp -d)"
mkfifo "$launch_tmp/input"
exec 3<>"$launch_tmp/input"
export CARLA_PACKAGE_LAUNCHER="$script_dir/run.sh" CARLA_PACKAGE_DISTRO="$distro"
echo "Starting build container $container; launcher log: $launcher_log"
script -q -e -c 'stty -echo; exec bash "$CARLA_PACKAGE_LAUNCHER" --dev --ubuntu-distro "$CARLA_PACKAGE_DISTRO"' /dev/null \
  <&3 >"$launcher_log" 2>&1 &
launcher_pid=$!
printf "printf 'CARLA_CONTAINER_%%s_READY\\\\n' '%s'\nexec sleep infinity\n" "$$" >&3
ready="CARLA_CONTAINER_${$}_READY"
for ((attempt=0; attempt<120; attempt++)); do
  if grep -Fq "$ready" "$launcher_log"; then
    container_id="$(docker container inspect -f '{{.Id}}' "$container")"
    [[ "$(docker container inspect -f '{{.State.Running}}' "$container_id")" == true ]] || {
      echo "Build container exited during startup; see $launcher_log." >&2; exit 1;
    }
    break
  fi
  if ! kill -0 "$launcher_pid" 2>/dev/null; then
    echo "Docker launcher exited during startup; see $launcher_log." >&2
    exit 1
  fi
  sleep 1
done
[[ -n "$container_id" ]] || {
  echo "Timed out waiting for $container; inspect $launcher_log and the container." >&2
  # Ownership was not established; do not stop a possibly unrelated container.
  kill "$launcher_pid" 2>/dev/null || true
  exit 1
}
echo "Building and packaging; log: $log"
docker exec -w /workspaces/carla "$container_id" \
  bash /workspaces/carla/Util/Docker/package-linux-container.sh "$jobs" "$maps" "$dlss" \
  2>&1 | tee "$log"
echo "Finished. Package and archive are under $package_dir."
