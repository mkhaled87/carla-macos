#! /bin/bash

set -e

interactive=0
skip_prerequisites=0
launch=0
package=0
maps_to_cook=
python_root=

workspace_path="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
echo "workspace_path=$workspace_path"

if [ -d "/opt/homebrew/opt/gnu-getopt/bin" ]; then
    export PATH="/opt/homebrew/opt/gnu-getopt/bin:$PATH"
fi

options=$(\
    getopt \
    -o "ipl" \
    --long "interactive,skip-prerequisites,launch,package,maps-to-cook:,python-root:" \
    -n 'CarlaSetup.sh' -- "$@")

eval set -- "$options"
while true; do
    case "$1" in
        -i|--interactive)
            interactive=1
            shift
            ;;
        -p|--skip-prerequisites)
            skip_prerequisites=1
            shift
            ;;
        -l|--launch)
            launch=1
            shift
            ;;
        --package)
            package=1
            shift
            ;;
        --maps-to-cook)
            maps_to_cook=$2
            shift 2
            ;;
        --python-root)
            python_root=$2
            shift 2
            ;;
        --)
            shift
            break
            ;;
        *)
            shift
            ;;
    esac
done

is_macos=0
if [[ "$OSTYPE" == "darwin"* ]] || [ "$(uname -s 2>/dev/null)" = "Darwin" ]; then
    is_macos=1
fi

# Resolve the target Python interpreter and its bin directory once so
# prerequisites, UE patching, CMake configure, and carla-python-api-install
# all target the exact same Python version.
python_path=python3
python_bin_dir=
if [ -n "$python_root" ]; then
    python_root="${python_root%/}"
    if [ -f "$python_root" ] && [ -x "$python_root" ]; then
        python_path="$python_root"
        python_root="$(dirname "$python_path")"
    elif [ -x "${python_root}/python3" ]; then
        python_path="${python_root}/python3"
        python_bin_dir="${python_root}"
    elif [ -x "${python_root}/bin/python3" ]; then
        python_path="${python_root}/bin/python3"
        python_bin_dir="${python_root}/bin"
    else
        python_path="${python_root}/python3"
        python_bin_dir="${python_root}"
    fi
elif [ $is_macos -eq 1 ]; then
    brew_py310_prefix=""
    if command -v brew >/dev/null 2>&1; then
        brew_py310_prefix="$(brew --prefix python@3.10 2>/dev/null || true)"
    fi
    if [ -z "$brew_py310_prefix" ] && [ -d "/opt/homebrew/opt/python@3.10" ]; then
        brew_py310_prefix="/opt/homebrew/opt/python@3.10"
    elif [ -z "$brew_py310_prefix" ] && [ -d "/usr/local/opt/python@3.10" ]; then
        brew_py310_prefix="/usr/local/opt/python@3.10"
    fi
    if [ -n "$brew_py310_prefix" ] && [ -x "${brew_py310_prefix}/libexec/bin/python3" ]; then
        python_bin_dir="${brew_py310_prefix}/libexec/bin"
        python_path="${python_bin_dir}/python3"
    elif [ -x "/opt/homebrew/bin/python3.10" ]; then
        python_path="/opt/homebrew/bin/python3.10"
    elif [ -x "/usr/local/bin/python3.10" ]; then
        python_path="/usr/local/bin/python3.10"
    fi
fi

# Check if root is asking for a password:
if [ $is_macos -eq 0 ]; then
    if [ -z "$EUID" ]; then
        EUID=$(id -u)
    fi
    if [ "$EUID" -ne 0 ] && [ $interactive -eq 0 ] && [ $skip_prerequisites -eq 0 ]; then
        if ! sudo -n true 2>/dev/null; then
            echo "Please run 'sudo -v' before running this script, or pass --interactive or --skip-prerequisites."
            exit 1
        fi
    fi
fi

# Check for Git credentials:
# if [ -z "$GIT_LOCAL_CREDENTIALS" ]; then
#     if [ $interactive -eq 1 ]; then
#         echo "Warning: git credentials are not set. You may be required to manually enter them later."
#     else
#         echo "Git credentials are not set, can not continue setup in unattended mode."
#         exit 1
#     fi
# else
#     echo "Found git credentials."
# fi

# -- PREREQUISITES INSTALL STEP --
if [ $skip_prerequisites -eq 0 ]; then
    if [ $is_macos -eq 1 ]; then
        echo "macOS detected: verifying prerequisites (Python: $python_path)..."
        if command -v brew >/dev/null 2>&1; then
            echo "Homebrew is available."
        else
            echo "Warning: Homebrew not found. Please install prerequisites via Homebrew (cmake, ninja, gnu-getopt, etc.)."
        fi
        git lfs install
        "$python_path" -m pip install -r requirements.txt --break-system-packages 2>/dev/null || "$python_path" -m pip install -r requirements.txt || true
    else
        echo "Installing prerequisites..."
        bash -x Util/SetupUtils/InstallPrerequisites.sh --python-path="$python_path"

        # Environment changes made by the prerequisite child process do not
        # propagate here.
        cmake_minimum_version=3.28.0
        cmake_bin_path=/opt/cmake-3.28.3-linux-x86_64/bin
        cmake_version=$(
            cmake --version 2>/dev/null |
                grep -Eo '[0-9]+\.[0-9]+\.[0-9]+' |
                head -n 1
        )
        if [ -x "$cmake_bin_path/cmake" ] && \
            { [ -z "$cmake_version" ] ||
                ! dpkg --compare-versions "$cmake_version" ge "$cmake_minimum_version"; }; then
            export PATH="$cmake_bin_path:$PATH"
        fi
    fi
else
    echo "Skipping prerequisites install step."
fi

# -- CLONE CONTENT --
CARLA_CONTENT_REF="${CARLA_CONTENT_REF:-da08b01d7ffb13042a62536c02c32c07e448fac9}"
if [ -d $workspace_path/Unreal/CarlaUnreal/Content/Carla ]; then
    echo "Found CARLA content."
else
    echo "Could not find CARLA content. Downloading (ref: $CARLA_CONTENT_REF)..."
    mkdir -p $workspace_path/Unreal/CarlaUnreal/Content
    git \
        -C $workspace_path/Unreal/CarlaUnreal/Content \
        clone \
        -b ue58-dev-carla \
        https://bitbucket.org/carla-simulator/carla-content.git \
        Carla
    if [ "$CARLA_CONTENT_REF" != "ue58-dev-carla" ]; then
        git -C $workspace_path/Unreal/CarlaUnreal/Content/Carla checkout --detach "$CARLA_CONTENT_REF"
    fi
fi

# -- DLSS SDK (required, NVIDIA-licensed, never vendored) --
# Fetches github.com/NVIDIA/DLSS into ~/SDKs/DLSS (unless DLSS_SDK already
# points at a valid SDK) so the engine's DLSS-RR denoiser / DLSS upscaler
# plugin builds with NGX support. The engine build requires the SDK;
# building without DLSS (no-op plugin, NFOR / spatial upscale fallbacks)
# is an explicit opt-in via DLSS_SDK=disabled.
bash Util/SetupUtils/SetupDLSS.sh || exit 1
if [ -z "$DLSS_SDK" ] && [ -f "$HOME/SDKs/DLSS/lib/Linux_x86_64/libnvsdk_ngx.a" ]; then
    export DLSS_SDK=$HOME/SDKs/DLSS
fi

# -- DOWNLOAD + BUILD UNREAL ENGINE --
CARLA_UE5_REF="${CARLA_UE5_REF:-e674858b867908a990a538d33aebb2ed5cbecbc0}"
if [ -z "$CARLA_UNREAL_ENGINE_PATH" ] && [ -d ../UnrealEngine5_carla ]; then
    export CARLA_UNREAL_ENGINE_PATH="$(cd ../UnrealEngine5_carla && pwd)"
fi

if [ -n "$CARLA_UNREAL_ENGINE_PATH" ] && [ -d "$CARLA_UNREAL_ENGINE_PATH" ]; then
    echo "Found CARLA Unreal Engine at $CARLA_UNREAL_ENGINE_PATH"
else
    echo "Could not find CARLA Unreal Engine, downloading (ref: $CARLA_UE5_REF)..."
    pushd ..
    if [ -z "$GIT_LOCAL_CREDENTIALS" ]; then
        UE5_URL=https://github.com/CarlaUnreal/UnrealEngine.git
    else
        GIT_CREDENTIALS_INFO=(${GIT_LOCAL_CREDENTIALS//@/ })
        GIT_LOCAL_USER=${GIT_CREDENTIALS_INFO[0]}
        GIT_LOCAL_TOKEN=${GIT_CREDENTIALS_INFO[1]}
        UE5_URL=https://$GIT_LOCAL_USER:$GIT_LOCAL_TOKEN@github.com/CarlaUnreal/UnrealEngine.git
    fi
    git init UnrealEngine5_carla
    git -C UnrealEngine5_carla remote add origin "$UE5_URL"
    git -C UnrealEngine5_carla fetch --depth 1 origin "$CARLA_UE5_REF"
    git -C UnrealEngine5_carla checkout --detach FETCH_HEAD
    export CARLA_UNREAL_ENGINE_PATH="$(cd UnrealEngine5_carla && pwd)"
    popd
fi

# Ensure engine is built:
UE_EDITOR_BIN=""
if [[ "$OSTYPE" == "darwin"* ]] || [ "$(uname -s 2>/dev/null)" = "Darwin" ]; then
    if [ -f "$CARLA_UNREAL_ENGINE_PATH/Engine/Binaries/Mac/.editor_build_complete" ] && \
       ([ -x "$CARLA_UNREAL_ENGINE_PATH/Engine/Binaries/Mac/UnrealEditor.app/Contents/MacOS/UnrealEditor" ] || [ -x "$CARLA_UNREAL_ENGINE_PATH/Engine/Binaries/Mac/UnrealEditor" ]); then
        UE_EDITOR_BIN="$CARLA_UNREAL_ENGINE_PATH/Engine/Binaries/Mac/UnrealEditor"
    fi
else
    if [ -x "$CARLA_UNREAL_ENGINE_PATH/Engine/Binaries/Linux/UnrealEditor" ]; then
        UE_EDITOR_BIN="$CARLA_UNREAL_ENGINE_PATH/Engine/Binaries/Linux/UnrealEditor"
    fi
fi

if [ -z "$UE_EDITOR_BIN" ]; then
    echo "UnrealEditor binary not found or build incomplete. Running Unreal Engine build steps..."
    pushd "$CARLA_UNREAL_ENGINE_PATH"
    if [[ "$OSTYPE" == "darwin"* ]] || [ "$(uname -s 2>/dev/null)" = "Darwin" ]; then
        ./Setup.command
        ./GenerateProjectFiles.command

        # Apply macOS compatibility edits if present
        PATCH_SCRIPT="$workspace_path/Util/Patches/apply_ue_macos_patch.py"
        if [ -f "$PATCH_SCRIPT" ]; then
            PATCH_PYTHON="$python_path"
            if "$PATCH_PYTHON" "$PATCH_SCRIPT" --check "$CARLA_UNREAL_ENGINE_PATH" >/dev/null 2>&1; then
                echo "Applying macOS compatibility edits to Unreal Engine..."
                "$PATCH_PYTHON" "$PATCH_SCRIPT" "$CARLA_UNREAL_ENGINE_PATH"
            elif "$PATCH_PYTHON" "$PATCH_SCRIPT" --check-applied "$CARLA_UNREAL_ENGINE_PATH" >/dev/null 2>&1; then
                echo "Unreal Engine macOS compatibility edits are already applied."
            else
                echo "Error: Unreal Engine compatibility edits could not be verified cleanly against $CARLA_UNREAL_ENGINE_PATH." >&2
                echo "Expected CarlaUnreal/UnrealEngine commit $CARLA_UE5_REF (override with CARLA_UE5_REF)." >&2
                exit 1
            fi
        fi

        echo "Building Unreal Engine 5 for macOS..."
        ./Engine/Build/BatchFiles/Mac/Build.sh ShaderCompileWorker Mac Development
        ./Engine/Build/BatchFiles/Mac/Build.sh UnrealEditor Mac Development
        touch "$CARLA_UNREAL_ENGINE_PATH/Engine/Binaries/Mac/.editor_build_complete"
    else
        bash -x Setup.sh
        bash -x GenerateProjectFiles.sh
        echo "Building Unreal Engine 5..."
        make
    fi
    popd
else
    echo "UnrealEditor already built at $UE_EDITOR_BIN"
fi

# -- BUILD CARLA --
echo "Configuring the CARLA CMake project..."
package_cmake_args=()
if [ $package -eq 1 ] && [ -z "$maps_to_cook" ]; then
    # Default safe cook scope excluding Town15 (which fails UAT cook with ExitCode=25)
    # and keeping OpenDriveMap for OpenDRIVE / .carlamap bundles.
    maps_to_cook="/Game/Carla/Maps/Town10HD_Opt+/Game/Carla/Maps/OpenDriveMap"
fi
if [ -n "$maps_to_cook" ]; then
    package_cmake_args+=(-DCARLA_MAPS_TO_COOK="${maps_to_cook}")
fi
if [ $is_macos -eq 1 ]; then
    python_args=()
    if [ -n "$python_root" ]; then
        python_args+=(-DPython_ROOT_DIR="${python_root}" -DPython3_ROOT_DIR="${python_root}")
    fi
    if [ "$python_path" != "python3" ] && [ -x "$python_path" ]; then
        python_args+=(-DPython_EXECUTABLE="${python_path}" -DPython3_EXECUTABLE="${python_path}")
    fi
    cmake -G Ninja -S . -B Build \
        --toolchain=$PWD/CMake/Toolchain.cmake \
        -DCMAKE_BUILD_TYPE=Release \
        -DENABLE_ROS2=ON \
        -DCARLA_DLSS_SDK_PATH=disabled \
        -DCMAKE_DISABLE_FIND_PACKAGE_Qt5=ON \
        -DCMAKE_DISABLE_FIND_PACKAGE_Qt6=ON \
        "${python_args[@]}" \
        "${package_cmake_args[@]}" \
        -DCARLA_UNREAL_ENGINE_PATH=$CARLA_UNREAL_ENGINE_PATH
else
    linux_python_args=(-DPython_ROOT_DIR="${python_root}" -DPython3_ROOT_DIR="${python_root}")
    if [ "$python_path" != "python3" ] && [ -x "$python_path" ]; then
        linux_python_args+=(-DPython_EXECUTABLE="${python_path}" -DPython3_EXECUTABLE="${python_path}")
    fi
    cmake -G Ninja -S . -B Build \
        --toolchain=$PWD/CMake/Toolchain.cmake \
        -DLAUNCH_ARGS="-prefernvidia" \
        -DCMAKE_BUILD_TYPE=Release \
        -DENABLE_ROS2=ON \
        "${linux_python_args[@]}" \
        "${package_cmake_args[@]}" \
        -DCARLA_UNREAL_ENGINE_PATH=$CARLA_UNREAL_ENGINE_PATH
fi
echo "Building CARLA..."
cmake --build Build
echo "Installing Python API (Python: $python_path)..."
if [ -n "$python_bin_dir" ] && [ -d "$python_bin_dir" ]; then
    PATH="${python_bin_dir}:$PATH" cmake --build Build --target carla-python-api-install
elif [ "$python_path" != "python3" ] && [ -x "$python_path" ]; then
    tmp_py_bin="$(mktemp -d)"
    ln -s "$python_path" "${tmp_py_bin}/python3"
    install_rc=0
    PATH="${tmp_py_bin}:$PATH" cmake --build Build --target carla-python-api-install || install_rc=$?
    rm -rf "$tmp_py_bin"
    if [ $install_rc -ne 0 ]; then
        exit $install_rc
    fi
else
    cmake --build Build --target carla-python-api-install
fi
echo "CARLA Python API build+install succeeded."

# -- OPTIONAL PACKAGING STEP (off by default; enable with --package) --
if [ $package -eq 1 ]; then
    echo "Packaging CARLA (CARLA_MAPS_TO_COOK=${maps_to_cook})..."
    cmake --build Build --target package
    echo "CARLA packaging succeeded."
fi

# -- POST-BUILD STEPS --
if [ $launch -eq 1 ]; then
    echo "Launching Carla - Unreal Editor..."
    cmake --build Build --target launch
fi
