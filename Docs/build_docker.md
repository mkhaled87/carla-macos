# Running CARLA in Docker

Linux users can pull an image based on a CARLA release to run in a Docker container. This is useful for users who:

- Want to run CARLA without needing to install all dependencies
- Run multiple CARLA servers and perform GPU mapping
- Run the CARLA server without a display

- [__Before you begin__](#before-you-begin)
- [__Pull the CARLA Docker image__](#pull-the-carla-docker-image)
- [__Build a Linux package in Docker__](#build-a-linux-package-in-docker)
- [__Build the image from a package__](#build-the-image-from-a-package)
- [__Run the image__](#run-the-image)
- [__Get the client library__](#get-the-client-library)
- [__Run several servers on different GPUs__](#run-several-servers-on-different-gpus)

!!! agent "Agentic CARLA"
    *"Build a Docker image from my CARLA package and run two headless servers on separate GPUs."*

    Skill: `build-carla-ue58-docker`. [Set up Agentic CARLA](agent_skills.md#set-up-agentic-carla).

---
## Before you begin

You will need to have installed:

- __Docker:__ Follow the installation instructions [here](https://docs.docker.com/engine/install/).
- __Post installation:__ Follow [these instructions](https://docs.docker.com/engine/install/linux-postinstall/) to avoid the need for `sudo` commands.
- __NVIDIA Container Toolkit__ (1.12 or later for CDI support): exposes NVIDIA GPUs to Linux containers. Install it by following the [installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), then configure CDI (Container Device Interface):

    ```sh
    sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
    sudo systemctl restart docker
    ```

    The legacy runtime commands below use `--runtime=nvidia` instead, which needs the toolkit registered as a Docker runtime:

    ```sh
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker
    ```

---
## Pull the CARLA Docker image

Pull the image, tag `1.0` (see the [CARLA 1.0 release](https://github.com/carla-simulator/carla/releases/tag/1.0)), with the following command:

```sh
docker pull carlasim/carla:1.0
```

Always pull a tagged version. The `latest` tag is an old Unreal Engine 4 image.

---
## Build a Linux package in Docker

To compile and package a Linux Shipping release (`Carla-<version>-Linux-Shipping.tar.gz`) on a Linux host without installing build prerequisites locally, use `Util/Docker/package-linux.sh`:

```sh
./Util/Docker/package-linux.sh --engine /absolute/path/to/UnrealEngine5_carla
```

Pass `--no-dlss` to build without the NVIDIA DLSS SDK, `--jobs N` to adjust parallelism (default `8`), `--maps` to customize the `+`-separated Unreal map list (default: `Town10HD_Opt` and `OpenDriveMap`), or `--ubuntu-distro` (default `22.04`). If the engine or content directories do not exist yet, the script clones the pinned revisions from `CarlaSetup.sh` (overridable via `CARLA_UE5_REF` and `CARLA_CONTENT_REF`). The packaged directory and verified `.tar.gz` archive are written under `Build/Release/Package/`.

---
## Build the image from a package

A Linux package carries the `Dockerfile` of the release image at its root. Build the image from the extracted package folder:

```sh
tar -xzf CARLA_1.0.tar.gz
cd Carla-1.0-Linux-Shipping
docker build -t carlasim/carla:1.0 .
```

A package you build yourself with the `package` target is also left extracted in the build directory, for example `Build/Release/Package/Carla-<version>-Linux-Shipping/` with the `Release` preset: run `docker build` from that folder. The image is then run as described below.

Before a package cook, the build runs `Util/ContentRepair/fix_release_materials.py` in Unreal Editor to repair four upstream content materials. It modifies the separate content checkout, is safe to rerun, and stops the build if its expected inputs have changed (pass `-DCARLA_SKIP_CONTENT_REPAIR=ON` to CMake to opt out when using newer upstream content). Record the source and content revisions used for a release. For a direct Unreal or UAT cook outside the package targets, run `python3 Util/ContentRepair/run_release_material_repair.py --engine /path/to/UnrealEngine --project Unreal/CarlaUnreal/CarlaUnreal.uproject` first.

Packages built from this source include NVIDIA Vulkan and EGL vendor manifests in their Dockerfile, so no additional loader configuration is needed when running the resulting image with the NVIDIA Container Toolkit. Published or older images may use a different Dockerfile.

---
## Run the image

### Without a display (CDI, recommended)

```sh
docker run \
    --device=nvidia.com/gpu=all \
    --net=host \
    carlasim/carla:1.0 bash CarlaUnreal.sh -RenderOffScreen -nosound
```

### Without a display (legacy runtime)

```sh
docker run \
    --runtime=nvidia \
    --gpus all \
    --net=host \
    carlasim/carla:1.0 bash CarlaUnreal.sh -RenderOffScreen -nosound
```

### With a display (CDI, recommended)

To run the Docker image with a display, you will need the `x11` display protocol:

```sh
docker run \
    --device=nvidia.com/gpu=all \
    --net=host \
    --user=$(id -u):$(id -g) \
    --env=DISPLAY=$DISPLAY \
    --volume="/tmp/.X11-unix:/tmp/.X11-unix:rw" \
    carlasim/carla:1.0 bash CarlaUnreal.sh -nosound
```

### With a display (legacy runtime)

```sh
docker run \
    --runtime=nvidia \
    --net=host \
    --user=$(id -u):$(id -g) \
    --env=DISPLAY=$DISPLAY \
    --env=NVIDIA_VISIBLE_DEVICES=all \
    --env=NVIDIA_DRIVER_CAPABILITIES=all \
    --volume="/tmp/.X11-unix:/tmp/.X11-unix:rw" \
    carlasim/carla:1.0 bash CarlaUnreal.sh -nosound
```

!!! Note
    `--net=host` gives the container the host's ports directly and exposes its services on the host network. Without it, publish the ports CARLA uses explicitly, for example `-p 127.0.0.1:2000-2002:2000-2002` for local clients. Native ROS 2 may require additional network configuration; enable it with `-ros2`, for example `-ros2 -rmw=cyclonedds -ros-domain-id=0`.

---
## Get the client library

The server runs in the container, but your scripts run on the host and need the client library of the same version. The image contains the matching wheel. Copy it to the current directory and install it:

```sh
docker run --rm \
    --user=$(id -u):$(id -g) \
    --volume="$PWD:/out" \
    carlasim/carla:1.0 bash -c "cp PythonAPI/carla/dist/carla-*.whl /out/"
pip3 install carla-*.whl
```

---
## Run several servers on different GPUs

Give each container one GPU and its own RPC port. Each server also uses the two ports after it, so leave a gap between them:

```sh
# Terminal 1
docker run --device=nvidia.com/gpu=0 --net=host \
    carlasim/carla:1.0 bash CarlaUnreal.sh -RenderOffScreen -nosound -carla-rpc-port=2000
# Terminal 2
docker run --device=nvidia.com/gpu=1 --net=host \
    carlasim/carla:1.0 bash CarlaUnreal.sh -RenderOffScreen -nosound -carla-rpc-port=3000
```

Connect each client to its server's port, for example `carla.Client('localhost', 3000)`.
