#!/usr/bin/env python3
"""
End-to-End (E2E) Headless Test Suite: CARLA 1.0 + Classical Autoware 2.1.1 Closed-Loop Scenarios.

Automates the two closed-loop OpenSCENARIO (`esminiLib`) scenarios from `Examples/Autoware2/`
completely headlessly for release regression verification:
  - Test 0: Offline validation of Autoware 2.1.1 configs, Town10HD HD maps, and OpenSCENARIO fixtures.
  - Test 1: Closed-loop Cut-In (`town10hd_autoware_cut_in.xosc`) — lane -1, smooth yield to cut-in NPC,
            zero collisions, downstream goal reached.
  - Test 2: Closed-loop Pedestrian Crossing (`town10hd_autoware_pedestrian_crossing.xosc`) — lane -2,
            full stop yield for crossing pedestrian, smooth resume, zero collisions, goal reached.

In live mode (default), `setUpClass` automatically:
  1. Generates isolated CycloneDDS configs in `.tmp/` (leaving git-tracked files untouched),
  2. Launches a headless CARLA server (`-RenderOffScreen -notrace -nosound -ros2 -rmw=cyclonedds`)
     from either the source build or `--package-dir` (`CARLA_SHIPPED_PACKAGE_PATH`),
  3. Starts the official Classical Autoware 2.1.1 Docker container with the 2-port CycloneDDS relay,
  4. Verifies native ROS 2 DDS connectivity and initializes GNSS + NDT/EKF localization,
  5. Runs both scenarios back-to-back and asserts quantitative safety/completion metrics,
  6. Tears down the container and headless CARLA server cleanly on exit.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
E2E_DIR = Path(__file__).resolve().parent.parent
EXAMPLE_DIR = REPO_ROOT / "Examples" / "Autoware2"
LOCAL_TMP_DIR = REPO_ROOT / ".tmp"
LOCAL_TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(LOCAL_TMP_DIR)
tempfile.tempdir = str(LOCAL_TMP_DIR)

sys.path.insert(0, str(E2E_DIR / "m1_osm2odr"))
from test_m1_osm2odr import find_unreal_editor_binary, is_port_open  # noqa: E402

DEFAULT_AUTOWARE_IMAGE = "ghcr.io/autowarefoundation/autoware:universe-jazzy-2.1.1"
DEFAULT_CONTAINER_NAME = "autoware_2_1_e2e"
CUT_IN_XOSC = EXAMPLE_DIR / "scenarios" / "town10hd_autoware_cut_in.xosc"
PEDESTRIAN_XOSC = EXAMPLE_DIR / "scenarios" / "town10hd_autoware_pedestrian_crossing.xosc"


def find_packaged_carla_dir(explicit_dir: str | None = None) -> Path | None:
    """Locate a packaged CARLA build directory if requested or present under Build/Package/."""
    for candidate_str in (explicit_dir, os.environ.get("CARLA_SHIPPED_PACKAGE_PATH")):
        if candidate_str:
            p = Path(candidate_str).expanduser().resolve()
            if (p / "CarlaUnreal.sh").is_file():
                return p
            raise FileNotFoundError(
                f"Packaged CARLA launcher CarlaUnreal.sh not found under: {p}"
            )

    pkg_root = REPO_ROOT / "Build" / "Package"
    if not pkg_root.is_dir():
        return None
    patterns = (
        "Carla-*-Mac-Shipping",
        "Carla-*-Linux-Shipping",
        "Carla-*-Mac-Development",
        "Carla-*-Linux-Development",
    )
    for pat in patterns:
        for d in sorted(pkg_root.glob(pat)):
            if (d / "CarlaUnreal.sh").is_file():
                return d
    return None


def resolve_carla_launch(
    port: int,
    explicit_package_dir: str | None = None,
) -> tuple[list[str], Path, str]:
    """Return (command, carla_root, mode_label) for launching CARLA headless with native ROS 2."""
    # Explicit --package-dir or CARLA_SHIPPED_PACKAGE_PATH always selects the packaged build.
    if explicit_package_dir or os.environ.get("CARLA_SHIPPED_PACKAGE_PATH"):
        pkg_dir = find_packaged_carla_dir(explicit_package_dir)
        assert pkg_dir is not None
        cmd = [
            str(pkg_dir / "CarlaUnreal.sh"),
            "Town10HD_Opt",
            "-RenderOffScreen",
            "-notrace",
            "-nosound",
            "-ros2",
            "-rmw=cyclonedds",
            f"-carla-rpc-port={port}",
        ]
        return cmd, pkg_dir, f"packaged ({pkg_dir.name})"

    # Otherwise prefer source UnrealEditor binary directly (so it remains a direct child process).
    editor_bin = find_unreal_editor_binary(REPO_ROOT)
    uproject = REPO_ROOT / "Unreal" / "CarlaUnreal" / "CarlaUnreal.uproject"
    if editor_bin is not None and uproject.is_file():
        cmd = [
            str(editor_bin),
            str(uproject),
            "/Game/Carla/Maps/Town10HD_Opt",
            "-game",
            "-RenderOffScreen",
            "-notrace",
            "-nosound",
            "-stdout",
            "-ros2",
            "-rmw=cyclonedds",
            f"-carla-rpc-port={port}",
        ]
        return cmd, REPO_ROOT, f"source ({editor_bin.name})"

    pkg_dir = find_packaged_carla_dir(None)
    if pkg_dir is not None:
        cmd = [
            str(pkg_dir / "CarlaUnreal.sh"),
            "Town10HD_Opt",
            "-RenderOffScreen",
            "-notrace",
            "-nosound",
            "-ros2",
            "-rmw=cyclonedds",
            f"-carla-rpc-port={port}",
        ]
        return cmd, pkg_dir, f"packaged ({pkg_dir.name})"

    raise RuntimeError(
        "Could not locate a CARLA source UnrealEditor binary or packaged CarlaUnreal.sh build."
    )


def terminate_process_group(proc: subprocess.Popen[bytes] | subprocess.Popen[str] | None, timeout: float = 10.0) -> None:
    """Cleanly terminate a subprocess and its entire process group."""
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except PermissionError:
        proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass


def read_tail(path: Path, lines: int = 40) -> str:
    """Return the last N lines of a log file for diagnostics."""
    if not path.is_file():
        return f"<log file missing: {path}>"
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


def check_docker_ready(image: str) -> None:
    """Verify Docker daemon is running and the required Autoware image is available locally."""
    res = subprocess.run(["docker", "info"], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"Docker daemon is not running or inaccessible:\n{res.stderr.strip()}"
        )
    img_res = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        text=True,
        check=False,
    )
    if img_res.returncode != 0:
        arch = "linux/arm64" if platform.machine().lower() in ("arm64", "aarch64") else "linux/amd64"
        raise RuntimeError(
            f"Required Autoware Docker image '{image}' is not pulled locally.\n"
            f"Pull it first with:\n  docker pull --platform {arch} {image}"
        )


def wait_for_carla_ready(
    host: str,
    port: int,
    carla_root: Path,
    server_proc: subprocess.Popen | None,
    server_log: Path,
    timeout_sec: float = 180.0,
) -> None:
    """Wait until CARLA RPC accepts connections and reports a loaded world."""
    pythonapi_dir = carla_root / "PythonAPI"
    for p in (str(pythonapi_dir), str(pythonapi_dir / "carla")):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    import carla  # noqa: E402

    deadline = time.monotonic() + timeout_sec
    last_err = ""
    while time.monotonic() < deadline:
        if server_proc is not None and server_proc.poll() is not None:
            raise RuntimeError(
                f"Headless CARLA server exited early with rc={server_proc.returncode}.\n"
                f"Log ({server_log}):\n{read_tail(server_log)}"
            )
        if is_port_open(host, port, timeout=1.0):
            try:
                client = carla.Client(host, port)
                client.set_timeout(5.0)
                world = client.get_world()
                map_name = world.get_map().name
                print(f"[autoware2-e2e] CARLA RPC ready on {host}:{port} (map={map_name})")
                return
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
        time.sleep(2.0)

    raise TimeoutError(
        f"CARLA server on {host}:{port} did not become ready within {timeout_sec:.0f}s "
        f"(last error: {last_err}).\nLog ({server_log}):\n{read_tail(server_log)}"
    )


class Autoware2ClosedLoopE2ETest(unittest.TestCase):
    """Headless closed-loop E2E verification for CARLA 1.0 + Classical Autoware 2.1.1."""

    host: str = os.environ.get("CARLA_E2E_HOST", "127.0.0.1")
    port: int = int(os.environ.get("CARLA_E2E_PORT", "2000"))
    offline_only: bool = os.environ.get("CARLA_E2E_OFFLINE_ONLY", "0") == "1"
    package_dir: str | None = os.environ.get("CARLA_SHIPPED_PACKAGE_PATH") or None
    autoware_image: str = os.environ.get("AUTOWARE_E2E_IMAGE", DEFAULT_AUTOWARE_IMAGE)
    container_name: str = os.environ.get("AUTOWARE_E2E_CONTAINER", DEFAULT_CONTAINER_NAME)
    reuse_running: bool = False

    _work_dir: Path | None = None
    _carla_root: Path = REPO_ROOT
    _server_proc: subprocess.Popen | None = None
    _server_log_handle = None
    _server_log_path: Path | None = None
    _stack_proc: subprocess.Popen | None = None
    _stack_log_handle = None
    _stack_log_path: Path | None = None
    _container_started: bool = False

    @classmethod
    def setUpClass(cls) -> None:
        if cls.offline_only:
            return

        cls._work_dir = Path(tempfile.mkdtemp(prefix="autoware2_e2e_", dir=str(LOCAL_TMP_DIR)))
        dds_dir = cls._work_dir / "dds"
        dds_dir.mkdir(parents=True, exist_ok=True)
        cls._server_log_path = LOCAL_TMP_DIR / f"autoware2_e2e_carla_{cls.port}.log"
        cls._stack_log_path = LOCAL_TMP_DIR / f"autoware2_e2e_stack_{cls.port}.log"

        try:
            check_docker_ready(cls.autoware_image)

            if cls.reuse_running:
                if not is_port_open(cls.host, cls.port):
                    raise RuntimeError(
                        f"--reuse-running set, but no CARLA server is listening on {cls.host}:{cls.port}"
                    )
                cls._carla_root = (
                    find_packaged_carla_dir(cls.package_dir) if cls.package_dir else REPO_ROOT
                ) or REPO_ROOT
                print(
                    f"[autoware2-e2e] Reusing existing CARLA ({cls.host}:{cls.port}) "
                    f"and container '{cls.container_name}'."
                )
                return

            if is_port_open(cls.host, cls.port):
                raise RuntimeError(
                    f"Port {cls.host}:{cls.port} is already in use. Stop the existing CARLA server "
                    f"(or pass --reuse-running if it was launched with -ros2 -rmw=cyclonedds)."
                )

            # 1. Generate isolated CycloneDDS XMLs under .tmp/ (never dirty tracked configs).
            gen_script = EXAMPLE_DIR / "configs" / "cyclonedds" / "generate_dds_configs.py"
            subprocess.run(
                [sys.executable, str(gen_script), "--out-dir", str(dds_dir)],
                check=True,
                capture_output=True,
                text=True,
            )
            host_xml = dds_dir / "cyclonedds_host.xml"

            # 2. Launch headless CARLA with native ROS 2 + CycloneDDS on Town10HD_Opt.
            launch_cmd, carla_root, mode_label = resolve_carla_launch(
                port=cls.port,
                explicit_package_dir=cls.package_dir,
            )
            cls._carla_root = carla_root
            server_env = os.environ.copy()
            server_env["RMW_IMPLEMENTATION"] = "rmw_cyclonedds_cpp"
            server_env["CYCLONEDDS_URI"] = f"file://{host_xml}"
            server_env["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "SUBNET"

            print(
                f"[autoware2-e2e] Starting headless CARLA [{mode_label}] on {cls.host}:{cls.port} "
                f"(log: {cls._server_log_path})..."
            )
            cls._server_log_handle = cls._server_log_path.open("w", encoding="utf-8")
            cls._server_proc = subprocess.Popen(
                launch_cmd,
                env=server_env,
                stdout=cls._server_log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            wait_for_carla_ready(
                host=cls.host,
                port=cls.port,
                carla_root=cls._carla_root,
                server_proc=cls._server_proc,
                server_log=cls._server_log_path,
                timeout_sec=180.0,
            )

            # 3. Start isolated Autoware 2.1.1 container running the 2-port CycloneDDS relay.
            subprocess.run(
                ["docker", "rm", "-f", cls.container_name],
                capture_output=True,
                check=False,
            )
            docker_cmd = [
                "docker",
                "run",
                "-d",
                "--name",
                cls.container_name,
                "--shm-size=2g",
                "-p",
                "7412-7413:7412-7413/udp",
                "-e",
                "ROS_DOMAIN_ID=1",
                "-e",
                "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp",
                "-e",
                "CYCLONEDDS_URI=file:///tmp/dds_cfg/cyclonedds_container.xml",
                "-e",
                "CARLA_DDS_BRIDGE_XML=/tmp/dds_cfg/cyclonedds_bridge.xml",
                "-e",
                "CARLA_DDS_CONTAINER_XML=/tmp/dds_cfg/cyclonedds_container.xml",
                "-e",
                "ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET",
                "-v",
                f"{EXAMPLE_DIR}:/carla_example:ro",
                "-v",
                f"{dds_dir}:/tmp/dds_cfg:ro",
                cls.autoware_image,
                "bash",
                "-lc",
                (
                    "source /opt/ros/jazzy/setup.bash && "
                    "source /opt/autoware/setup.bash && "
                    "exec python3 /carla_example/scripts/carla_dds_relay.py"
                ),
            ]
            print(f"[autoware2-e2e] Starting container '{cls.container_name}' ({cls.autoware_image})...")
            res = subprocess.run(docker_cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                raise RuntimeError(f"Failed to start Autoware container:\n{res.stderr.strip()}")
            cls._container_started = True
            time.sleep(2.5)

            # 4. Spawn initial Ego + sensor rig and verify bidirectional DDS topics.
            cls._run_host_script(
                "spawn_sensor_rig.py",
                [
                    "--host",
                    cls.host,
                    "--port",
                    str(cls.port),
                    "--xosc",
                    str(CUT_IN_XOSC),
                ],
                timeout_sec=60.0,
            )

            print("[autoware2-e2e] Verifying native ROS 2 DDS streams into Autoware container...")
            chk = subprocess.run(
                [
                    "docker",
                    "exec",
                    cls.container_name,
                    "bash",
                    "-lc",
                    (
                        "source /opt/ros/jazzy/setup.bash && "
                        "source /opt/autoware/setup.bash && "
                        "python3 /carla_example/scripts/autoware_helper.py check-connection --timeout 15"
                    ),
                ],
                capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
            )
            if chk.returncode != 0:
                raise RuntimeError(
                    f"CARLA <-> Autoware DDS connection check failed:\n"
                    f"STDOUT:\n{chk.stdout}\nSTDERR:\n{chk.stderr}"
                )
            print("[autoware2-e2e] DDS streams verified.")

            # 5. Launch Classical Autoware 2.1.1 stack and wait for localization READY.
            print(
                f"[autoware2-e2e] Starting Classical Autoware 2.1.1 stack "
                f"(log: {cls._stack_log_path})..."
            )
            cls._stack_log_handle = cls._stack_log_path.open("w", encoding="utf-8")
            cls._stack_proc = subprocess.Popen(
                [
                    "docker",
                    "exec",
                    cls.container_name,
                    "bash",
                    "-lc",
                    "/carla_example/scripts/start_autoware_stack.sh",
                ],
                stdout=cls._stack_log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            cls._wait_for_autoware_ready(timeout_sec=180.0)
        except Exception:
            cls.tearDownClass()
            raise

    @classmethod
    def _wait_for_autoware_ready(cls, timeout_sec: float = 180.0) -> None:
        assert cls._stack_log_path is not None
        ready_marker = "[READY] Classical Autoware 2.1.1 is localized and closed-loop ready."
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if cls._stack_log_path.is_file():
                text = cls._stack_log_path.read_text(encoding="utf-8", errors="replace")
                if ready_marker in text:
                    print("[autoware2-e2e] Classical Autoware 2.1.1 localized and READY.")
                    return
            if cls._stack_proc is not None and cls._stack_proc.poll() is not None:
                raise RuntimeError(
                    f"start_autoware_stack.sh exited early with rc={cls._stack_proc.returncode}.\n"
                    f"Stack log ({cls._stack_log_path}):\n{read_tail(cls._stack_log_path, 50)}"
                )
            time.sleep(2.0)

        raise TimeoutError(
            f"Classical Autoware 2.1.1 did not become READY within {timeout_sec:.0f}s.\n"
            f"Stack log ({cls._stack_log_path}):\n{read_tail(cls._stack_log_path, 50)}"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._container_started:
            print(f"[autoware2-e2e] Stopping Autoware stack and removing container '{cls.container_name}'...")
            subprocess.run(
                ["docker", "exec", cls.container_name, "pkill", "-INT", "-f", "ros2 launch"],
                capture_output=True,
                check=False,
            )
            time.sleep(2.0)
            terminate_process_group(cls._stack_proc, timeout=5.0)
            cls._stack_proc = None
            subprocess.run(
                ["docker", "rm", "-f", cls.container_name],
                capture_output=True,
                check=False,
            )
            cls._container_started = False

        if cls._stack_log_handle is not None:
            try:
                cls._stack_log_handle.close()
            except Exception:  # noqa: BLE001
                pass
            cls._stack_log_handle = None

        if cls._server_proc is not None:
            print("[autoware2-e2e] Stopping managed headless CARLA server...")
            terminate_process_group(cls._server_proc, timeout=10.0)
            cls._server_proc = None

        if cls._server_log_handle is not None:
            try:
                cls._server_log_handle.close()
            except Exception:  # noqa: BLE001
                pass
            cls._server_log_handle = None

        if cls._work_dir is not None and cls._work_dir.exists():
            shutil.rmtree(cls._work_dir, ignore_errors=True)
            cls._work_dir = None

    @classmethod
    def _run_host_script(
        cls,
        script_name: str,
        extra_args: list[str],
        timeout_sec: float = 120.0,
    ) -> subprocess.CompletedProcess[str]:
        script_path = EXAMPLE_DIR / "scripts" / script_name
        env = os.environ.copy()
        env["CARLA_ROOT"] = str(cls._carla_root)
        cmd = [sys.executable, str(script_path), *extra_args]
        res = subprocess.run(
            cmd,
            cwd=str(cls._work_dir or LOCAL_TMP_DIR),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if res.returncode != 0:
            raise AssertionError(
                f"{script_name} failed (rc={res.returncode}).\n"
                f"CMD: {' '.join(cmd)}\n"
                f"STDOUT:\n{res.stdout[-3000:]}\n"
                f"STDERR:\n{res.stderr[-2000:]}"
            )
        return res

    def _run_closed_loop_scenario(
        self,
        xosc_path: Path,
        summary_name: str,
        settle_sec: float = 3.0,
        max_time_sec: float = 45.0,
    ) -> dict:
        if self.offline_only:
            self.skipTest("--offline-only enabled; skipping live headless Autoware E2E scenario")

        assert self._work_dir is not None
        summary_path = self._work_dir / summary_name

        # Respawn Ego + sensor rig at this scenario's OpenSCENARIO Init LanePosition.
        self._run_host_script(
            "spawn_sensor_rig.py",
            [
                "--host",
                self.host,
                "--port",
                str(self.port),
                "--xosc",
                str(xosc_path),
            ],
            timeout_sec=60.0,
        )
        time.sleep(settle_sec)

        # Execute closed-loop OpenSCENARIO + Autoware 2.1.1 headlessly (no log.txt pollution).
        self._run_host_script(
            "run_scenario.py",
            [
                "--host",
                self.host,
                "--port",
                str(self.port),
                "--container",
                self.container_name,
                "--xosc",
                str(xosc_path),
                "--max-time",
                str(max_time_sec),
                "--headless",
                "--no-esmini-log",
                "--summary-json",
                str(summary_path),
            ],
            timeout_sec=180.0,
        )

        self.assertTrue(summary_path.is_file(), f"Missing scenario summary JSON: {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        print(
            f"[autoware2-e2e] {xosc_path.name}: "
            f"goal={summary['reached_goal']} (dist={summary['final_dist_to_goal_m']}m), "
            f"t={summary['sim_time_s']}s, driven={summary['distance_driven_m']}m, "
            f"peak={summary['peak_speed_kmh']} km/h, "
            f"min_cruise={summary['min_speed_after_cruise_kmh']} km/h, "
            f"min_gap={summary['closest_npc_gap_m']}m ({summary['closest_npc_name']}), "
            f"collisions={summary['collision_count']}"
        )
        return summary

    # -------------------------------------------------------------------------
    # Test 0: Offline Config, HD Map & OpenSCENARIO Validation
    # -------------------------------------------------------------------------
    def test_00_offline_autoware2_assets_and_scenarios(self) -> None:
        """Verify Autoware 2.1.1 configs, Town10HD HD maps, and OpenSCENARIO XML fixtures."""
        sensors_yaml = EXAMPLE_DIR / "configs" / "sensors.yaml"
        self.assertTrue(sensors_yaml.is_file(), f"Missing {sensors_yaml}")
        sensors_cfg = yaml.safe_load(sensors_yaml.read_text(encoding="utf-8"))
        self.assertIn("vehicle", sensors_cfg)
        enabled_names = {
            s["name"] for s in sensors_cfg.get("sensors", []) if s.get("enabled", True)
        }
        for required_sensor in ("velodyne_top", "tamagawa_imu", "autoware_gnss", "cam_front"):
            self.assertIn(required_sensor, enabled_names)

        launch_xml = EXAMPLE_DIR / "configs" / "autoware_2_1" / "carla_autoware_2_1.launch.xml"
        self.assertTrue(launch_xml.is_file(), f"Missing {launch_xml}")
        ET.parse(launch_xml)

        map_dir = EXAMPLE_DIR / "maps" / "Town10HD"
        for map_file in (
            "Town10HD_Opt.xodr",
            "lanelet2_map.osm",
            "pointcloud_map.pcd",
            "map_projector_info.yaml",
        ):
            fp = map_dir / map_file
            self.assertTrue(fp.is_file(), f"Missing Town10HD map asset: {fp}")
            self.assertGreater(fp.stat().st_size, 0, f"Empty Town10HD map asset: {fp}")

        # Verify both OpenSCENARIO files parse and target the expected Town10HD lanes.
        for xosc_file, expected_lane in ((CUT_IN_XOSC, "-1"), (PEDESTRIAN_XOSC, "-2")):
            self.assertTrue(xosc_file.is_file(), f"Missing OpenSCENARIO file: {xosc_file}")
            root = ET.parse(xosc_file).getroot()
            ego_lane = None
            for priv in root.findall(".//Init/Actions/Private"):
                if priv.attrib.get("entityRef") == "ego":
                    lp = priv.find(".//LanePosition")
                    if lp is not None:
                        ego_lane = lp.attrib.get("laneId")
            self.assertEqual(
                ego_lane,
                expected_lane,
                f"Expected Ego laneId={expected_lane} in {xosc_file.name}, got {ego_lane}",
            )

    # -------------------------------------------------------------------------
    # Test 1: Headless Closed-Loop Cut-In Scenario
    # -------------------------------------------------------------------------
    def test_01_headless_cut_in_scenario(self) -> None:
        """Headless E2E Scenario 1: Smooth vehicle cut-in (town10hd_autoware_cut_in.xosc)."""
        summary = self._run_closed_loop_scenario(
            xosc_path=CUT_IN_XOSC,
            summary_name="cut_in_summary.json",
            settle_sec=2.0,
            max_time_sec=45.0,
        )

        self.assertTrue(summary["reached_goal"], f"Ego did not reach goal: {summary}")
        self.assertLess(summary["final_dist_to_goal_m"], 4.5, f"Too far from goal: {summary}")
        self.assertEqual(summary["collision_count"], 0, f"Unexpected collisions: {summary}")
        self.assertGreaterEqual(summary["distance_driven_m"], 75.0, f"Distance too short: {summary}")
        self.assertGreaterEqual(summary["peak_speed_kmh"], 12.0, f"Ego never reached cruise speed: {summary}")
        self.assertIsNotNone(summary["min_speed_after_cruise_kmh"], f"Missing cruise telemetry: {summary}")
        self.assertLessEqual(
            summary["min_speed_after_cruise_kmh"],
            10.0,
            f"Ego did not decelerate to yield for cut-in NPC: {summary}",
        )
        self.assertIsNotNone(summary["closest_npc_gap_m"], f"No NPC tracked during cut-in: {summary}")
        self.assertGreaterEqual(
            summary["closest_npc_gap_m"],
            5.0,
            f"Unsafe separation from NPC during cut-in: {summary}",
        )
        self.assertLessEqual(
            summary["closest_npc_gap_m"],
            20.0,
            f"Cut-in NPC never interacted within expected proximity: {summary}",
        )
        self.assertLessEqual(summary["sim_time_s"], 45.0, f"Scenario exceeded time budget: {summary}")

    # -------------------------------------------------------------------------
    # Test 2: Headless Closed-Loop Pedestrian Crossing Scenario
    # -------------------------------------------------------------------------
    def test_02_headless_pedestrian_crossing_scenario(self) -> None:
        """Headless E2E Scenario 2: Right-lane pedestrian crossing (town10hd_autoware_pedestrian_crossing.xosc)."""
        summary = self._run_closed_loop_scenario(
            xosc_path=PEDESTRIAN_XOSC,
            summary_name="pedestrian_crossing_summary.json",
            settle_sec=3.0,
            max_time_sec=45.0,
        )

        self.assertTrue(summary["reached_goal"], f"Ego did not reach goal: {summary}")
        self.assertLess(summary["final_dist_to_goal_m"], 4.5, f"Too far from goal: {summary}")
        self.assertEqual(summary["collision_count"], 0, f"Unexpected collisions: {summary}")
        self.assertGreaterEqual(summary["distance_driven_m"], 75.0, f"Distance too short: {summary}")
        self.assertGreaterEqual(summary["peak_speed_kmh"], 12.0, f"Ego never reached cruise speed: {summary}")
        self.assertIsNotNone(summary["min_speed_after_cruise_kmh"], f"Missing cruise telemetry: {summary}")
        self.assertLessEqual(
            summary["min_speed_after_cruise_kmh"],
            2.0,
            f"Ego did not brake to a stop for crossing pedestrian: {summary}",
        )
        self.assertIsNotNone(summary["closest_npc_gap_m"], f"No pedestrian tracked: {summary}")
        self.assertGreaterEqual(
            summary["closest_npc_gap_m"],
            2.5,
            f"Unsafe separation from crossing pedestrian: {summary}",
        )
        self.assertLessEqual(
            summary["closest_npc_gap_m"],
            12.0,
            f"Pedestrian never entered expected interaction range: {summary}",
        )
        self.assertLessEqual(summary["sim_time_s"], 45.0, f"Scenario exceeded time budget: {summary}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Headless E2E Test Suite for CARLA 1.0 + Classical Autoware 2.1.1 Scenarios"
    )
    parser.add_argument("--host", default=os.environ.get("CARLA_E2E_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("CARLA_E2E_PORT", "2000")))
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="Run only offline asset/config/OpenSCENARIO checks (skip CARLA & Docker).",
    )
    parser.add_argument(
        "--package-dir",
        default=os.environ.get("CARLA_SHIPPED_PACKAGE_PATH") or None,
        help="Path to packaged CARLA build (e.g. Build/Package/Carla-1.0-Mac-Shipping).",
    )
    parser.add_argument(
        "--image",
        default=os.environ.get("AUTOWARE_E2E_IMAGE", DEFAULT_AUTOWARE_IMAGE),
        help=f"Autoware Docker image (default: {DEFAULT_AUTOWARE_IMAGE})",
    )
    parser.add_argument(
        "--container-name",
        default=os.environ.get("AUTOWARE_E2E_CONTAINER", DEFAULT_CONTAINER_NAME),
        help=f"Docker container name for E2E run (default: {DEFAULT_CONTAINER_NAME})",
    )
    parser.add_argument(
        "--reuse-running",
        action="store_true",
        help="Reuse an already-running ROS2-enabled CARLA server and Autoware container.",
    )
    parser.add_argument(
        "--scenario",
        choices=("all", "cut_in", "pedestrian_crossing"),
        default="all",
        help="Run both scenarios or a single scenario (default: all).",
    )
    args, _unknown = parser.parse_known_args()

    Autoware2ClosedLoopE2ETest.host = args.host
    Autoware2ClosedLoopE2ETest.port = args.port
    Autoware2ClosedLoopE2ETest.offline_only = (
        args.offline_only or os.environ.get("CARLA_E2E_OFFLINE_ONLY", "0") == "1"
    )
    Autoware2ClosedLoopE2ETest.package_dir = args.package_dir
    Autoware2ClosedLoopE2ETest.autoware_image = args.image
    Autoware2ClosedLoopE2ETest.container_name = args.container_name
    Autoware2ClosedLoopE2ETest.reuse_running = args.reuse_running

    suite = unittest.TestSuite()
    suite.addTest(Autoware2ClosedLoopE2ETest("test_00_offline_autoware2_assets_and_scenarios"))
    if args.scenario in ("all", "cut_in"):
        suite.addTest(Autoware2ClosedLoopE2ETest("test_01_headless_cut_in_scenario"))
    if args.scenario in ("all", "pedestrian_crossing"):
        suite.addTest(Autoware2ClosedLoopE2ETest("test_02_headless_pedestrian_crossing_scenario"))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
