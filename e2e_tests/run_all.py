#!/usr/bin/env python3
"""
Master End-to-End (E2E) Regression Test Runner for CARLA Releases.

Runs two E2E phases in order:
  1. Map Maker milestones (`e2e_tests/m*/test_*.py`) against a shared headless CARLA server.
  2. Closed-loop Autoware 2.1.1 scenarios (`e2e_tests/autoware2/test_autoware2_e2e.py`) against
     a dedicated headless CARLA server with native ROS 2 + CycloneDDS enabled and Docker.

Use `--suite map-maker`, `--suite autoware2`, `--skip-autoware`, `--milestone mN`, or
`--offline-only` to narrow execution.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import time

E2E_DIR = Path(__file__).resolve().parent
REPO_ROOT = E2E_DIR.parent
LOCAL_TMP_DIR = REPO_ROOT / ".tmp"
LOCAL_TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(LOCAL_TMP_DIR)
import tempfile  # noqa: E402

tempfile.tempdir = str(LOCAL_TMP_DIR)

sys.path.insert(0, str(E2E_DIR / "m1_osm2odr"))

from test_m1_osm2odr import find_unreal_editor_binary, is_port_open  # noqa: E402


def milestone_sort_key(p: Path) -> tuple[int, str]:
    m = re.match(r"^m(\d+)", p.parent.name.lower())
    return (int(m.group(1)) if m else 999, p.name)


def run_map_maker_suites(
    test_scripts: list[Path],
    args: argparse.Namespace,
    env: dict[str, str],
) -> list[tuple[str, int, float]]:
    """Run Map Maker milestone E2E suites with an automatically managed headless CARLA server."""
    if not test_scripts:
        return []

    server_proc: subprocess.Popen[bytes] | None = None
    log_handle = None
    results: list[tuple[str, int, float]] = []

    try:
        if not args.offline_only and not is_port_open(args.host, args.port):
            editor_bin = find_unreal_editor_binary(REPO_ROOT)
            uproject = REPO_ROOT / "Unreal/CarlaUnreal/CarlaUnreal.uproject"
            if editor_bin is not None and uproject.is_file():
                log_path = LOCAL_TMP_DIR / f"carla_e2e_suite_{args.port}.log"
                print(
                    f"[e2e] Starting headless CARLA server on {args.host}:{args.port} "
                    f"(log: {log_path})..."
                )
                log_handle = log_path.open("w", encoding="utf-8")
                server_proc = subprocess.Popen(
                    [
                        str(editor_bin),
                        str(uproject),
                        "OpenDriveMap",
                        "-game",
                        "-RenderOffScreen",
                        "-notrace",
                        "-nosound",
                        "-stdout",
                        f"-carla-rpc-port={args.port}",
                    ],
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                )
                for _ in range(120):
                    if server_proc.poll() is not None:
                        print(
                            f"[e2e] ERROR: Server exited early with code {server_proc.returncode}"
                        )
                        return [("carla-server-startup", server_proc.returncode or 1, 0.0)]
                    if is_port_open(args.host, args.port):
                        break
                    time.sleep(1.0)

        for script in test_scripts:
            suite_name = f"{script.parent.name}/{script.name}"
            print(f"\n{'=' * 72}\n[e2e] Running {suite_name}\n{'=' * 72}")
            t0 = time.monotonic()
            cmd = [sys.executable, str(script), "--host", args.host, "--port", str(args.port)]
            if args.offline_only:
                cmd.append("--offline-only")
            rc = subprocess.call(cmd, cwd=str(REPO_ROOT), env=env)
            elapsed = time.monotonic() - t0
            results.append((suite_name, rc, elapsed))
        return results
    finally:
        if server_proc is not None:
            print("[e2e] Stopping managed CARLA server...")
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()
                server_proc.wait(timeout=5)
        if log_handle is not None:
            log_handle.close()


def run_autoware2_suite(
    args: argparse.Namespace,
    env: dict[str, str],
) -> list[tuple[str, int, float]]:
    """Run headless CARLA + Classical Autoware 2.1.1 closed-loop OpenSCENARIO E2E tests."""
    script = E2E_DIR / "autoware2" / "test_autoware2_e2e.py"
    if not script.is_file():
        return []

    suite_name = f"{script.parent.name}/{script.name}"
    print(f"\n{'=' * 72}\n[e2e] Running {suite_name}\n{'=' * 72}")
    t0 = time.monotonic()
    cmd = [sys.executable, str(script), "--host", args.host, "--port", str(args.port)]
    if args.offline_only:
        cmd.append("--offline-only")
    if args.package_dir:
        cmd.extend(["--package-dir", args.package_dir])
    rc = subprocess.call(cmd, cwd=str(REPO_ROOT), env=env)
    elapsed = time.monotonic() - t0
    return [(suite_name, rc, elapsed)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CARLA release E2E test suites.")
    parser.add_argument("--host", default="127.0.0.1", help="CARLA server host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=2000, help="CARLA server RPC port (default: 2000)")
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="Skip live CARLA simulator / Docker tests and run only offline tests.",
    )
    parser.add_argument(
        "--suite",
        choices=("all", "map-maker", "autoware2"),
        default="all",
        help="Which E2E suite group to run (default: all).",
    )
    parser.add_argument(
        "--skip-autoware",
        action="store_true",
        help="Skip the Autoware 2.1.1 closed-loop E2E phase when running --suite all.",
    )
    parser.add_argument(
        "--milestone",
        default="",
        help="Optional Map Maker milestone prefix filter, e.g. 'm1' or 'm5' (implies map-maker only).",
    )
    parser.add_argument(
        "--package-dir",
        default=os.environ.get("CARLA_SHIPPED_PACKAGE_PATH") or "",
        help="Optional packaged CARLA directory to test (forwarded to m5 and autoware2).",
    )
    args = parser.parse_args()

    run_map_maker = args.suite in ("all", "map-maker") or bool(args.milestone)
    run_autoware = (
        args.suite in ("all", "autoware2")
        and not args.skip_autoware
        and not args.milestone
    )

    test_scripts: list[Path] = []
    if run_map_maker:
        test_scripts = sorted(E2E_DIR.glob("m*/test_*.py"), key=milestone_sort_key)
        if args.milestone:
            test_scripts = [
                p for p in test_scripts if p.parent.name.lower().startswith(args.milestone.lower())
            ]
            if not test_scripts:
                print(f"No matching Map Maker E2E test scripts found for --milestone '{args.milestone}'.")
                return 1

    env = os.environ.copy()
    env["CARLA_E2E_HOST"] = args.host
    env["CARLA_E2E_PORT"] = str(args.port)
    env["CARLA_E2E_OFFLINE_ONLY"] = "1" if args.offline_only else "0"
    if args.package_dir:
        env["CARLA_SHIPPED_PACKAGE_PATH"] = str(Path(args.package_dir).expanduser().resolve())

    results: list[tuple[str, int, float]] = []
    if run_map_maker:
        results.extend(run_map_maker_suites(test_scripts, args, env))
    if run_autoware:
        results.extend(run_autoware2_suite(args, env))

    if not results:
        print("No E2E test suites selected.")
        return 1

    print(f"\n{'=' * 72}\nCARLA E2E Regression Summary\n{'=' * 72}")
    all_passed = True
    for suite_name, rc, elapsed in results:
        status = "PASS" if rc == 0 else f"FAIL (rc={rc})"
        if rc != 0:
            all_passed = False
        print(f"  {suite_name:<45} {status:<12} ({elapsed:.1f}s)")
    print("=" * 72)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
