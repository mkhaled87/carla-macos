#!/usr/bin/env python3
"""Run the guarded release material repair before a cook."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    args = parser.parse_args()

    engine = args.engine.expanduser().resolve()
    project = args.project.expanduser().resolve()

    if os.name == "nt":
        editor = engine / "Engine/Binaries/Win64/UnrealEditor-Cmd.exe"
    elif sys.platform == "darwin":
        editor = engine / "Engine/Binaries/Mac/UnrealEditor-Cmd"
    else:
        editor = engine / "Engine/Binaries/Linux/UnrealEditor-Cmd"
    script = Path(__file__).resolve().with_name("fix_release_materials.py")

    with tempfile.TemporaryDirectory(prefix="carla-material-repair-") as directory:
        result = Path(directory) / "result"
        env = os.environ.copy()
        env["CARLA_RELEASE_MATERIAL_REPAIR_RESULT"] = str(result)
        command = [
            str(editor), str(project), "-run=pythonscript", "-script={}".format(script),
            "-unattended", "-nop4", "-nosplash", "-nosound", "-NullRHI",
            "-stdout", "-FullStdOutLogOutput",
        ]
        print("Running release material repair before cook", flush=True)
        try:
            completed = subprocess.run(command, env=env)
        except OSError as error:
            sys.exit("Cannot run release material repair: {}".format(error))
        if completed.returncode != 0:
            sys.exit("Release material repair editor exited with code {}".format(completed.returncode))
        if not result.is_file() or result.read_text(encoding="utf-8") != "ok\n":
            sys.exit("Release material repair did not report success; see the editor log")


if __name__ == "__main__":
    main()
