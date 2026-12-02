"""Build the scene selected for deployment after the RGB-only simplification plan is ready."""

import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from runtime import blender


def export(case):
    deadline = time.monotonic() + 1200
    while not (case / "white-plan.json").exists():
        if time.monotonic() > deadline:
            raise TimeoutError(case)
        time.sleep(4)
    plan = json.loads((case / "white-plan.json").read_text())
    env = os.environ.copy()
    with (case / "white-render.log").open("w") as log:
        subprocess.run(
            [
                blender(),
                "-b",
                case / (plan["source_stage"] + ".blend"),
                "-t",
                "4",
                "--python-exit-code",
                "1",
                "-P",
                Path(__file__).with_name("white.py"),
                "--",
                case,
            ],
            env=env,
            stdout=log,
            stderr=log,
            check=True,
        )
    print(case.name, flush=True)


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        tasks = [
            pool.submit(export, c.resolve())
            for c in sorted((Path(sys.argv[1]) / "cases").iterdir())
        ]
        for t in concurrent.futures.as_completed(tasks):
            t.result()
