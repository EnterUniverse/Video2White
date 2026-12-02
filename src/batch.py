"""Execute one post-authoring stage across a batch, starting cases as observations arrive."""

import argparse
import concurrent.futures
import os
import subprocess
import sys
import time
from pathlib import Path

from runtime import blender

HERE = Path(__file__).resolve().parent


def stage(case, name):
    required = {
        "initial": "model.py",
        "observe": "initial.ok",
        "solve": "observe.ok",
        "mask": "solve.ok",
        "depthfit": "solve.ok",
        "verify": "depthfit.ok",
        "full": "verify.ok",
        "retrack": "critique.json",
        "recover": "retrack.ok",
        "reviewed": "recover.ok",
        "choose": "reviewed.ok",
        "selected": "choose.ok",
    }[name]
    deadline = time.monotonic() + 1800
    while (
        not (case / required).exists()
        or not (case / "depth.npz").exists()
        or (name == "verify" and not (case / "mask.ok").exists())
        or (name == "recover" and not (case / "full.ok").exists())
    ):
        if time.monotonic() > deadline:
            raise TimeoutError(f"{case.name} missing {required}")
        time.sleep(4)
    if (case / (name + ".ok")).exists():
        return
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    if name in {"observe", "solve", "verify", "retrack", "recover", "choose"}:
        cmd = [
            sys.executable,
            HERE
            / ({"verify": "verify_edit.py", "retrack": "observe.py"}.get(name, name + ".py")),
            case,
        ]
        if name == "retrack":
            cmd.append("--review")
    else:
        cmd = [blender(), "-b"]
        if name != "initial":
            cmd.append(case / "initial.blend")
        cmd += ["-t", "4", "--python-exit-code", "1", "-P", HERE / "scene.py", "--", case, name]
    with (case / (name + ".log")).open("w") as f:
        subprocess.run(list(map(str, cmd)), env=env, stdout=f, stderr=f, check=True)
    (case / (name + ".ok")).write_text("complete\n")
    print(case.name, name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "stage",
        choices=[
            "initial",
            "observe",
            "solve",
            "mask",
            "depthfit",
            "verify",
            "full",
            "retrack",
            "recover",
            "reviewed",
            "choose",
            "selected",
        ],
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--names", nargs="+")
    a = p.parse_args()
    names = a.names or sorted(v.stem for v in (a.out / "inputs").glob("*.mp4"))
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        tasks = {pool.submit(stage, (a.out / "cases" / n).resolve(), a.stage): n for n in names}
        failed = []
        for job in concurrent.futures.as_completed(tasks):
            try:
                job.result()
            except Exception as error:
                failed.append(tasks[job])
                print("FAILED", tasks[job], error, flush=True)
    if failed:
        sys.exit(1)
