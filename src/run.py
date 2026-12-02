"""One or more new RGB clips to an editable moderately simplified white scene in an isolated output directory."""

import argparse
import concurrent.futures
import subprocess
import os
import sys
from pathlib import Path

from author import author
from runtime import blender
from batch import stage
from critique import critique
from white_plan import plan
from white_batch import export


def run(out, videos, workers, extra_images=(), shot_note=""):
    out = out.resolve()
    inputs = out / "inputs"
    inputs.mkdir(exist_ok=True, parents=True)
    if len(set(v.stem for v in videos)) != len(videos):
        raise ValueError("Give each video a unique stem")
    links = []
    for v in videos:
        name = v.name
        v = v.resolve(strict=True)
        link = inputs / name
        if link.exists() and link.resolve() != v:
            raise ValueError(f"Output already holds a different {v.name}")
        if not link.exists():
            link.symlink_to(v)
        links.append(link)
    here = Path(__file__).resolve().parent
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(author, v, out, extra_images, shot_note) for v in links]
        subprocess.run([sys.executable, here / "depth.py", out, *links], check=True)
        for job in jobs:
            job.result()
    for v in links:
        c = out / "cases" / v.stem
        stage(c, "initial")
        env = os.environ.copy()
        with (c / "inventory.log").open("w") as log:
            subprocess.run(
                [
                    blender(),
                    "-b",
                    c / "initial.blend",
                    "-t",
                    "2",
                    "--python-exit-code",
                    "1",
                    "-P",
                    here / "inventory.py",
                    "--",
                    c,
                ],
                env=env,
                stdout=log,
                stderr=log,
                check=True,
            )
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            jobs = [pool.submit(critique, c)]
            for name in ("observe", "solve", "mask", "depthfit", "verify", "full"):
                stage(c, name)
            for job in jobs:
                job.result()
        for name in ("retrack", "recover", "reviewed", "choose", "selected"):
            stage(c, name)
        plan(c)
        export(c)
        subprocess.run([sys.executable, here / "present.py", "--case", c], check=True)
        print(c / "white.blend", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("videos", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    run(a.out, a.videos, a.workers)
