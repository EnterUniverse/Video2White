"""Package the native timeline and matched before/after inspection from saved Blender scenes."""

import argparse
import concurrent.futures
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

from runtime import blender
import sys
from media import panel, video


def make(case):
    case = case.resolve()
    meta = json.loads((case / "input.json").read_text())
    env = os.environ.copy()
    if (
        not (case / "white-alternate" / f"{meta['frames']:04}.png").exists()
        or (case / "white-alternate" / f"{meta['frames']:04}.png").stat().st_mtime
        < (case / "white.blend").stat().st_mtime
    ):
        generate_views(case, env)
    encode(case, meta)


def generate_views(case, env):
    with (case / "white-views.log").open("w") as log:
        subprocess.run(
            [
                blender(),
                "-b",
                "-t",
                "3",
                "--python-exit-code",
                "1",
                "-P",
                Path(__file__).with_name("white_views.py"),
                "--",
                case,
            ],
            env=env,
            stdout=log,
            stderr=log,
            check=True,
        )


def encode(case, meta):
    n = meta["frames"]
    frames = sorted((case / "white-frames").glob("*.png"))
    assert len(frames) == n

    def whites():
        for p in frames:
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            yield cv2.copyMakeBorder(img, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)

    video(case / "white.mp4", whites(), meta["fps"])
    cam = cv2.VideoCapture(meta["video"])
    stills = []
    sample = set(np.linspace(0, n - 1, 8).round().astype(int)[[0, 3, 6]])

    def sequence():
        for t, p in enumerate(frames):
            ok, im = cam.read()
            assert ok
            after = cv2.imread(str(p))
            before = cv2.imread(str(case / "before-white" / p.name))
            if t in sample:
                alt = cv2.imread(str(case / "white-alternate" / p.name))
                stills.append(
                    np.hstack(
                        [
                            panel(img, caption, 340, 215)
                            for img, caption in [
                                (im, f"RGB / frame {t+1}"),
                                (before, "Before simplification"),
                                (after, "Delivered clay"),
                                (alt, "20 degree inspection view"),
                            ]
                        ]
                    )
                )
            yield np.hstack(
                [
                    panel(im, "Input / frame " + str(t + 1), 480, 300),
                    panel(after, "Editable white model", 480, 300),
                ]
            )

    video(case / "comparison.mp4", sequence(), meta["fps"])
    cam.release()
    cv2.imwrite(str(case / "inspection.jpg"), np.vstack(stills))
    print(case.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--case", type=Path, required=True)
    make(p.parse_args().case)
