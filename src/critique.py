"""Second RGB-only model pass: review persistent identities against same-time Blender output."""

from runtime import AGENT_MODEL
import argparse
import concurrent.futures
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from solve import ids

PROMPT = """Review this single RGB video and its draft 3D reconstruction. In every row, LEFT is the source and RIGHT is a diagnostic image with the rendered instances highlighted. Review eight time-aligned rows. Each root below has an index/color and a proposed semantic interpretation. Determine the true physical correspondence through time. A vessel seen from above often looks like a circle when upright and elongated when tilted. Verify identity using hands, approach, return position and neighboring objects. Explicitly inspect the start, midpoint and end, including items that were thought to enter or leave view. Assign tabletop interaction role by function (utensil doing the work or container pouring FROM = tool, recipient/acted-on = target). For outdoor subjects use subject. Assign exactly one tool and one target if the draft contains those two roles. Avoid guessing a new object's identity under total occlusion. For each root produce eight tight bounding boxes enclosing the SAME source object, in 0..1000 coordinates normalized to the single LEFT image (exclude label strip). Use all zeros only when entirely invisible. If actual support persists (e.g. car's wheels on road) set support=ground; free for carried objects or water. Grounded and visible are distinct. Never consult external files or tools. Return JSON only as {"roots":[{"name":"exact existing root name","semantic":"noun","role":"tool|target|subject","anchors":[[x0,y0,x1,y1],...],"reason":"short evidence about identity and frames","support":"free|ground"}]}. Match the physical shape and position across time rather than just copying draft labels. The host will fit the actual 3D assemblies using these observations."""


def critique(case):
    deadline = time.monotonic() + 1600
    while not (case / "initial.ok").is_file():
        if time.monotonic() > deadline:
            raise TimeoutError(case)
        time.sleep(4)
    if (case / "critique.json").is_file():
        return
    meta = json.loads((case / "input.json").read_text())
    state = json.loads((case / "initial-state.json").read_text())
    cap = cv2.VideoCapture(meta["video"])
    colors = [(84, 180, 255), (255, 180, 70), (150, 255, 120), (255, 100, 200)]
    rows = []
    for t in meta["anchor_frames"]:
        cap.set(1, t)
        ok, im = cap.read()
        assert ok
        h = round(350 * meta["height"] / meta["width"])
        im = cv2.resize(im, (350, h))
        idmap = ids(case / "initial-ids" / f"{t:04}.png")
        panel = np.full_like(im, 44)
        idmap = cv2.resize(idmap.astype("uint8"), (350, h), interpolation=cv2.INTER_NEAREST)
        for j, r in enumerate(state["roots"]):
            panel[idmap == j + 1] = colors[j % len(colors)]
        row = np.hstack([im, panel])
        header = np.zeros((21, 700, 3), np.uint8)
        cv2.putText(header, f"frame {t+1}", (5, 15), 0, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        rows.append(np.vstack([header, row]))
    cap.release()
    # Four rows per column keeps all observations legible to the vision encoder.
    cv2.imwrite(
        str(case / "critique-input.jpg"), np.hstack([np.vstack(rows[:4]), np.vstack(rows[4:])])
    )
    names = [
        dict(
            name=r["name"],
            semantic=r["semantic"],
            role=r["role"],
            color_bgr=colors[i % len(colors)],
        )
        for i, r in enumerate(state["roots"])
    ]
    prompt = (
        PROMPT
        + "\nFrames read down the left column then down the right. Root colors (BGR): "
        + json.dumps(names)
    )
    with tempfile.TemporaryDirectory() as tmp, (case / "critique.log").open("w") as log:
        subprocess.run(
            [
                "codex",
                "exec",
                "--ephemeral",
                "--skip-git-repo-check",
                "-m",
                AGENT_MODEL,
                "-s",
                "read-only",
                "-c",
                'model_reasoning_effort="high"',
                "-C",
                tmp,
                "-i",
                str((case / "critique-input.jpg").resolve()),
                "-o",
                str((case / "critique-response.txt").resolve()),
                "-",
            ],
            input=prompt,
            text=True,
            stdout=log,
            stderr=log,
            check=True,
            timeout=700,
        )
    txt = (case / "critique-response.txt").read_text()
    data = json.loads(txt[txt.index("{") : txt.rindex("}") + 1])
    assert {r["name"] for r in data["roots"]} == {r["name"] for r in names}
    for r in data["roots"]:
        assert np.asarray(r["anchors"]).shape == (8, 4)
    (case / "critique.json").write_text(json.dumps(data, indent=2))
    print(case.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        tasks = [
            pool.submit(critique, a.out / "cases" / v.stem)
            for v in sorted(
                (a.out / "inputs").glob("*.mp4"),
                key=lambda v: (not (a.out / "cases" / v.stem / "initial.ok").exists(), v.stem),
            )
        ]
        for t in concurrent.futures.as_completed(tasks):
            t.result()
