"""Plan a restrained simplification using actual authored geometry, source RGB and clay renders."""

import concurrent.futures
from runtime import AGENT_MODEL
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

PROMPT = """You are preparing a readable untextured clay previs, modestly simpler than the draft. Look at the original and its structural draft rendered at the same times. Believable proportions, silhouette, actions and interaction matter. The user rejected one-box representations. Preserve recognizable shapes: wheels and cabin for vehicles, handles and open rims for containers, head/torso and articulated legs for animals, hands and arms on objects. Keep the tabletop with enough base to read as a table, important obstacles, foreground occluders and a few background landmarks. Select only redundant decorative or distracting meshes for removal. Drop peripheral clutter before touching actors; keep meaningful depth cues. Do not remove a necessary support, wheel, complete body, hand, tool end, railing needed for the event or invent surfaces. If already simple, keep it. Return JSON only {"drop_ids":[...], "reason":"one sentence", "keep_cues":["...", "..."]}. IDs refer to the inventory, not the image. Do not use tools."""


def plan(case):
    if (case / "white-plan.json").exists():
        return
    spec = json.loads((case / "initial-state.json").read_text())
    role = {r["role"] for r in spec["roots"]}
    route = "selected" if {"tool", "target"} <= role else "full"
    meta = json.loads((case / "input.json").read_text())
    src = cv2.VideoCapture(meta["video"])
    chroma = case / ("selected-clay" if route == "selected" else "clay")
    rows = []
    for t in np.linspace(0, meta["frames"] - 1, 6).round().astype(int):
        src.set(1, int(t))
        ok, im = src.read()
        assert ok
        render = cv2.imread(str(chroma / f"{t+1:04}.png"))
        size = (320, round(320 * im.shape[0] / im.shape[1]))
        rows.append(np.hstack([cv2.resize(im, size), cv2.resize(render, size)]))
    src.release()
    cv2.imwrite(
        str(case / "white-review.jpg"), np.hstack([np.vstack(rows[:3]), np.vstack(rows[3:])])
    )
    inventory = json.loads((case / "inventory.json").read_text())
    prompt = (
        PROMPT
        + " Each row is source left and draft right.\n"
        + "\n".join(f"{v['id']} {v['name']} (primary={v['primary']})" for v in inventory)
    )
    with tempfile.TemporaryDirectory() as tmp, (case / "white-plan.log").open("w") as log:
        subprocess.run(
            [
                "codex",
                "exec",
                "--ephemeral",
                "--skip-git-repo-check",
                "-m",
                AGENT_MODEL,
                "-c",
                'model_reasoning_effort="medium"',
                "-s",
                "read-only",
                "-C",
                tmp,
                "-i",
                str((case / "white-review.jpg").resolve()),
                "-o",
                str((case / "white-response.txt").resolve()),
                "-",
            ],
            input=prompt,
            text=True,
            stdout=log,
            stderr=log,
            check=True,
            timeout=600,
        )
    text = (case / "white-response.txt").read_text()
    data = json.loads(text[text.index("{") : text.rindex("}") + 1])
    data["source_stage"] = route
    (case / "white-plan.json").write_text(json.dumps(data, indent=2))
    print(case.name, flush=True)


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        tasks = [pool.submit(plan, c) for c in sorted((out / "cases").iterdir())]
        for task in concurrent.futures.as_completed(tasks):
            task.result()
