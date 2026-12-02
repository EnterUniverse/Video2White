"""Author an editable L1 Blender scene and annotate its persistent roots from RGB only."""

import argparse
import concurrent.futures
import json
import re
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from runtime import ROOT, PAPER, AGENT_MODEL

CONTRACT = """
Use the eight time-ordered RGB panels. Produce executable Blender Python ONLY. No tools, files, external imports (except bpy, mathutils, math, numpy, random), network, saves, renders or handlers. The host runs the script in a fresh empty Blender 5.2 scene with a World. Do not reset the scene. Create one camera, plain neutral clay objects, a stable world, geometry and keyframed motion of each important subject, necessary arms/hands, support and a few key fixed scene boundaries. Use geometry and motion rather than texture for recognition. For a fixed viewpoint keep the camera fixed. Plan stage in world Z-up; solid ground or tabletop top at world Z=0 if flat. Reproduce the actual tilt, lifts, attachment and separation. Aim for under 80 mesh pieces. Build physically reasonable hollow containers if the tool enters the interior. Use only simple individual or compound geometry, no video or image stand-ins. Native frame count and render size supplied below. Prefer standard bpy mesh operators, parent local geometry correctly, explicitly set scene.camera. Avoid external dependencies, shader material nodes, deprecated animation API.

Evaluation interface, essential: give each of the one or two main physical subjects (in tabletop scenes the manipulated tool and the target object, in outdoor scenes the principal moving subject or subjects) a persistent PARENTLESS Empty root at the center of its occupied 3D extent. Mesh parts and animation under it. Put name in root["semantic"] as a short specific English noun. Tag root["interaction_role"] "tool", "target", or "subject". Tag root["support_mode"] "ground" only if always physically grounded, otherwise "free" (including lifted objects). Tag root["mask_anchors"] with a string containing a JSON array of eight rows [xmin,ymin,xmax,ymax] measured manually from the corresponding source panels, normalized 0..1000 within the single image area (ignore header). Bound the whole actual object, exclude hands and other objects. Give [0,0,0,0] when invisible. Do not inflate a tight box to include a carried object in a hand. Tag each solid static obstruction by setting obj["barrier"]=True, e.g. curb or rail inside a vehicle's trajectory. Group attached island parts if necessary under one parentless Empty with ["barrier"]=True. Exclude intentional supports, walls off road if irrelevant and interacting objects from barrier tags. For limbs following an object make them separately editable. Set timing on native frame 1..N. All output code is consumed as the scene program; do not output notes. Host will fit the rendered roots to segmented RGB observations and independent estimated depth and check the saved geometry.
"""


def prepare(video, out):
    case = out / "cases" / video.stem
    case.mkdir(exist_ok=True, parents=True)
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(7))
    w, h, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
    indices = np.linspace(0, n - 1, 8).round().astype(int)
    tiles = []
    for t in indices:
        cap.set(1, int(t))
        ok, frame = cap.read()
        assert ok, video
        tile = cv2.resize(frame, (400, round(400 * h / w)))
        header = np.zeros((24, 400, 3), np.uint8)
        cv2.putText(
            header, f"frame {t+1} / {n}", (5, 18), 0, 0.52, (250, 250, 250), 1, cv2.LINE_AA
        )
        tiles.append(np.vstack([header, tile]))
    cap.release()
    cv2.imwrite(
        str(case / "rgb.jpg"), np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, 8, 2)])
    )
    meta = dict(
        video=str(video.absolute()),
        frames=n,
        width=w,
        height=h,
        fps=fps,
        anchor_frames=indices.tolist(),
    )
    (case / "input.json").write_text(json.dumps(meta, indent=2))
    return case, meta


def author(video, out, extra_images=(), shot_note=""):
    case, meta = prepare(video, out)
    if (case / "model.py").exists():
        return
    prompt = (
        PAPER.read_text()
        .replace("<VIDEO_PATH>", "supplied RGB observations")
        .replace("<OUTPUT_DIR>", "host-managed output")
    )
    prompt += (
        CONTRACT
        + f"\nN={meta['frames']}, fps={meta['fps']}, image={meta['width']}x{meta['height']}."
    )
    if shot_note:
        prompt += "\n" + shot_note
    image_args = [value for path in extra_images for value in ("-i", str(Path(path).resolve()))]
    with tempfile.TemporaryDirectory() as tmp, (case / "model.log").open("w") as log:
        subprocess.run(
            [
                "codex",
                "exec",
                "--ephemeral",
                "--skip-git-repo-check",
                "-s",
                "read-only",
                "-m",
                AGENT_MODEL,
                "-c",
                'model_reasoning_effort="high"',
                "-C",
                tmp,
                "-i",
                str((case / "rgb.jpg").resolve()),
                *image_args,
                "-o",
                str((case / "response.txt").resolve()),
                "-",
            ],
            input=prompt,
            text=True,
            stdout=log,
            stderr=log,
            check=True,
            timeout=1100,
        )
    response = (case / "response.txt").read_text().strip()
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", response, re.S)
    src = max(blocks, key=len) if blocks else response
    compile(src, str(case / "model.py"), "exec")
    (case / "model.py").write_text(src)
    print("authored", video.stem, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("videos", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(author, v, args.out) for v in args.videos]
        for job in concurrent.futures.as_completed(jobs):
            job.result()
