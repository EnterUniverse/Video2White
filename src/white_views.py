"""Matched lighting for the source scene and simplified scene, plus alternate camera checks."""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from white import white_materials


def run(case):
    plan = json.loads((case / "white-plan.json").read_text())
    original = case / (plan["source_stage"] + ".blend")
    meta = json.loads((case / "input.json").read_text())
    for alt, src in [(False, original), (True, case / "white.blend")]:
        bpy.ops.wm.open_mainfile(filepath=str(src))
        s = bpy.context.scene
        white_materials(s)
        s.render.resolution_percentage = min(
            100, round(64000 / max(meta["width"], meta["height"]))
        )
        dest = case / ("white-alternate" if alt else "before-white")
        dest.mkdir(exist_ok=True)
        frames = range(meta["frames"])
        main = s.camera
        if alt:
            states = json.loads((case / "white-state.json").read_text())
            j = next(
                (j for j, r in enumerate(states["roots"]) if r["role"] == "target"),
                int(
                    np.argmax(
                        [max(0, r["anchors"][0][2] - r["anchors"][0][0]) for r in states["roots"]]
                    )
                ),
            )
            frames = np.linspace(0, meta["frames"] - 1, 8).round().astype(int)
            orbit = main.copy()
            s.collection.objects.link(orbit)
            orbit.animation_data_clear()
            orbit.constraints.clear()
            orbit.parent = None
        for t in frames:
            s.camera = main
            s.frame_set(int(t) + 1)
            if alt:
                target = Vector(states["frames"][t]["objects"][j]["center"])
                cm = main.matrix_world.copy()
                rotate = Matrix.Rotation(
                    math.radians(20), 4, cm.to_quaternion() @ Vector((0, 1, 0))
                )
                orbit.matrix_world = (
                    Matrix.Translation(target) @ rotate @ Matrix.Translation(-target) @ cm
                )
                s.camera = orbit
            s.render.filepath = str(dest / f"{t+1:04}.png")
            bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    run(Path(sys.argv[-1]).resolve())
