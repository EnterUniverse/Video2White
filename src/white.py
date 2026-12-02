"""Produce a moderately simplified, recognizable white model from the verified structural scene."""

import json
import re
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene import activate_clay, ancestors, children_meshes, extract, render, roots_of


def white_materials(scene):
    activate_clay(scene)
    shade = scene.display.shading
    shade.color_type = "OBJECT"
    shade.shadow_intensity = 0.15
    shade.studiolight_intensity = 1.3
    scene.view_settings.exposure = 0.8
    shade.show_object_outline = False
    shade.cavity_ridge_factor = 1.05
    shade.cavity_valley_factor = 1.12
    scene.world.color = (0.63, 0.63, 0.63)
    for obj in scene.objects:
        if obj.type not in {"MESH", "CURVE"}:
            continue
        name = obj.name.lower()
        mats = " ".join(
            slot.material.name.lower() for slot in obj.material_slots if slot.material
        )
        primary = any("interaction_role" in p for p in [obj, *ancestors(obj)])
        value = 0.92 if primary else 0.80
        if any(
            w in name + " " + mats
            for w in (
                "tire",
                "tyre",
                "rubber",
                "glazing",
                "window pane",
                "windshield",
                "windscreen",
                "architectural openings",
                "wheel center",
            )
        ):
            value = 0.42 if primary else 0.54
        elif any(
            w in name
            for w in (
                "asphalt",
                "road surface",
                "continuous through",
                "ground",
                "room floor",
                "terrain",
                "water surface",
                "pond surface",
            )
        ):
            value = 0.62
        elif any(
            w in name
            for w in (
                "hair",
                "sleeve",
                "collar",
                "trouser",
                "garment",
                "shirt",
                "coat",
                "jacket",
                "torso",
                "jeans",
            )
        ):
            value = 0.67
        elif any(w in name for w in ("hand", "palm", "finger", "head", "lip", "rim")):
            value = 0.94
        elif any(
            w in name
            for w in ("sidewalk", "pavement", "tablecloth", "tabletop", "worktop", "seat pad")
        ):
            value = 0.73
        obj.color = (value, value, value, 1)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                sh = area.spaces.active.shading
                sh.color_type = "OBJECT"
                sh.show_shadows = True
                sh.shadow_intensity = 0.15
                sh.show_object_outline = False


def remove_incidental(s, inventory, plan):
    proposals = {
        inventory[i]["name"]
        for i in plan["drop_ids"]
        if isinstance(i, int) and 0 <= i < len(inventory)
    }
    keep = set()
    for obj in s.objects:
        if obj.type not in {"MESH", "CURVE"}:
            continue
        family = [obj, *ancestors(obj)]
        if (
            obj.children
            or any(
                "interaction_role" in p or p.get("barrier") or p.animation_data or p.constraints
                for p in family
            )
            or any(
                key in obj.name.lower()
                for key in ("tabletop", "table top", "work surface", "pavement", "ground plane")
            )
        ):
            keep.add(obj.name)
        for constraint in obj.constraints:
            target = getattr(constraint, "target", None)
            if target:
                keep.add(target.name)
    names = sorted(proposals - keep)
    for name in names:
        obj = s.objects.get(name)
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
    return names


def export(case):
    case = case.resolve()
    plan = json.loads((case / "white-plan.json").read_text())
    meta = json.loads((case / "input.json").read_text())
    scene = bpy.context.scene
    nr = lambda: sum(o.type in {"MESH", "CURVE"} for o in scene.objects)
    before = nr()
    inventory = json.loads((case / "inventory.json").read_text())
    removed = remove_incidental(scene, inventory, plan)
    white_materials(scene)
    scene.frame_set(1)
    scene.render.resolution_percentage = 100
    bpy.context.preferences.filepaths.save_version = 0
    dest = case / "white.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(dest), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(dest))
    scene = bpy.context.scene
    roots = roots_of(scene)
    extract(scene, roots, case, "white")
    render(scene, roots, case, "white", meta, np.load(case / "depth.npz")["indices"])
    white_materials(scene)
    scene.render.resolution_percentage = min(
        100, round(64000 / max(meta["width"], meta["height"]))
    )
    folder = case / "white-frames"
    folder.mkdir(exist_ok=True)
    for t in range(1, meta["frames"] + 1):
        scene.frame_set(t)
        scene.render.filepath = str(folder / f"{t:04}.png")
        bpy.ops.render.render(write_still=True)
    (case / "white-check.json").write_text(
        json.dumps(
            dict(
                before=before,
                after=nr(),
                removed=removed,
                protected_proposals=len(plan["drop_ids"]) - len(removed),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    export(Path(sys.argv[-1]))
