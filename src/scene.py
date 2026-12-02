"""Blender worker: build a parentless-root scene, measure the exported geometry, render IDs/clay."""

import ast
import json
import re
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector, Quaternion, geometry


def checked_source(path):
    source = path.read_text()
    # Encoding is owned by the host. Blender 5 removed the legacy image enum FFMPEG.
    source = "\n".join(
        (
            line[: len(line) - len(line.lstrip())] + "pass"
            if ".image_settings.file_format" in line and "FFMPEG" in line
            else line
        )
        for line in source.splitlines()
    )
    source = re.sub(r"(?m)^(\s*)[\w.]+\.ffmpeg\.\w+\s*=.*$", r"\1pass", source)
    tree = ast.parse(source)
    allowed = {
        "bpy",
        "math",
        "mathutils",
        "random",
        "numpy",
        "json",
        "itertools",
        "bisect",
        "bmesh",
        "collections",
    }
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = (
                [q.name for q in node.names] if isinstance(node, ast.Import) else [node.module]
            )
            if any(n.split(".")[0] not in allowed for n in names):
                raise ValueError(f"Unexpected scene dependency {names}")
        if isinstance(node, ast.Name) and node.id in {
            "exec",
            "eval",
            "compile",
            "open",
            "__import__",
        }:
            raise ValueError(f"Unexpected operation {node.id}")
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("__")
            or node.attr
            in {
                "save_as_mainfile",
                "open_mainfile",
                "load",
                "write_text",
                "system",
                "popen",
                "save",
                "read",
                "read_homefile",
            }
        ):
            raise ValueError(f"Unexpected operation {node.attr}")
    return source


def activate_clay(s):
    s.render.engine = "BLENDER_WORKBENCH"
    s.render.image_settings.file_format = "PNG"
    s.render.film_transparent = False
    s.render.use_compositing = False
    s.render.use_sequencer = False
    s.view_settings.view_transform = "Standard"
    s.view_settings.exposure = 0
    s.view_settings.gamma = 1
    style = s.display.shading
    style.light = "STUDIO"
    style.color_type = "SINGLE"
    style.single_color = (0.82, 0.82, 0.82)
    style.show_shadows = style.show_cavity = True
    style.cavity_type = "WORLD"
    style.show_specular_highlight = False
    style.background_type = "WORLD"
    s.world.color = (0.20, 0.21, 0.23)
    s.display.render_aa = "FXAA"
    for sc in bpy.data.screens:
        for area in sc.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "SINGLE"
                space.overlay.show_overlays = False
                space.region_3d.view_perspective = "CAMERA"


def children_meshes(root):
    return [obj for obj in [root, *root.children_recursive] if obj.type in {"MESH", "CURVE"}]


def corners(meshes):
    return np.array(
        [tuple(obj.matrix_world @ Vector(v)) for obj in meshes for v in obj.bound_box]
    )


def planar_hull(vertices):
    pts = [Vector(tuple(p[:2])) for p in vertices]
    return [list(pts[i]) for i in geometry.convex_hull_2d(pts)]


def static_shape(obj, graph):
    ev = obj.evaluated_get(graph)
    mesh = ev.to_mesh()
    try:
        verts = np.empty(len(mesh.vertices) * 3, dtype="float32")
        mesh.vertices.foreach_get("co", verts)
        transform = np.asarray(ev.matrix_world)
        return verts.reshape(-1, 3) @ transform[:3, :3].T + transform[:3, 3]
    finally:
        ev.to_mesh_clear()


def roots_of(s):
    roots = sorted(
        [o for o in s.objects if "interaction_role" in o and "mask_anchors" in o],
        key=lambda o: o.name,
    )
    if not roots:
        raise ValueError("No declared semantic tracks")
    return roots


def extract(s, roots, case, stage):
    bodies = [children_meshes(root) for root in roots]
    barriers = [
        o
        for o in s.objects
        if o.get("barrier") and not any(p.get("barrier") for p in ancestors(o))
    ]
    spec = []
    for root, parts in zip(roots, bodies):
        anchors = root["mask_anchors"]
        anchors = (
            json.loads(anchors) if isinstance(anchors, str) else np.asarray(anchors).tolist()
        )
        assert np.array(anchors).shape == (8, 4) and parts, (root.name, anchors)
        spec.append(
            dict(
                name=root.name,
                semantic=root.get("semantic", root.name),
                role=root["interaction_role"],
                support=str(root.get("support_mode", "free")),
                anchors=anchors,
                parts=len(parts),
            )
        )
    primitive_geometry = {
        obj.name: np.array([tuple(v.co) for v in obj.data.vertices])
        for body in bodies
        for obj in body
        if obj.type == "MESH" and obj.get("geometric_primitive")
    }
    frames = []
    for f in range(1, s.frame_end + 1):
        s.frame_set(f)
        cam = s.camera
        cm = cam.matrix_world.copy()
        rec = []
        for root, parts in zip(roots, bodies):
            if parts and all(o.name in primitive_geometry for o in parts):
                xyz = np.vstack(
                    [
                        primitive_geometry[o.name] @ np.asarray(o.matrix_world)[:3, :3].T
                        + np.asarray(o.matrix_world)[:3, 3]
                        for o in parts
                    ]
                )
            else:
                xyz = corners(parts)
            inv = np.asarray(root.matrix_world.inverted_safe())
            local = xyz @ inv[:3, :3].T + inv[:3, 3]
            center = root.matrix_world @ Vector((local.min(0) + local.max(0)) / 2)
            uv = world_to_camera_view(s, cam, center)
            camrot = cm.to_quaternion()
            right = camrot @ Vector((1, 0, 0))
            up = camrot @ Vector((0, 1, 0))
            dx = world_to_camera_view(s, cam, center + right).x - uv.x
            dy = world_to_camera_view(s, cam, center + up).y - uv.y
            rec.append(
                dict(
                    uv=[uv.x, 1 - uv.y],
                    center=list(center),
                    depth=uv.z,
                    axes=[list(right / dx), list(-up / dy)],
                    origin=list(root.matrix_world.translation),
                    rotation=np.asarray(
                        (camrot.inverted() @ root.matrix_world.to_quaternion()).to_matrix()
                    ).tolist(),
                    bounds=[xyz.min(0).tolist(), xyz.max(0).tolist()],
                    foot=planar_hull(xyz),
                )
            )
        frames.append(dict(camera=list(cm.translation), objects=rec))
    s.frame_set(1)
    graph = bpy.context.evaluated_depsgraph_get()
    barrier_data = []
    for obj in barriers:
        pieces = []
        for child in children_meshes(obj):
            vertices = static_shape(child, graph)
            if len(vertices):
                pieces.append(
                    dict(
                        foot=planar_hull(vertices),
                        z=[float(vertices[:, 2].min()), float(vertices[:, 2].max())],
                    )
                )
        if pieces:
            barrier_data.append(dict(name=obj.name, pieces=pieces))
    supports = []
    moving = {o for root in roots for o in children_meshes(root)}
    for o in s.objects:
        name = o.name.lower()
        if (
            o in moving
            or o.type != "MESH"
            or not any(
                w in name
                for w in (
                    "table",
                    "ground",
                    "road",
                    "asphalt",
                    "floor",
                    "street",
                    "sand surface",
                    "work surface",
                )
            )
        ):
            continue
        if any(
            w in name
            for w in (
                "leg",
                "drape",
                "rim",
                "apron",
                "edge",
                "marking",
                "lamp",
                "sign",
                "building",
                "car",
                "cloth fold",
            )
        ):
            continue
        verts = static_shape(o, graph)
        if len(verts) < 3:
            continue
        low, high = verts.min(0), verts.max(0)
        top = verts[verts[:, 2] >= high[2] - 0.025 * max(0.01, float(np.min(high[:2] - low[:2])))]
        if (
            len(top) >= 3
            and min(high[:2] - low[:2]) > 0
            and high[2] - low[2] < 1.4 * min(high[:2] - low[:2])
        ):
            supports.append(dict(name=o.name, foot=planar_hull(top), z=float(high[2])))
    (case / (stage + "-state.json")).write_text(
        json.dumps(
            dict(
                roots=spec,
                frames=frames,
                barriers=barrier_data,
                supports=supports,
                meshes=sum(o.type == "MESH" for o in s.objects),
            )
        )
    )


def ancestors(obj):
    while obj.parent:
        obj = obj.parent
        yield obj


def render(s, roots, case, stage, meta, sampled):
    dest = case / (stage + "-ids")
    dest.mkdir(exist_ok=True)
    activate_clay(s)
    s.render.resolution_percentage = min(100, round(40000 / max(meta["width"], meta["height"])))
    shade = s.display.shading
    shade.light = "FLAT"
    s.view_settings.exposure = 0
    shade.color_type = "OBJECT"
    shade.show_shadows = shade.show_cavity = shade.show_specular_highlight = False
    s.world.color = (0, 0, 0)
    s.display.render_aa = "OFF"
    for o in s.objects:
        o.color = (0, 0, 0, 1)
    for i, root in enumerate(roots):
        color = tuple(float(bool((i + 1) & (1 << bit))) for bit in range(3)) + (1,)
        for o in children_meshes(root):
            o.color = color
    for t in sampled:
        s.frame_set(int(t) + 1)
        s.render.filepath = str(dest / f"{int(t):04}.png")
        bpy.ops.render.render(write_still=True)


def apply(s, roots, changes, base):
    for index, root in enumerate(roots):
        name = root.name
        if root.parent:
            raise ValueError("Correction needs a parentless root: " + name)
        if name in changes.get("labels", {}):
            label = changes["labels"][name]
            root["semantic"] = label["semantic"]
            root["interaction_role"] = label["role"]
            root["support_mode"] = label["support"]
            root["mask_anchors"] = json.dumps(label["anchors"])
        scale = changes["scales"][name]
        control = bpy.data.objects.new("Observation correction / " + name, None)
        s.collection.objects.link(control)
        root.parent = control
        control.rotation_mode = "QUATERNION"
        control.scale = (scale,) * 3
        for t, frame in enumerate(base["frames"]):
            r = frame["objects"][index]
            center = Vector(r["center"])
            axis = Vector(r["axes"][0]).cross(Vector(r["axes"][1])).normalized()
            q = Quaternion(axis, changes["rolls"][name][t])
            control.rotation_quaternion = q
            control.location = (
                center + Vector(changes["movements"][name][t]) - q @ (center * scale)
            )
            control.keyframe_insert(data_path="location", frame=t + 1)
            control.keyframe_insert(data_path="rotation_quaternion", frame=t + 1)
    for name, delta in changes.get("barrier_offsets", {}).items():
        obj = s.objects[name]
        world = obj.matrix_world.copy()
        world.translation += Vector(delta)
        obj.matrix_world = world


def main(case, stage):
    case = case.resolve()
    meta = json.loads((case / "input.json").read_text())
    sampled = np.load(case / "depth.npz")["indices"]
    if stage == "initial":
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.context.scene.world = bpy.data.worlds.new("World")
        exec(
            compile(checked_source(case / "model.py"), "authored-scene", "exec"),
            {"__name__": "__main__"},
        )
    s = bpy.context.scene
    if s.world is None:
        s.world = bpy.data.worlds.new("World")
    assert s.camera
    s.frame_start, s.frame_end = 1, meta["frames"]
    s.render.resolution_x, s.render.resolution_y = meta["width"], meta["height"]
    s.render.pixel_aspect_x = s.render.pixel_aspect_y = 1
    s.render.fps = round(meta["fps"])
    s.render.fps_base = s.render.fps / meta["fps"]
    roots = roots_of(s)
    if stage != "initial":
        apply(
            s,
            roots,
            json.loads((case / (stage + "-edit.json")).read_text()),
            json.loads((case / "initial-state.json").read_text()),
        )
    activate_clay(s)
    s.frame_set(1)
    s.render.resolution_percentage = 100
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(case / (stage + ".blend")), compress=True)
    extract(s, roots, case, stage)
    render(s, roots, case, stage, meta, sampled)
    if stage in {"full", "selected"}:
        activate_clay(s)
        dest = case / ("clay" if stage == "full" else "selected-clay")
        dest.mkdir(exist_ok=True)
        for f in range(1, s.frame_end + 1):
            s.frame_set(f)
            s.render.filepath = str(dest / f"{f:04}.png")
            bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main(Path(sys.argv[-2]), sys.argv[-1])
