"""Compare actual Blender rerenders to source masks and enforce support and barrier clearance."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.affinity import translate
from shapely.geometry import MultiPoint, Point
from shapely.ops import unary_union

from solve import box_iou, describe, ids


def load(p):
    return json.loads(p.read_text())


def poly(points):
    return MultiPoint(points).convex_hull


def candidate_scores(case, names, obs, times):
    scores = {}
    for stage in ("initial", "mask", "depthfit"):
        values = [[] for _ in names]
        for j, t in enumerate(times):
            im = ids(case / (stage + "-ids") / f"{t:04}.png")
            for i in range(len(names)):
                src = obs[i, j]
                if not src.any():
                    continue
                painted = cv2.resize(
                    (im == i + 1).astype("uint8"),
                    src.shape[::-1],
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
                a, b = describe(src), describe(painted)
                iou = (src & painted).sum() / max(1, (src | painted).sum())
                values[i].append(0.5 * iou + 0.5 * (box_iou(a[0], b[0]) if a and b else 0))
        scores[stage] = [float(np.mean(v)) if v else 0.0 for v in values]
    return scores


def paths(state):
    return [
        [poly(f["objects"][j]["foot"]) for f in state["frames"]]
        for j in range(len(state["roots"]))
    ]


def barriers_for(state):
    return {
        b["name"]: [(poly(p["foot"]), p["z"]) for p in b["pieces"]] for b in state["barriers"]
    }


def vertical(obj, zz):
    return obj["bounds"][0][2] < zz[1] - 1e-4 and obj["bounds"][1][2] > zz[0] + 1e-4


def collide(state, barriers):
    ps = paths(state)
    details = {}
    for j, spec in enumerate(state["roots"]):
        hits = []
        for i, f in enumerate(state["frames"]):
            obj = f["objects"][j]
            if any(
                vertical(obj, z)
                and ps[j][i].intersection(b).area > 1e-6 * max(1e-6, ps[j][i].area)
                for pieces in barriers.values()
                for b, z in pieces
            ):
                hits.append(i + 1)
        details[spec["name"]] = hits
    return details


def barrier_shift(state, barriers):
    polygons = paths(state)
    edits = {}
    # Merge touching tagged assemblies so an island sign and its base move together.
    names = list(barriers)
    bodies = {n: unary_union([p for p, _ in barriers[n]]) for n in names}
    clusters = []
    for n in names:
        matches = [g for g in clusters if any(bodies[n].distance(bodies[k]) < 1e-4 for k in g)]
        group = {n}
        for g in matches:
            group.update(g)
            clusters.remove(g)
        clusters.append(group)
    for group in clusters:
        pieces = [p for k in group for p in barriers[k]]
        sweeps = []
        lengths = []
        for j, polytrack in enumerate(polygons):
            valid = [
                any(vertical(frame["objects"][j], z) for _, z in pieces)
                for frame in state["frames"]
            ]
            if not any(valid):
                continue
            steps = [
                a.union(b).convex_hull
                for i, (a, b) in enumerate(zip(polytrack, polytrack[1:]))
                if valid[i] or valid[i + 1]
            ]
            if steps:
                sweeps.append(unary_union(steps))
            lengths.append(
                np.median(
                    [max(p.bounds[2] - p.bounds[0], p.bounds[3] - p.bounds[1]) for p in polytrack]
                )
            )
        if not sweeps:
            continue
        path = unary_union(sweeps)
        body = unary_union([p for p, _ in pieces])
        length = max(0.01, max(lengths))
        if body.distance(path) > 0.025 * length:
            continue
        obstacle = unary_union([v for k, v in bodies.items() if k not in group])
        for radius in np.linspace(0.04 * length, 1.3 * length, 33):
            options = []
            for angle in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                dx, dy = radius * np.array([np.cos(angle), np.sin(angle)])
                moved = translate(body, xoff=dx, yoff=dy)
                if moved.distance(path) < 0.025 * length:
                    continue
                if (
                    not obstacle.is_empty
                    and moved.intersection(obstacle).area
                    > body.intersection(obstacle).area + 1e-6
                ):
                    continue
                cam = np.asarray(state["frames"][0]["camera"])[:2]
                ray = np.array(body.centroid.coords[0]) - cam
                side = abs(ray[0] * dy - ray[1] * dx) / max(np.linalg.norm(ray), 1e-6)
                options.append((side, dx, dy))
            if options:
                _, dx, dy = min(options)
                for k in group:
                    edits[k] = [float(dx), float(dy), 0.0]
                    bodies[k] = translate(bodies[k], xoff=dx, yoff=dy)
                break
    return edits


def select(case):
    base = load(case / "initial-state.json")
    states = {k: load(case / (k + "-state.json")) for k in ("mask", "depthfit")}
    states["initial"] = base
    geom = states["mask"]
    names = [r["name"] for r in base["roots"]]
    raw = np.load(case / "observations.npz")
    masks = np.unpackbits(raw["masks"], axis=-1, count=int(raw["width"])).astype(bool)
    score = candidate_scores(case, names, masks, raw["indices"])
    n = len(base["frames"])
    edits = {k: load(case / (k + "-edit.json")) for k in ("mask", "depthfit")}
    result = dict(movements={}, scales={}, rolls={}, barrier_offsets={})
    selection = {}
    supports = [(poly(p["foot"]), p["z"], p["name"].lower()) for p in geom.get("supports", [])]
    # These state copies are used only for corridor planning. Verification reopens the real scene.
    checked = json.loads(json.dumps(geom))
    for j, spec in enumerate(base["roots"]):
        name = names[j]
        stage = "depthfit" if score["depthfit"][j] >= score["mask"][j] - 0.018 else "mask"
        if score[stage][j] + 0.008 < score["initial"][j]:
            stage = "initial"
        selection[name] = stage
        current = states[stage]
        move = (
            np.asarray(edits[stage]["movements"][name])
            if stage != "initial"
            else np.zeros((n, 3))
        )
        scale = edits[stage]["scales"][name] if stage != "initial" else 1.0
        roll = edits[stage]["rolls"][name] if stage != "initial" else [0.0] * n
        for i, f in enumerate(current["frames"]):
            obj = f["objects"][j]
            cen = np.array(obj["center"])
            low = obj["bounds"][0][2]
            height = max(0.001, obj["bounds"][1][2] - low)
            base_low = base["frames"][i]["objects"][j]["bounds"][0][2]
            # Grounded subjects can follow sloping motion authored in the original.
            # Table contact is one-sided: free objects can still be lifted.
            surfaces = [
                z
                for p, z, tag in supports
                if p.covers(Point(cen[:2]))
                and z < cen[2] + 0.15 * height
                and (spec["support"] == "ground" or "table" in tag or "work surface" in tag)
                and abs(z - base_low) < 0.8 * height
            ]
            dz = 0.0
            if spec["support"] == "ground":
                dz = (max(surfaces) if surfaces else base_low) - low
            elif surfaces:
                dz = max(0.0, max(surfaces) - low)
            shift = np.array([0.0, 0.0, dz])
            cam = np.array(f["camera"])
            ray = cen - cam
            if spec["support"] == "ground" and abs(ray[2]) > 0.15 * height:
                shift[:2] = np.clip(dz / ray[2] * ray[:2], -0.22 * height, 0.22 * height)
            move[i] += shift
            obj = dict(obj)
            obj["foot"] = (np.asarray(obj["foot"]) + shift[:2]).tolist()
            obj["bounds"] = (np.asarray(obj["bounds"]) + shift).tolist()
            checked["frames"][i]["objects"][j] = obj
        result["movements"][name] = move.tolist()
        result["scales"][name] = scale
        result["rolls"][name] = roll
    barrier = barriers_for(geom)
    result["barrier_offsets"] = barrier_shift(checked, barrier)
    (case / "full-edit.json").write_text(json.dumps(result))
    (case / "feedback.json").write_text(
        json.dumps(
            dict(scores=score, selected=selection, barrier_offsets=result["barrier_offsets"]),
            indent=2,
        )
    )


if __name__ == "__main__":
    select(Path(sys.argv[1]))
