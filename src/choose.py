"""Choose a candidate per persistent object from read-back scenes using only video evidence."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point

from solve import box_iou, describe, ids
from verify_edit import load, barriers_for, barrier_shift, poly


def run(case):
    variants = ("initial", "mask", "full", "reviewed")
    states = {k: load(case / (k + "-state.json")) for k in variants}
    edits = {k: load(case / (k + "-edit.json")) for k in variants if k != "initial"}
    obs = np.load(case / "review-observations.npz")
    masks = np.unpackbits(obs["masks"], axis=-1, count=int(obs["width"])).astype(bool)
    times = obs["indices"]
    meta = load(case / "input.json")
    labels = edits["reviewed"]["labels"]
    original = states["initial"]
    n = len(original["frames"])
    mixed = json.loads(json.dumps(states["mask"]))
    result = dict(movements={}, scales={}, rolls={}, barrier_offsets={}, labels=labels)
    audit = {}
    for i, root in enumerate(original["roots"]):
        name = root["name"]
        anchors = np.asarray(labels[name]["anchors"]) / 1000
        scores = {}
        for stage, s in states.items():
            fits = []
            for j, t in enumerate(times):
                source = masks[i, j]
                maskbox = describe(source)
                prior = np.array([np.interp(t, meta["anchor_frames"], a) for a in anchors.T])
                if (
                    maskbox is None
                    or np.min(prior[2:] - prior[:2]) < 0.005
                    or box_iou(maskbox[0], prior) < 0.1
                ):
                    continue
                im = ids(case / (stage + "-ids") / f"{t:04}.png")
                pred = cv2.resize(
                    (im == i + 1).astype("uint8"),
                    source.shape[::-1],
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
                b = describe(pred)
                if b is None:
                    fits.append(0.0)
                    continue
                iou = (pred & source).sum() / max(1, (pred | source).sum())
                fits.append(
                    0.45 * iou + 0.4 * box_iou(b[0], maskbox[0]) + 0.15 * box_iou(b[0], prior)
                )
            score = float(np.mean(fits)) if fits else 0.0
            penalties = []
            for j, f in enumerate(s["frames"]):
                o = f["objects"][i]
                lo, hi = np.asarray(o["bounds"])
                h = max(1e-4, hi[2] - lo[2])
                ground = labels[name]["support"] == "ground"
                z0 = original["frames"][j]["objects"][i]["bounds"][0][2]
                eligible = [
                    v["z"]
                    for v in states["mask"]["supports"]
                    if (ground or "table" in v["name"].lower())
                    and abs(v["z"] - z0) < 0.8 * h
                    and v["z"] < o["center"][2] + 0.2 * h
                    and poly(v["foot"]).covers(Point(o["center"][:2]))
                ]
                if eligible:
                    penalties.append(min(0.3, max(0.0, max(eligible) - lo[2]) / h))
            scores[stage] = score - (float(np.mean(penalties)) if penalties else 0)
        best = max(scores, key=scores.get)
        # Equivalent RGB fits favor a version which has undergone the physical checks.
        if scores["reviewed"] >= scores[best] - 0.009:
            best = "reviewed"
        elif scores["full"] >= scores[best] - 0.006:
            best = "full"
        audit[name] = dict(selected=best, score=scores)
        for key, default in [
            ("scales", 1.0),
            ("movements", np.zeros((n, 3)).tolist()),
            ("rolls", [0.0] * n),
        ]:
            result[key][name] = edits[best][key][name] if best != "initial" else default
        for t, f in enumerate(states[best]["frames"]):
            mixed["frames"][t]["objects"][i] = f["objects"][i]
    result["barrier_offsets"] = barrier_shift(mixed, barriers_for(states["mask"]))
    (case / "selected-edit.json").write_text(json.dumps(result))
    (case / "selection.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
