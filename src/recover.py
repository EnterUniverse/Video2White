"""Second-pass fit. Reacquire visible objects after occlusion and separate identity from pose."""

import json
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import Point

from solve import box_iou, describe, fill, ids
from verify_edit import load, barriers_for, barrier_shift, poly


def run(case):
    base = load(case / "initial-state.json")
    geometry = load(case / "mask-state.json")
    review = {r["name"]: r for r in load(case / "critique.json")["roots"]}
    meta = load(case / "input.json")
    obs = np.load(case / "review-observations.npz")
    times = obs["indices"]
    masks = np.unpackbits(obs["masks"], axis=-1, count=int(obs["width"])).astype(bool)
    ds = np.load(case / "depth.npz")
    n = meta["frames"]
    checked = json.loads(json.dumps(geometry))
    edits = dict(movements={}, scales={}, rolls={}, barrier_offsets={}, labels={})
    prev = load(case / "mask-edit.json")
    supports = [(poly(s["foot"]), s["z"], s["name"].lower()) for s in geometry["supports"]]
    for j, spec in enumerate(base["roots"]):
        name = spec["name"]
        label = review[name]
        if label["role"] not in {"tool", "target", "subject"}:
            label["role"] = spec["role"]
        edits["labels"][name] = label
        anchors = np.asarray(label["anchors"]) / 1000
        xy = []
        factors = []
        depth = []
        angles = []
        track = [f["objects"][j] for f in base["frames"]]
        for k, t in enumerate(times):
            mask = masks[j, k]
            src = describe(mask)
            ref = describe(ids(case / "initial-ids" / f"{t:04}.png") == j + 1)
            guide = np.array([np.interp(t, meta["anchor_frames"], a) for a in anchors.T])
            good = src is not None and box_iou(src[0], guide) > 0.12
            box = src[0] if good else guide
            visible = np.all(box[2:] - box[:2] > 0.008) and np.all(guide[2:] > guide[:2])
            offset = np.full(2, np.nan)
            angle = size = z = np.nan
            if visible:
                center = (box[:2] + box[2:]) / 2
                rootuv = np.asarray(track[t]["uv"])
                # Preserve the projected root-to-silhouette offset for asymmetric objects.
                if ref is not None:
                    b = ref[0]
                    delta = rootuv - (b[:2] + b[2:]) / 2
                    delta = np.clip(
                        delta, -0.22 * (box[2:] - box[:2]), 0.22 * (box[2:] - box[:2])
                    )
                else:
                    delta = np.zeros(2)
                offset = center + delta - rootuv
                if (
                    good
                    and ref is not None
                    and min(*b[:2], *box[:2]) > 0.012
                    and max(*b[2:], *box[2:]) < 0.988
                ):
                    size = np.sqrt(np.prod(box[2:] - box[:2]) / max(1e-6, np.prod(b[2:] - b[:2])))
                    if label["role"] == "tool" and min(src[2], ref[2]) > 2.2:
                        angle = (src[1] - ref[1] + np.pi / 2) % np.pi - np.pi / 2
                local = ds["z"][k]
                ok = mask & (ds["confidence"][k] > 1.2) & (local > 0) & np.isfinite(local)
                if (
                    good
                    and ok.sum() > 12
                    and ds["reprojection_error"][k] < 0.025 * np.hypot(*mask.shape)
                ):
                    z = float(np.median(local[ok]))
            xy.append(offset)
            factors.append(size)
            angles.append(angle)
            depth.append(z)
        xy = np.asarray(xy)
        uv_delta = np.stack([fill(v, times, n) for v in xy.T], axis=1)
        # Reliable reappearances may legitimately require a large displacement from an offscreen draft.
        uv_delta = np.clip(uv_delta, -1, 1) * 0.94
        size = (
            float(np.clip(np.nanmedian(factors), 0.72, 1.3))
            if np.isfinite(factors).sum() > 3
            else prev["scales"][name]
        )
        roll = 0.75 * np.clip(fill(angles, times, n), -0.6, 0.6)
        centers = np.asarray([o["center"] for o in track])
        cams = np.asarray([f["camera"] for f in base["frames"]])
        axes = np.asarray([o["axes"] for o in track])
        delta = np.einsum("nt,ntk->nk", uv_delta, axes)
        z0 = np.array([o["depth"] for o in track])
        z = np.array(depth)
        valid = np.isfinite(z) & (z0[times] > 0.01)
        if valid.sum() >= 6 and label["support"] != "ground":
            ratio = z / np.maximum(z0[times], 0.01)
            ratio /= np.nanmedian(ratio[valid])
            # Only transfer *relative change*. Pairwise depth has an unobservable scale and sees the front surface.
            fractional = 0.25 * np.clip(fill(ratio, times, n, 1.0) - 1, -0.08, 0.08)
            delta += fractional[:, None] * (centers + delta - cams)
        if np.max(np.ptp(centers, axis=0)) < 1e-5:
            delta[:] = np.median(delta, axis=0)
            roll[:] = np.median(roll)
        for i, obj in enumerate(track):
            cen = centers[i] + delta[i]
            lo, hi = np.array(obj["bounds"])
            height = max(0.001, hi[2] - lo[2])
            bottom = cen[2] + size * (lo[2] - centers[i, 2])
            options = [
                z
                for p, z, tag in supports
                if p.covers(Point(cen[:2]))
                and z < cen[2] + 0.2 * height
                and abs(z - lo[2]) < 0.8 * height
                and (label["support"] == "ground" or "table" in tag)
            ]
            dz = (
                (max(options, default=lo[2]) - bottom)
                if label["support"] == "ground"
                else (max(0, max(options) - bottom) if options else 0)
            )
            ray = cen - cams[i]
            # Preserve the desired image position when the support plane and ray meet at a plausible depth.
            if abs(ray[2]) > 1e-5:
                delta[i, :2] += np.clip(dz / ray[2], -0.18, 0.18) * ray[:2]
            delta[i, 2] += dz
            rec = dict(obj)
            rec["bounds"] = (
                (np.array(obj["bounds"]) - centers[i]) * size + centers[i] + delta[i]
            ).tolist()
            rec["foot"] = (
                (np.array(obj["foot"]) - centers[i, :2]) * size + centers[i, :2] + delta[i, :2]
            ).tolist()
            checked["frames"][i]["objects"][j] = rec
        edits["movements"][name] = delta.tolist()
        edits["scales"][name] = size
        edits["rolls"][name] = roll.tolist()
    roles = [v["role"] for v in edits["labels"].values()]
    if sorted(roles) != sorted(r["role"] for r in base["roots"]):
        for r in base["roots"]:
            edits["labels"][r["name"]]["role"] = r["role"]
    edits["barrier_offsets"] = barrier_shift(checked, barriers_for(geometry))
    (case / "reviewed-edit.json").write_text(json.dumps(edits))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
