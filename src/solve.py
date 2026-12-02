"""Estimate per-root corrections from rendered silhouettes, RGB tracks and relative point depth."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation


def ids(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    b, g, r = cv2.split(image)
    return (r > 127).astype(int) + 2 * (g > 127) + 4 * (b > 127)


def describe(mask):
    y, x = np.where(mask)
    if len(x) < 6:
        return None
    h, w = mask.shape
    points = np.stack([x, y], axis=1)
    lo, hi = np.percentile(points, [0.3, 99.7], axis=0)
    box = np.r_[lo, hi + 1] / [w, h, w, h]
    values, vectors = np.linalg.eigh(np.cov(points.T))
    axis = vectors[:, -1]
    return box, np.arctan2(axis[1], axis[0]), np.sqrt(max(values[-1], 0) / max(values[0], 0.01))


def box_iou(a, b):
    inter = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return inter / max(1e-8, np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter)


def fill(values, times, n, default=0):
    values = np.asarray(values)
    good = np.isfinite(values)
    if good.sum() == 0:
        return np.full(n, default)
    data = median_filter(values[good], size=3, mode="nearest")
    return gaussian_filter1d(np.interp(np.arange(n), times[good], data), 1.2, mode="nearest")


def evidence(case):
    obs = np.load(case / "observations.npz")
    masks = np.unpackbits(obs["masks"], axis=-1, count=int(obs["width"])).astype(bool)
    time = obs["indices"]
    geo = np.load(case / "depth.npz")
    depth = geo["z"].astype(float)
    conf = geo["confidence"]
    err = geo["reprojection_error"]
    state = json.loads((case / "initial-state.json").read_text())
    meta = json.loads((case / "input.json").read_text())
    tracks = []
    for i, spec in enumerate(state["roots"]):
        measured = []
        anchors = np.asarray(spec["anchors"]) / 1000
        for j, t in enumerate(time):
            src = describe(masks[i, j])
            rendered = ids(case / "initial-ids" / f"{t:04}.png")
            old = describe(rendered == i + 1)
            guide = np.array([np.interp(t, meta["anchor_frames"], v) for v in anchors.T])
            valid = (
                src and old and np.all(guide[2:] > guide[:2]) and box_iou(src[0], guide) > 0.10
            )
            dx = dy = size = roll = z = np.nan
            if valid:
                a, axis, elong = src
                b, other, old_elong = old
                dx, dy = ((a[:2] + a[2:]) - (b[:2] + b[2:])) * 0.5
                if np.max(abs(np.array([dx, dy]))) > 0.28:
                    dx = dy = np.nan
                if (
                    np.min(a[:2]) > 0.012
                    and np.max(a[2:]) < 0.988
                    and np.min(b[:2]) > 0.012
                    and np.max(b[2:]) < 0.988
                ):
                    size = np.sqrt(np.prod(a[2:] - a[:2]) / max(1e-8, np.prod(b[2:] - b[:2])))
                if spec["role"] == "tool" and min(elong, old_elong) > 2.15:
                    roll = (axis - other + np.pi / 2) % np.pi - np.pi / 2
                sel = masks[i, j] & (conf[j] > 1.2) & (depth[j] > 0) & np.isfinite(depth[j])
                if sel.sum() >= 8 and err[j] < 0.035 * np.hypot(*sel.shape):
                    z = float(np.median(depth[j][sel]))
            measured.append([dx, dy, size, roll, z])
        tracks.append(np.array(measured))
    return state, time, tracks


def solve(case):
    state, ts, meas = evidence(case)
    n = len(state["frames"])
    zs = []
    for i, m in enumerate(meas):
        initial = np.array([f["objects"][i]["depth"] for f in state["frames"]])
        good = np.isfinite(m[:, 4]) & (initial[ts] > 0)
        if good.any():
            zs.append(np.median(initial[ts[good]] / m[good, 4]))
    gain = np.median(zs) if zs else 1.0
    for name, geometry in [("mask", False), ("depthfit", True)]:
        changes = {"movements": {}, "scales": {}, "rolls": {}, "barrier_offsets": {}}
        for i, (spec, m) in enumerate(zip(state["roots"], meas)):
            track = [f["objects"][i] for f in state["frames"]]
            centers = np.array([r["center"] for r in track])
            cameras = np.array([f["camera"] for f in state["frames"]])
            z0 = np.array([r["depth"] for r in track])
            axes = np.array([r["axes"] for r in track])
            uv = np.stack([fill(m[:, k], ts, n) for k in (0, 1)], axis=1)
            uv = 0.92 * np.clip(uv, -0.15, 0.15)
            size = np.nanmedian(m[:, 2]) if np.isfinite(m[:, 2]).sum() >= 3 else 1.0
            size = np.clip(size, 0.75, 1.30)
            roll = np.clip(fill(m[:, 3], ts, n), -0.60, 0.60) * 0.75
            weights = np.ones(n)
            if geometry and np.isfinite(m[:, 4]).sum() >= 4:
                ratio = gain * m[:, 4] / np.maximum(0.01, z0[ts])
                weights = 1 + 0.75 * (np.clip(fill(ratio, ts, n, 1.0), 0.86, 1.14) - 1)
            # Keep the per-track scale shared in time for an editable rigid proxy.
            size *= np.median(weights)
            move = (weights - 1)[:, None] * (centers - cameras) + weights[:, None] * np.einsum(
                "nt,ntk->nk", uv, axes
            )
            # A stationary root carries incidental partial-mask motion at the image boundary.
            # Retain its world-space stationarity when fitted corrections are unobservable.
            if np.max(np.ptp(centers, axis=0)) < 1e-5:
                move[:] = np.median(move, axis=0)
                roll[:] = np.median(roll)
            changes["movements"][spec["name"]] = move.tolist()
            changes["scales"][spec["name"]] = float(size)
            changes["rolls"][spec["name"]] = roll.tolist()
        (case / (name + "-edit.json")).write_text(json.dumps(changes))
    (case / "measurement.json").write_text(
        json.dumps(
            {
                "depth_scale": float(gain),
                "mask_samples": [int(np.isfinite(m[:, 0]).sum()) for m in meas],
                "depth_samples": [int(np.isfinite(m[:, 4]).sum()) for m in meas],
            }
        )
    )


if __name__ == "__main__":
    solve(Path(sys.argv[1]))
