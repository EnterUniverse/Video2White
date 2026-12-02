"""Run the released MonST3R feed-forward point-pair model on RGB-only evenly spaced views."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from runtime import MODELS, MONST3R

sys.path.insert(0, str(MONST3R))
from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo


def times(n):
    return np.unique(
        np.r_[
            np.linspace(0, n - 1, min(n, 32)).round().astype(int),
            np.linspace(0, n - 1, 8).round().astype(int),
        ]
    )


def geometry(model, video, case):
    if (case / "depth.npz").exists():
        return
    cap = cv2.VideoCapture(str(video))
    indices = times(int(cap.get(7)))
    w, h = int(cap.get(3)), int(cap.get(4))
    size = tuple(max(32, 16 * round(k * 512 / max(w, h) / 16)) for k in (w, h))
    views = []
    for i, t in enumerate(indices):
        cap.set(1, int(t))
        ok, im = cap.read()
        assert ok
        rgb = cv2.resize(im, size)[:, :, ::-1].copy()
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(127.5).sub(1)
        views.append(
            dict(img=tensor[None], true_shape=np.int32([size[::-1]]), idx=i, instance=str(i))
        )
    cap.release()
    mid = len(views) // 2
    result = inference(
        [(views[mid], v) for v in views], model, "cuda", batch_size=2, verbose=False
    )
    ref = result["pred1"]["pts3d"].numpy()
    cloud = result["pred2"]["pts3d_in_other_view"].numpy()
    conf = result["pred2"]["conf"].numpy()
    y, x = np.indices(ref.shape[1:3])
    cx, cy = (size[0] - 1) / 2, (size[1] - 1) / 2
    xyz = ref[mid]
    use = (abs(x - cx) > 0.20 * size[0]) & (xyz[:, :, 2] > 0)
    focal = np.nanmedian(((x - cx) * xyz[:, :, 2])[use] / xyz[:, :, 0][use])
    focal = np.clip(focal, 0.45 * max(size), 2.5 * max(size))
    K = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1.0]])
    depths, errors = [], []
    for i, points in enumerate(cloud):
        ratios = ref[mid, :, :, 2] / np.maximum(1e-6, ref[i, :, :, 2])
        scale = np.median(ratios[np.isfinite(ratios) & (ratios > 0)])
        points = points * scale
        mask = (
            (conf[i] > 1.15)
            & np.isfinite(points).all(2)
            & (points[:, :, 2] > 0)
            & (x % 8 == 0)
            & (y % 8 == 0)
        )
        X = points[mask]
        uv = np.float32(np.stack([x[mask], y[mask]], axis=1))
        success, rv, tv, inliers = (
            cv2.solvePnPRansac(X, uv, K, None, iterationsCount=80, reprojectionError=5)
            if len(X) > 12
            else (False, None, None, None)
        )
        if success:
            r = cv2.Rodrigues(rv)[0]
            z = points @ r[2] + tv[2, 0]
            error = np.median(
                np.linalg.norm(cv2.projectPoints(X, rv, tv, K, None)[0][:, 0] - uv, axis=1)
            )
        else:
            z = points[:, :, 2]
            error = 1000.0
        depths.append(z.astype(np.float16))
        errors.append(error)
    np.savez_compressed(
        case / "depth.npz",
        z=depths,
        confidence=conf.astype(np.float16),
        indices=indices,
        reprojection_error=errors,
        focal=float(focal),
    )
    print(video.stem, "MonST3R", len(indices), round(float(np.median(errors)), 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("videos", nargs="+", type=Path)
    a = p.parse_args()
    model = AsymmetricCroCo3DStereo.from_pretrained(str(MODELS / "monst3r-pota")).eval().cuda()
    for video in a.videos:
        case = a.out / "cases" / video.stem
        case.mkdir(exist_ok=True, parents=True)
        geometry(model, video, case)
