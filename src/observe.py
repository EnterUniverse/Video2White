"""Track the RGB evidence; use the agent's boxes solely as sparse prompts."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import Sam2VideoModel, Sam2VideoProcessor

from runtime import MODELS


def run(case, review=False):
    meta = json.loads((case / "input.json").read_text())
    spec = json.loads((case / "initial-state.json").read_text())["roots"]
    if review:
        checked = {
            r["name"]: r for r in json.loads((case / "critique.json").read_text())["roots"]
        }
        spec = [dict(r, anchors=checked[r["name"]]["anchors"]) for r in spec]
    geo = np.load(case / "depth.npz")
    times = geo["indices"]
    anchors = np.searchsorted(times, meta["anchor_frames"])
    cap = cv2.VideoCapture(meta["video"])
    w, h = geo["z"].shape[2], geo["z"].shape[1]
    frames = []
    for t in times:
        cap.set(1, int(t))
        ok, img = cap.read()
        assert ok
        frames.append(cv2.cvtColor(cv2.resize(img, (w, h)), cv2.COLOR_BGR2RGB))
    cap.release()
    path = MODELS / "sam2.1-hiera-tiny"
    model = Sam2VideoModel.from_pretrained(path).eval().cuda()
    proc = Sam2VideoProcessor.from_pretrained(path)
    maps = np.zeros((len(spec), len(times), h, w), dtype=bool)
    costs = np.full((len(spec), len(times)), np.inf)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for j, start in enumerate(anchors):
            left = (anchors[j - 1] + start) // 2 if j else 0
            right = (start + anchors[j + 1] + 1) // 2 if j + 1 < len(anchors) else len(times) - 1
            active = []
            for i, root in enumerate(spec):
                b = np.clip(np.asarray(root["anchors"][j], float) / 1000, 0, 1)
                if np.min(b[2:] - b[:2]) > 0.004:
                    active.append((i, (b * [w, h, w, h]).tolist()))
            if not active:
                continue
            state = proc.init_video_session(
                video=frames[left : right + 1],
                inference_device="cuda",
                video_storage_device="cpu",
                processing_device="cpu",
            )
            proc.add_inputs_to_inference_session(
                state,
                frame_idx=int(start - left),
                obj_ids=[i + 1 for i, _ in active],
                input_boxes=[[b for _, b in active]],
                original_size=(h, w),
            )
            for rev in (False, True):
                for pred in model.propagate_in_video_iterator(
                    state, start_frame_idx=int(start - left), reverse=rev
                ):
                    t = left + pred.frame_idx
                    masks = torch.nn.functional.interpolate(
                        pred.pred_masks.float(), (h, w), mode="bilinear", align_corners=False
                    )[:, 0]
                    masks = (masks > 0).cpu().numpy()
                    for k, (i, _) in enumerate(active):
                        if abs(t - start) < costs[i, t] and masks[k].sum() >= 8:
                            maps[i, t] = masks[k]
                            costs[i, t] = abs(t - start)
            del state
    np.savez_compressed(
        case / ("review-observations.npz" if review else "observations.npz"),
        indices=times,
        masks=np.packbits(maps, axis=-1),
        width=w,
    )
    print([(r["semantic"], int(m.any((1, 2)).sum())) for r, m in zip(spec, maps)])


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--review" in sys.argv[2:])
