import cv2, numpy as np, subprocess
from runtime import ffmpeg


def panel(im, title, w=440, h=248):
    ratio = min(w / im.shape[1], h / im.shape[0])
    v = cv2.resize(
        im,
        (max(1, round(im.shape[1] * ratio)), max(1, round(im.shape[0] * ratio))),
        interpolation=cv2.INTER_AREA,
    )
    out = np.full((h + 28, w, 3), 30, np.uint8)
    y = 28 + (h - v.shape[0]) // 2
    x = (w - v.shape[1]) // 2
    out[y : y + v.shape[0], x : x + v.shape[1]] = v
    cv2.putText(out, title, (9, 19), 0, 0.53, (235, 235, 235), 1, cv2.LINE_AA)
    return out


def video(path, frames, fps):
    f = iter(frames)
    first = next(f)
    h, w = first.shape[:2]
    p = subprocess.Popen(
        [
            ffmpeg(),
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    p.stdin.write(first.tobytes())
    n = 1
    for im in f:
        p.stdin.write(im.tobytes())
        n += 1
    p.stdin.close()
    assert p.wait() == 0
    c = cv2.VideoCapture(str(path))
    count = 0
    while c.grab():
        count += 1
    assert count == n
    c.release()
