#!/usr/bin/env python3
"""Live camera with the V3 training view blended on top, to put the camera and tree back where they were.

    .venv/bin/python ../apple_il/camera_overlay.py      (run from IMECHackathon2026, via the disclaimer wrapper)

Keys: 1-9 = how much of the training view to show (10%..90%), d = difference view, e = edges of training view,
q / Esc = quit (frees the camera for LeLab).
"""
import glob
import os

import cv2
import numpy as np

VIDEOS = sorted(glob.glob(os.path.join(
    os.path.expanduser("~/.cache/huggingface/lerobot"), os.environ.get("HF_USER", "your-hf-username"),
    "apple_v3_*/videos/observation.images.Main_Camera/chunk-000/file-000.mp4")))


def reference():
    """Median of the first frame of every V3 recording: the rest-pose view, with passers-by averaged out."""
    frames = []
    for p in VIDEOS:
        c = cv2.VideoCapture(p)
        ok, f = c.read()
        if ok:
            frames.append(cv2.resize(f, (640, 480)))
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def main():
    ref = reference()
    edges = cv2.Canny(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), 60, 160)
    cam = cv2.VideoCapture(0)
    alpha, mode = 0.5, "blend"
    while True:
        ok, live = cam.read()
        if not ok:
            continue
        live = cv2.resize(live, (640, 480))
        if mode == "diff":
            out = cv2.absdiff(live, ref)
        elif mode == "edges":
            out = live.copy()
            out[edges > 0] = (0, 255, 255)
        else:
            out = cv2.addWeighted(ref, alpha, live, 1 - alpha, 0)
        label = f"{mode}" + (f" {int(alpha * 100)}% training" if mode == "blend" else "")
        cv2.putText(out, label + "   1-9 blend  d diff  e edges  q quit", (8, 22), 0, 0.55, (0, 255, 255), 2)
        cv2.imshow("Camera vs V3 training view", out)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27):
            break
        if ord("1") <= k <= ord("9"):
            alpha, mode = (k - ord("0")) / 10, "blend"
        elif k == ord("d"):
            mode = "diff"
        elif k == ord("e"):
            mode = "edges"
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
