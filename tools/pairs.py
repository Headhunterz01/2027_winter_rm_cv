"""Manual review panels. Frame numbers are zero based."""

import csv
import sys
from pathlib import Path

import cv2 as cv
import numpy as np


def compare(root, i, indices):
    caps = [
        cv.VideoCapture(str(root / f"{name}{i}" / "result.mp4"))
        for name in ["baseline", "yolo"]
    ]
    pairs = []
    for index in indices:
        panels = []
        for cap in caps:
            cap.set(cv.CAP_PROP_POS_FRAMES, index)
            ok, img = cap.read()
            if not ok:
                raise ValueError(index)
            h, w = img.shape[:2]
            s = min(720 / w, 540 / h)
            panels.append(cv.resize(img, None, fx=s, fy=s, interpolation=cv.INTER_AREA))
        pairs.append(np.hstack(panels))
    if not cv.imwrite(str(root / f"pair{i}.jpg"), np.vstack(pairs)):
        raise IOError(i)
    for cap in caps:
        cap.release()


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for i in sys.argv[2:]:
        counts = []
        for name in ["baseline", "yolo"]:
            with (root / f"{name}{i}" / "frames.csv").open() as f:
                counts.append(np.array([int(r["count"]) for r in csv.DictReader(f)]))
        a, b = counts
        print(
            i,
            "both/cv only/yolo only/neither",
            np.bincount((a == 0) * 2 + (b == 0), minlength=4),
        )
        indices = []
        for mask in [
            (a > 0) & (b == 0),
            (b > 0) & (a == 0),
            (a > 0) & (b > 0),
            (a == 0) & (b == 0),
        ]:
            idx = np.flatnonzero(mask)
            if len(idx):
                indices.append(int(idx[len(idx) // 2]))
        print(indices)
        compare(root, i, indices)
