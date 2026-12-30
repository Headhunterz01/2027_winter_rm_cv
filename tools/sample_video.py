"""Sample decoded frames losslessly for the second detector."""

import csv
import sys
from pathlib import Path

import cv2 as cv
import numpy as np


def sample(src, dst):
    cap = cv.VideoCapture(src)
    total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    if total <= 0 or dst.exists():
        raise ValueError(dst)
    selected = set(np.linspace(0, total - 1, 100, dtype=int))
    out = cv.VideoWriter(
        str(dst), cv.VideoWriter_fourcc(*"FFV1"), 10, (int(cap.get(3)), int(cap.get(4)))
    )
    if not out.isOpened():
        raise IOError(dst)
    with dst.with_suffix(".csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["frame", "source_frame"])
        for i, index in enumerate(sorted(selected)):
            cap.set(cv.CAP_PROP_POS_FRAMES, int(index))
            ok, img = cap.read()
            if not ok or round(cap.get(1)) != index + 1:
                raise IOError(index)
            out.write(img)
            w.writerow([i, index])
    out.release()


if __name__ == "__main__":
    sample(sys.argv[1], Path(sys.argv[2]))
