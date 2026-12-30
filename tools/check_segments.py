"""Compare every decoded BGR image in order after stream-copy splitting."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np


def images(files):
    for p in files:
        cap = cv.VideoCapture(str(p))
        if not cap.isOpened():
            raise IOError(p)
        while True:
            ok, img = cap.read()
            if not ok:
                break
            yield img
        cap.release()


if __name__ == "__main__":
    n = 0
    cv.setNumThreads(1)
    for a, b in zip(
        images([sys.argv[1]]),
        images(sorted(Path(sys.argv[2]).glob("*.mp4"))),
        strict=True,
    ):
        if not np.array_equal(a, b):
            raise ValueError(f"frame {n}")
        n += 1
    print("Identical decoded BGR frames:", n)
