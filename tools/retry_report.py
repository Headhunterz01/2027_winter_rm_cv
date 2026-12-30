"""Compare first-pass and final outputs, save uniformly sampled additions."""

import csv
import sys
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def audit(folder):
    stages = read(folder / "stages.csv")
    frames = read(folder / "frames.csv")
    extra = []
    labels = Counter()
    for i, (s, f) in enumerate(zip(stages, frames, strict=True)):
        if (
            i != int(s["frame"])
            or i != int(f["frame"])
            or int(s["kept"]) + int(s["retry_kept"]) != int(f["count"])
        ):
            raise ValueError(i)
        if int(s["kept"]) and int(s["retried"]):
            raise ValueError(i)
        if int(s["retry_kept"]):
            extra.append(i)
            labels.update(l.split()[0] for l in f["labels"].split("|") if l)
    print(folder.name, "added labels", labels)
    if extra:
        cap = cv.VideoCapture(str(folder / "result.mp4"))
        samples = []
        for idx in np.linspace(0, len(extra) - 1, 9, dtype=int):
            cap.set(cv.CAP_PROP_POS_FRAMES, extra[idx])
            ok, im = cap.read()
            if not ok:
                raise IOError(extra[idx])
            h, w = im.shape[:2]
            scale = min(460 / w, 330 / h)
            im = cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
            samples.append(im)
        if not cv.imwrite(
            str(folder / "added.jpg"),
            np.vstack([np.hstack(samples[i : i + 3]) for i in range(0, 9, 3)]),
        ):
            raise IOError(folder)
    return dict(
        video=folder.name,
        frames=len(frames),
        primary=sum(int(r["kept"]) > 0 for r in stages),
        retried=sum(int(r["retried"]) for r in stages),
        added=len(extra),
        final=sum(int(f["count"]) > 0 for f in frames),
        mean_ms=round(np.mean([float(f["ms"]) for f in frames]), 3),
    )


if __name__ == "__main__":
    rows = [audit(Path(p)) for p in sys.argv[2:]]
    with open(sys.argv[1], "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
