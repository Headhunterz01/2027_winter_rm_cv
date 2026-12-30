"""Check frame/detection alignment and summarize accepted estimates."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def summarize(folder):
    with (folder / "frames.csv").open() as f:
        frames = list(csv.DictReader(f))
    with (folder / "range.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = [(i, j) for i, fr in enumerate(frames) for j in range(int(fr["count"]))]
    if expected != [(int(r["frame"]), int(r["index"])) for r in rows]:
        raise ValueError("incomplete detection log")
    valid = [r for r in rows if r["status"] == "ok"]
    for r in rows:
        if r["status"] == "ok":
            if (
                not 0 < float(r["z_m"]) <= float(r["range_m"]) + 1e-5
                or not 0 <= float(r["rms_px"]) <= 3
            ):
                raise ValueError(r)
        elif r["range_m"] or r["z_m"]:
            raise ValueError(r)

    def median(field):
        return float(np.median([float(r[field]) for r in valid])) if valid else None

    return dict(
        frames=len(frames),
        detections=len(rows),
        status=dict(Counter(r["status"] for r in rows)),
        valid_frames=len(set(r["frame"] for r in valid)),
        sizes=dict(Counter(r["type"] for r in valid)),
        median_m=median("range_m"),
        median_rms_px=median("rms_px"),
    )


if __name__ == "__main__":
    print(json.dumps({p.name: summarize(p) for p in map(Path, sys.argv[1:])}, indent=2))
