"""Repeat IPPE on identical small-plate corners with the two known heights."""

import csv
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np


def check(folder):
    f = cv.FileStorage(str(folder / "camera.yaml"), cv.FILE_STORAGE_READ)
    k = f.getNode("camera_matrix").mat()
    d = f.getNode("dist_coeffs").mat()
    f.release()
    deltas = []
    replay = []
    with (folder / "range.csv").open() as rows:
        for r in csv.DictReader(rows):
            if r["status"] != "ok" or r["type"] != "small":
                continue
            corners = np.asarray(
                [[r[f"u{i}"], r[f"v{i}"]] for i in range(4)], np.float32
            )
            estimates = {}
            for height in [55, 56]:
                obj = np.array(
                    [
                        [0, 135, height],
                        [0, -135, height],
                        [0, -135, -height],
                        [0, 135, -height],
                    ],
                    np.float32,
                ) * np.float32(0.0005)
                ok, _, t = cv.solvePnP(obj, corners, k, d, flags=cv.SOLVEPNP_IPPE)
                if not ok or not np.isfinite(t).all() or t[2, 0] <= 0:
                    raise ValueError(r)
                estimates[height] = float(np.linalg.norm(t))
            deltas.append(1000 * (estimates[56] - estimates[55]))
            replay.append(
                abs(estimates[int(r["height_mm"])] - float(r["range_m"])) * 1000
            )
    if not deltas:
        raise ValueError("no accepted small plates")
    return dict(
        n=len(deltas),
        median_signed_mm=float(np.median(deltas)),
        p95_abs_mm=float(np.percentile(np.abs(deltas), 95)),
        rounded_csv_replay_max_mm=float(max(replay)),
    )


if __name__ == "__main__":
    print(json.dumps({p.name: check(p) for p in map(Path, sys.argv[1:])}, indent=2))
