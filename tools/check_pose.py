"""Isolate endpoint and pose-solver effects on frame 978, left plate."""

import csv
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np


def get_points(path, prefix):
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r["frame"] == "978"]
    if len(rows) != 2:
        raise ValueError("expected two detections")
    return min(
        [
            np.array(
                [
                    [float(r[f"{prefix}u{i}"]), float(r[f"{prefix}v{i}"])]
                    for i in range(4)
                ]
            )
            for r in rows
        ],
        key=lambda p: p[:, 0].mean(),
    )


def main(folder):
    f = cv.FileStorage(str(folder / "baseline/camera.yaml"), cv.FILE_STORAGE_READ)
    k = f.getNode("camera_matrix").mat()
    d = f.getNode("dist_coeffs").mat()
    f.release()
    # XY convention independent of the upstream YZ plane.
    obj = np.array(
        [
            [-0.0675, -0.0275, 0],
            [0.0675, -0.0275, 0],
            [0.0675, 0.0275, 0],
            [-0.0675, 0.0275, 0],
        ]
    )

    def measure(p):
        ok, r, t = cv.solvePnP(obj, p, k, d, flags=cv.SOLVEPNP_IPPE)
        if not ok:
            raise ValueError(p)

        def rms(r, t):
            return float(
                np.linalg.norm(cv.projectPoints(obj, r, t, k, d)[0][:, 0] - p) / 2
            )

        result = dict(
            left_px=float(np.linalg.norm(p[0] - p[3])),
            right_px=float(np.linalg.norm(p[1] - p[2])),
            ippe_m=float(np.linalg.norm(t)),
            rms_px=rms(r, t),
        )
        r, t = cv.solvePnPRefineLM(obj, p, k, d, r, t)
        return dict(**result, lm_m=float(np.linalg.norm(t)), lm_rms_px=rms(r, t))

    paths = [folder / name / "range.csv" for name in ("baseline", "yolo")]
    a, b = [get_points(p, "raw_") for p in paths]
    hybrid = a.copy()
    hybrid[[0, 3]] = b[[0, 3]]
    result = dict(
        raw_cv=measure(a),
        raw_yolo=measure(b),
        cv_with_yolo_left_bar=measure(hybrid),
        cv_with_yolo_right_bar=measure(a + b - hybrid),
        final_cv=measure(get_points(paths[0], "")),
        final_yolo=measure(get_points(paths[1], "")),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
