"""Pose of the centre of a 9 x 6 inner-corner grid, millimetres."""

import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

CONFIG = Path(__file__).parent / "configs"
FILES = {"V1": "camera_46.yaml", "V2": "camera_radial.yaml"}
GRID = np.zeros((54, 3), np.float64)
GRID[:, :2] = (np.mgrid[:9, :6].T.reshape(-1, 2) - [4, 2.5]) * 24


def read(path):
    f = cv.FileStorage(str(path), cv.FILE_STORAGE_READ)
    if not f.isOpened():
        raise ValueError(path)
    k = f.getNode("camera_matrix").mat()
    d = f.getNode("dist_coeffs").mat()
    size = tuple(f.getNode("image_" + x).real() for x in ["width", "height"])
    square = f.getNode("square_mm_assumed").real()
    f.release()
    if (
        size != (1280, 720)
        or square != 24
        or k is None
        or d is None
        or k.shape != (3, 3)
        or d.shape not in [(5, 1), (1, 5)]
        or not np.isfinite(k).all()
        or not np.isfinite(d).all()
        or not np.allclose(k[2], [0, 0, 1])
        or k[0, 1] != 0
        or k[1, 0] != 0
        or any(k[i, i] <= 0 or not 0 < k[i, 2] < size[i] for i in range(2))
    ):
        raise ValueError(f"invalid calibration {path}")
    return k, d


def solve(points, k, d):
    ok, r, t = cv.solvePnP(GRID, points, k, d)
    if not ok or np.min((GRID @ cv.Rodrigues(r)[0].T + t.ravel())[:, 2]) <= 0:
        raise ValueError("invalid pose")
    projected = cv.projectPoints(GRID, r, t, k, d)[0]
    rms = float(np.sqrt(np.mean(np.sum((projected - points) ** 2, axis=2))))
    if not np.isfinite(rms):
        raise ValueError("nonfinite projection")
    return dict(
        rms_px=rms,
        range_mm=float(np.linalg.norm(t)),
        **dict(
            zip(
                ["x_mm", "y_mm", "z_mm", "rx_rad", "ry_rad", "rz_rad"],
                np.r_[t.ravel(), r.ravel()].tolist(),
            )
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--version", choices=["V1", "V2", "both"], default="V2")
    args = ap.parse_args()
    models = {
        v: read(CONFIG / path)
        for v, path in FILES.items()
        if args.version in [v, "both"]
    }
    cv.setNumThreads(2)
    rows = []
    failed = []
    deltas = []
    for folder in args.folders:
        files = sorted(
            p for p in folder.iterdir() if p.suffix.lower() in [".jpg", ".png", ".jpeg"]
        )
        if not files:
            raise ValueError(folder)
        for p in files:
            key = folder.name + "/" + p.name
            im = cv.imread(str(p))
            if im is None or im.shape[:2] != (720, 1280):
                raise ValueError(f"{key}: expected 1280x720")
            ok, pts = cv.findChessboardCornersSB(
                cv.cvtColor(im, cv.COLOR_BGR2GRAY),
                (9, 6),
                flags=cv.CALIB_CB_EXHAUSTIVE | cv.CALIB_CB_ACCURACY,
            )
            if not ok:
                failed.append(key)
                continue
            for version, (k, d) in models.items():
                rows.append(
                    dict(image=key, version=version, **solve(pts.astype(float), k, d))
                )
            if len(models) == 2:
                deltas.append(rows[-1]["range_mm"] - rows[-2]["range_mm"])
    if not rows:
        raise ValueError("no chessboard found")
    report = {"failures": failed}
    for version in models:
        errors = np.array([r["rms_px"] for r in rows if r["version"] == version])
        report[version] = dict(
            n=len(errors),
            pooled_rms_px=float(np.mean(errors**2) ** 0.5),
            median_px=float(np.median(errors)),
            max_px=float(max(errors)),
        )
    if deltas:
        report["V2_minus_V1_mm"] = dict(
            mean=float(np.mean(deltas)),
            median_abs=float(np.median(np.abs(deltas))),
            max_abs=float(max(np.abs(deltas))),
        )
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "poses.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
