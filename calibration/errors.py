"""Join independent optical-centre to grid-centre measurements by image."""

import csv
import json
import sys

import numpy as np


def evaluate(poses, truth):
    refs = {}
    for r in truth:
        x = float(r["reference_mm"])
        if not r["image"] or r["image"] in refs or not np.isfinite(x) or x <= 0:
            raise ValueError(r)
        refs[r["image"]] = x
    if not refs:
        raise ValueError("no independent measurements")
    groups = {}
    for p in poses:
        key = p["image"]
        if key not in refs:
            continue
        values = groups.setdefault(p["version"], {})
        estimate = float(p["range_mm"])
        if key in values or not np.isfinite(estimate) or estimate <= 0:
            raise ValueError(p)
        values[key] = estimate - refs[key]
    if not groups:
        raise ValueError("no matches")
    report = {}
    for v, errors in groups.items():
        if errors.keys() != refs.keys():
            raise ValueError(f"{v}: unmatched references {refs.keys() - errors.keys()}")
        e = np.array(list(errors.values()))
        report[v] = dict(
            n=len(e),
            bias_mm=float(e.mean()),
            mae_mm=float(abs(e).mean()),
            rmse_mm=float(np.mean(e**2) ** 0.5),
            p95_abs_mm=float(np.percentile(abs(e), 95)),
            errors_mm=errors,
        )
    return report


if __name__ == "__main__":
    with open(sys.argv[1]) as poses, open(sys.argv[2]) as truth:
        print(
            json.dumps(evaluate(csv.DictReader(poses), csv.DictReader(truth)), indent=2)
        )
