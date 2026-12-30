"""Evaluate manual frame/index correspondences for the same video and detector."""

import csv
import json
import sys
from pathlib import Path

from errors import evaluate


def load(path):
    with open(path) as f:
        for row in csv.DictReader(f):
            row["image"] = f"{int(row['frame'])}/{int(row['index'])}"
            yield row


def compare(truth, folders):
    refs = list(load(truth))
    report = {}
    for folder in folders:
        if folder.name in report:
            raise ValueError("use distinct run names")
        poses = [
            dict(
                image=r["image"],
                version=folder.name,
                range_mm=float(r["range_m"]) * 1000,
            )
            for r in load(folder / "range.csv")
            if r["status"] == "ok"
        ]
        report.update(evaluate(poses, refs))
    if not report:
        raise ValueError("missing run")
    return report


if __name__ == "__main__":
    print(json.dumps(compare(sys.argv[1], list(map(Path, sys.argv[2:]))), indent=2))
