"""Match detections on original corners so refinement cannot change the sample."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(folder):
    with (folder / "frames.csv").open() as f:
        counts = [int(r["count"]) for r in csv.DictReader(f)]
    frames = defaultdict(list)
    with (folder / "range.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [(int(r["frame"]), int(r["index"])) for r in rows] != [
        (i, j) for i, n in enumerate(counts) for j in range(n)
    ]:
        raise ValueError(folder)
    for r in rows:
        r["points"] = np.array(
            [[float(r[f"raw_u{i}"]), float(r[f"raw_v{i}"])] for i in range(4)]
        )
        frames[int(r["frame"])].append(r)
    return frames, dict(
        frames=len(counts),
        detections=len(rows),
        accepted=sum(bool(r["range_m"]) for r in rows),
        refined=sum(int(r["refined"]) for r in rows),
        raw_valid=sum(bool(r["raw_m"]) for r in rows),
        valid_frames=len({r["frame"] for r in rows if r["range_m"]}),
    )


def compatible(a, b):
    return (
        a["type"] == b["type"]
        and np.max(np.linalg.norm(a["points"] - b["points"], axis=1)) <= 12
    )


def pair(i, a, b):
    record = dict(
        frame=i,
        cv_index=a["index"],
        yolo_index=b["index"],
        cv_refined=a["refined"],
        yolo_refined=b["refined"],
    )
    for tag, key in [("raw", "raw_m"), ("final", "range_m")]:
        x, y = float(a[key]), float(b[key])
        record.update(
            {tag + "_cv_m": x, tag + "_yolo_m": y, tag + "_abs_m": round(abs(x - y), 7)}
        )
    return record


def describe(pairs):
    if not pairs:
        return dict(n=0)
    before, after = [
        np.array([r[tag + "_abs_m"] for r in pairs]) for tag in ["raw", "final"]
    ]

    def dist(a):
        return dict(
            median_m=float(np.median(a)),
            mean_m=float(a.mean()),
            p95_m=float(np.percentile(a, 95)),
            over_30cm=int(sum(a > 0.3)),
        )

    return dict(
        n=len(pairs),
        frames=len(set(r["frame"] for r in pairs)),
        raw=dist(before),
        final=dist(after),
        improved=int(sum(before > after)),
        worse=int(sum(before < after)),
        same=int(sum(before == after)),
    )


def main(root):
    cv, cstat = read(root / "baseline")
    y, ystat = read(root / "yolo")
    if cstat["frames"] != ystat["frames"]:
        raise ValueError("frame count mismatch")
    pairs = []
    unique = 0
    for i in sorted(cv.keys() & y.keys()):
        for a in cv[i]:
            candidates = [b for b in y[i] if compatible(a, b)]
            if len(candidates) != 1:
                continue
            b = candidates[0]
            if sum(compatible(other, b) for other in cv[i]) != 1:
                continue
            unique += 1
            if all(r[k] for r in [a, b] for k in ["raw_m", "range_m"]):
                pairs.append(pair(i, a, b))
    if not pairs:
        raise ValueError("no valid pairs")
    summary = dict(baseline=cstat, yolo=ystat, unique=unique, all=describe(pairs))
    for n in range(3):
        summary[f"refined_{n}"] = describe(
            [r for r in pairs if int(r["cv_refined"]) + int(r["yolo_refined"]) == n]
        )
    with (root / "pairs.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=pairs[0], lineterminator="\n")
        w.writeheader()
        w.writerows(pairs)
    (root / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
