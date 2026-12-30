import csv
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for i in sys.argv[2:]:
    counts = []
    for name in ("baseline", "yolo"):
        run = root / f"{name}{i}"
        with run.with_suffix(".csv").open() as f:
            row = next(csv.DictReader(f))
        with (run / "frames.csv").open() as f:
            counts.append([int(frame["count"]) for frame in csv.DictReader(f)])
        if len(counts[-1]) != int(row["processed"]):
            raise ValueError(run)
        rows.append(dict(video=i, engine=name, **row))
    both, cv, yolo, none = [0] * 4
    for x, y in zip(*counts, strict=True):
        if x and y:
            both += 1
        elif x:
            cv += 1
        elif y:
            yolo += 1
        else:
            none += 1
    print(i, both, cv, yolo, none)
with (root / "summary.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
