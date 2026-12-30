"""Verify full decodes outside the timed section."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def count(p):
    return int(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "csv=p=0",
                str(p),
            ]
        )
        .strip()
        .split(b",")[0]
    )


def verify(src, dest, summary):
    n = count(src)
    with open(summary) as f:
        row = next(csv.DictReader(f))
    with (dest / "frames.csv").open() as f:
        frames = list(csv.DictReader(f))
    actual = count(dest / "result.mp4")
    if not (
        n == actual == len(frames) == int(row["processed"])
        and all(int(f["frame"]) == i for i, f in enumerate(frames))
        and sum(int(f["count"]) > 0 for f in frames) == int(row["hits"])
    ):
        raise ValueError((src, n, actual, row))
    print(dest, n, "OK")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for i, item in enumerate(json.load(open("data/drive.json"))):
            with open(f"data/raw/{i}.mp4", "rb") as f:
                if (
                    hashlib.file_digest(f, "sha256").hexdigest()
                    != item["sha256_checksum"]
                ):
                    raise ValueError(item["title"])
            print(item["title"], "OK")
    else:
        verify(*map(Path, sys.argv[1:]))
