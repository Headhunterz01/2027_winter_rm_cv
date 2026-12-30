"""Join successful segment runs, restoring global frame indices and source FPS."""

import csv
import json
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def join(src, parts, out):
    meta = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames,avg_frame_rate",
                "-of",
                "json",
                src,
            ]
        )
    )["streams"][0]
    fps = Fraction(meta["avg_frame_rate"])
    frames = []
    ranges = []
    clips = []
    offsets = []
    for i, p in enumerate(sorted(parts.glob("[0-9][0-9][0-9]"))):
        if p.name != f"{i:03}":
            raise ValueError(p)
        stats = read(p.with_suffix(".csv"))[0]
        fr = read(p / "frames.csv")
        rg = read(p / "range.csv")
        if len(fr) != int(stats["processed"]) or len(fr) != int(stats["reported"]):
            raise ValueError(p)
        if [int(r["frame"]) for r in fr] != list(range(len(fr))):
            raise ValueError(p)
        if [(int(r["frame"]), int(r["index"])) for r in rg] != [
            (j, k) for j, r in enumerate(fr) for k in range(int(r["count"]))
        ]:
            raise ValueError(p)
        if (p / "camera.yaml").read_bytes() != (parts / "000/camera.yaml").read_bytes():
            raise ValueError("camera change")
        count = int(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=nb_frames",
                    "-of",
                    "csv=p=0",
                    p / "result.mp4",
                ]
            )
        )
        if count != len(fr):
            raise ValueError(p)
        offsets.append(dict(segment=p.name, start=len(frames), count=count))
        for r in fr + rg:
            r["frame"] = int(r["frame"]) + len(frames)
        frames.extend(fr)
        ranges.extend(rg)
        clips.append((p / "result.mp4").resolve())
    if len(frames) != int(meta["nb_frames"]):
        raise ValueError(len(frames))
    out.mkdir()
    write(out / "frames.csv", frames)
    write(out / "range.csv", ranges)
    write(out / "segments.csv", offsets)
    shutil.copyfile(parts / "000/camera.yaml", out / "camera.yaml")
    # Decode each segment separately. Never transfer per-container PTS.
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        "1440x1080",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-vf",
        "drawtext=text=FRAME %{n}:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.7:boxborderw=5:x=w-tw-14:y=12",
        "-fps_mode",
        "passthrough",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "17",
        "-threads",
        "3",
        "-movflags",
        "+faststart",
        out / "result.mp4",
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
        for clip in clips:
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    clip,
                    "-pix_fmt",
                    "yuv420p",
                    "-fps_mode",
                    "passthrough",
                    "-f",
                    "rawvideo",
                    "-",
                ],
                stdout=encoder.stdin,
                check=True,
            )
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("join failed")
    ms = np.array([float(r["ms"]) for r in frames])
    write(
        out.with_suffix(".csv"),
        [
            dict(
                reported=len(frames),
                processed=len(frames),
                hits=sum(int(r["count"]) > 0 for r in frames),
                mean_ms=ms.mean(),
                p50_ms=np.percentile(ms, 50, method="inverted_cdf"),
                p95_ms=np.percentile(ms, 95, method="inverted_cdf"),
            )
        ],
    )


if __name__ == "__main__":
    join(*map(Path, sys.argv[1:]))
