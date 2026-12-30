"""Create a synchronized edge overlay from the original video and logged corners."""

import csv
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np


def render(root, video):
    cv.setNumThreads(1)
    runs = []
    for name in ["baseline", "yolo"]:
        data = defaultdict(list)
        with (root / name / "range.csv").open() as f:
            for row in csv.DictReader(f):
                idx = int(row["frame"])
                if idx > 1119:
                    break
                if idx >= 820:
                    data[idx].append(row)
        runs.append(data)
    cap = cv.VideoCapture(video)
    cap.set(cv.CAP_PROP_POS_FRAMES, 820)
    width, height = 1440, 590
    raw = (64, 165, 255)
    final = (188, 240, 58)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        "25",
        "-i",
        "-",
        "-threads",
        "2",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(root / "edges.mp4"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
        for idx in range(820, 1120):
            ok, image = cap.read()
            if not ok:
                raise IOError(idx)
            canvas = np.full((height, width, 3), (29, 23, 18), np.uint8)

            def label(text, x, y, size=0.62, color=(245, 245, 245)):
                cv.putText(
                    canvas,
                    text,
                    (x, y),
                    cv.FONT_HERSHEY_SIMPLEX,
                    size,
                    color,
                    1,
                    cv.LINE_AA,
                )

            label("TEST.MP4   /   FRAME %04d" % idx, 25, 35, 0.67)
            label("RAW", 940, 35, 0.64, raw)
            label("OUTPUT     |     CAMERA RANGE (m)", 1030, 35, 0.64, final)
            for col, rows in enumerate(runs):
                offset = col * 720
                label(["OpenCV", "YOLO11"][col], offset + 25, 85, 0.84)
                crop = cv.resize(image[495:755, 480:940], (690, 390))
                for j, r in enumerate(
                    sorted(rows[idx], key=lambda a: float(a["raw_u0"]))
                ):
                    for prefix, color in [("raw_", raw), ("", final)]:
                        pts = np.array(
                            [
                                [float(r[f"{prefix}u{i}"]), float(r[f"{prefix}v{i}"])]
                                for i in range(4)
                            ]
                        )
                        pts = np.rint((pts - [480, 495] + 0.5) * 1.5 - 0.5).astype(
                            np.int32
                        )
                        for p in pts:
                            cv.circle(
                                crop,
                                p,
                                5 if prefix else 2,
                                color,
                                1 if prefix else -1,
                                cv.LINE_AA,
                            )
                    point = tuple(pts.mean(axis=0).astype(int) - [6, 51])
                    cv.putText(
                        crop, str(j + 1), point, 0, 0.65, (255, 255, 255), 2, cv.LINE_AA
                    )

                    def number(field):
                        return ("%.3f" % float(r[field])) if r[field] else "N/A"

                    x = offset + 24 + j * 225
                    if j < 3:
                        label(str(j + 1), x, 541)
                        label(number("raw_m"), x + 27, 541, 0.61, raw)
                        label(">", x + 99, 541)
                        label(number("range_m"), x + 124, 541, 0.61, final)
                canvas[102:492, offset + 15 : offset + 705] = crop
            label(
                "Numbered left to right in each panel   /   Same camera and 135 x 55 mm small plate   /   Estimates only",
                25,
                576,
                0.49,
                (182, 172, 158),
            )
            if idx == 978:
                cv.imwrite(str(root / "edges.png"), canvas)
            writer.stdin.write(canvas.tobytes())
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    render(Path(sys.argv[1]), sys.argv[2])
