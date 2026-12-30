import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2 as cv
import numpy as np


def inspect(p, out):
    meta = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(p),
            ]
        )
    )
    s = meta["streams"][0]
    cap = cv.VideoCapture(str(p))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    if not n:
        raise ValueError(p)
    samples = []
    cap = cv.VideoCapture(str(p))
    for i in np.linspace(0, n - 1, 9, dtype=int):
        cap.set(cv.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            raise ValueError((p, i))
        h, w = f.shape[:2]
        scale = min(400 / w, 250 / h)
        tile = np.zeros((270, 400, 3), np.uint8)
        a = cv.resize(f, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        tile[: len(a), : a.shape[1]] = a
        cv.putText(tile, f"{p.stem} / {i}", (6, 265), 0, 0.5, (255, 255, 255))
        samples.append(tile)
    out.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(
        str(out / (p.stem + ".jpg")),
        np.vstack([np.hstack(samples[j : j + 3]) for j in (0, 3, 6)]),
    ):
        raise IOError(p)
    with p.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(
        file=p.name,
        sha256=digest,
        decoded=n,
        rotation=next(
            (a["rotation"] for a in s.get("side_data_list", []) if "rotation" in a),
            s.get("tags", {}).get("rotate", 0),
        ),
        tags=meta["format"].get("tags"),
        **{
            k: s.get(k)
            for k in "width height codec_name avg_frame_rate duration nb_frames bit_rate".split()
        },
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    rows = [inspect(Path(p), out) for p in sys.argv[2:]]
    (out / "index.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
