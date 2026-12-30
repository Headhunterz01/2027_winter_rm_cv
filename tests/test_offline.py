import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from calibration.board import CONFIG, FILES, GRID, read, solve
from calibration.errors import evaluate


class Offline(unittest.TestCase):
    def test_pose(self):
        for path in FILES.values():
            k, d = read(CONFIG / path)
            pts = cv.projectPoints(
                GRID, np.array([0.1, 0.2, 0.3]), np.array([30.0, 40.0, 1000.0]), k, d
            )[0]
            row = solve(pts, k, d)
            self.assertAlmostEqual(row["range_mm"], np.hypot(50, 1000), places=4)
            self.assertLess(row["rms_px"], 1e-5)

    def test_stats(self):
        rows = [
            dict(image=i, version="V1", range_mm=x) for i, x in [("a", 98), ("b", 104)]
        ]
        truth = [dict(image=i, reference_mm=100) for i in "ab"]
        report = evaluate(rows, truth)["V1"]
        self.assertEqual(report["mae_mm"], 3)
        self.assertEqual(report["bias_mm"], 1)
        self.assertAlmostEqual(report["rmse_mm"], 10**0.5)
        for bad in [[], truth * 2, truth + [dict(image="c", reference_mm=99)]]:
            with self.assertRaises(ValueError):
                evaluate(rows, bad)

    def test_invalid_camera(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "bad.yaml"
            p.write_text((CONFIG / FILES["V2"]).read_text().replace("1280", "720"))
            with self.assertRaises(ValueError):
                read(p)

    def test_wrong_input_size(self):
        with tempfile.TemporaryDirectory() as t:
            cv.imwrite(t + "/x.png", np.zeros((1080, 1440, 3), np.uint8))
            cmd = ["python3", "calibration/board.py", t + "/out", t]
            r = subprocess.run(cmd, capture_output=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(b"1280x720", r.stderr)

    def test_files(self):
        with tempfile.TemporaryDirectory() as t:
            cv.imwrite(t + "/x.png", np.zeros((360, 640, 3), np.uint8))
            for name in ["baseline", "yolo"]:
                if name == "yolo" and not Path("build/yolo").exists():
                    continue
                cmd = ["build/" + name, name + ".yaml", t + "/x.png", t + "/" + name]
                subprocess.run(cmd, check=True, capture_output=True)
                self.assertTrue(Path(t, name, "result.png").is_file())
                self.assertNotEqual(
                    subprocess.run(cmd, capture_output=True).returncode, 0
                )
                self.assertNotEqual(
                    subprocess.run(
                        cmd[:2] + ["missing", t + "/out"], capture_output=True
                    ).returncode,
                    0,
                )
