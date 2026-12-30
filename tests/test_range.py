import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np


class Integration(unittest.TestCase):
    def test_camera_guard(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "img.png"
            cv.imwrite(str(p), np.zeros((720, 1280, 3), np.uint8))
            for name in ("camera_46", "camera_radial", "summer"):
                out = Path(t) / name
                proc = subprocess.run(
                    [
                        "build/baseline",
                        "baseline.yaml",
                        str(p),
                        str(out),
                        f"calibration/configs/{name}.yaml",
                        "tongji",
                    ],
                    capture_output=True,
                )
                if name == "summer":
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn(b"resolution mismatch", proc.stderr)
                else:
                    self.assertEqual(proc.returncode, 0)
                    self.assertEqual(
                        len((out / "range.csv").read_text().splitlines()), 1
                    )

    def test_armor_reference(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            (p / "truth.csv").write_text("frame,index,reference_mm\n0,1,3000\n")
            args = [sys.executable, "calibration/armor_errors.py", str(p / "truth.csv")]
            for version, d in [("V1", 3.01), ("V2", 2.98)]:
                folder = p / version
                folder.mkdir()
                (folder / "range.csv").write_text(
                    f"frame,index,status,range_m\n0,0,ok,7\n0,1,ok,{d}\n"
                )
                args.append(str(folder))
            data = json.loads(subprocess.check_output(args))
            self.assertAlmostEqual(data["V1"]["bias_mm"], 10)
            self.assertAlmostEqual(data["V2"]["bias_mm"], -20)
            (p / "truth.csv").write_text("frame,index,reference_mm\n1,2,3000\n")
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
