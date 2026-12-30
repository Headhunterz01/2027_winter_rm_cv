import csv
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np


class Traditional(unittest.TestCase):
    def test_retry_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = np.zeros((240, 320, 3), np.uint8)
            # Pure blue, no bright core. Must not become a pair of light bars.
            for x in [105, 205]:
                cv.rectangle(image, (x, 100), (x + 8, 140), (230, 0, 0), -1)
            cv.imwrite(str(root / "reflection.png"), image)
            for cfg, expected in [("tongji", 0), ("baseline", 1)]:
                target = root / cfg
                subprocess.run(
                    ["build/baseline", cfg + ".yaml", root / "reflection.png", target],
                    check=True,
                    capture_output=True,
                )
                with (target / "stages.csv").open() as f:
                    r = next(csv.DictReader(f))
                    self.assertEqual(int(r["retried"]), expected)
                    self.assertEqual(int(r["retry_bars"]), 0)
                    self.assertEqual(int(r["retry_kept"]), 0)
