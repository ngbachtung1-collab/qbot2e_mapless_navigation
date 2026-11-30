#!/usr/bin/env python3
import tempfile
import unittest

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth_render import depth_to_gray, render_raw_depth_gray


class DepthRenderTests(unittest.TestCase):
    def test_fixed_scale_is_monotonic_and_invalid_is_separate(self):
        frame = np.asarray([[1.0, 2.0, np.nan], [0.0, 3.0, 4.0]], dtype=np.float32)
        image, invalid = depth_to_gray(frame, 1.0, 4.0)
        self.assertEqual(float(image[0, 0]), 0.0)
        self.assertAlmostEqual(float(image[0, 1]), 1.0 / 3.0)
        self.assertEqual(float(image[1, 2]), 1.0)
        self.assertTrue(invalid[0, 2])
        self.assertTrue(invalid[1, 0])
        self.assertTrue(np.isnan(image[0, 2]))

    def test_same_physical_value_has_same_intensity_across_frames(self):
        first, _ = depth_to_gray(np.asarray([[2.0]], dtype=np.float32), 1.0, 4.0)
        second, _ = depth_to_gray(np.asarray([[2.0, 4.0]], dtype=np.float32), 1.0, 4.0)
        self.assertEqual(float(first[0, 0]), float(second[0, 0]))

    def test_renderer_writes_two_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "frame"
            depth, mask = render_raw_depth_gray(np.ones((2, 2), dtype=np.float32), 0.5, 2.0, prefix)
            self.assertTrue(depth.is_file())
            self.assertTrue(mask.is_file())


if __name__ == "__main__":
    unittest.main()
