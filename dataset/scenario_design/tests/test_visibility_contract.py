#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visibility_contract import actor_visibility_boundary, frustum_eligibility, visibility_counts


class VisibilityContractTests(unittest.TestCase):
    def test_requires_bound_camera_transform_and_range(self):
        self.assertEqual(frustum_eligibility({"forward_m": 1, "lateral_m": 0, "vertical_m": 0}, None, .5, .1, 5)["status"], "VISIBILITY_UNRESOLVED_TRANSFORM")
        self.assertEqual(frustum_eligibility({"forward_m": 6, "lateral_m": 0, "vertical_m": 0}, .5, .5, .1, 5)["reason"], "CLIP_RANGE")

    def test_frustum_does_not_imply_depth_confirmation(self):
        self.assertTrue(frustum_eligibility({"forward_m": 1, "lateral_m": .1, "vertical_m": 0}, .5, .5, .1, 5)["is_in_fov"])
        result = visibility_counts(100, 20, 5, None)
        self.assertEqual(result["status"], "GEOMETRIC_ONLY")
        self.assertIsNone(result["depth_confirmed"])

    def test_counts_keep_occlusion_invalidity_and_depth_distinct(self):
        result = visibility_counts(80, 20, 8, 6)
        self.assertEqual(result["geometric_occluded_count"], 12)
        self.assertEqual(result["pixel_fraction"], .075)
        self.assertTrue(result["depth_confirmed"])

    def test_privileged_visibility_never_becomes_actor_input(self):
        self.assertEqual(actor_visibility_boundary()["actor_input"], "FORBIDDEN_WITHOUT_OBSERVATION_REDESIGN")


if __name__ == "__main__":
    unittest.main()
