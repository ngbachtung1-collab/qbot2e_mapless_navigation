#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry_feasibility import boxes_overlap, geometric_path_check, resolution_sensitivity, static_preflight


def obstacle(identifier, x, y, length=.4, width=.4):
    return {"object_id": identifier, "pose": {"x_m": x, "y_m": y, "yaw_rad": 0.0}, "dimensions_m": [length, width, .5], "components": []}


def record(obstacles):
    return {"start": {"x": 0.0, "y": 0.0}, "goal": {"x": 1.0, "y": 0.0}, "obstacles": obstacles}


class GeometryFeasibilityTests(unittest.TestCase):
    def test_static_preflight_pass_does_not_claim_gazebo_certification(self):
        result = static_preflight(record([obstacle("a", .5, 1)]), 2.5, .16)
        self.assertEqual(result["status"], "STATIC_PREFLIGHT_PASS")
        self.assertIn("route connectivity", result["not_certified"])
        self.assertAlmostEqual(result["minimum_navigation_clearance_m"], .20)
        self.assertAlmostEqual(result["required_obstacle_center_clearance_m"], .36)

    def test_twenty_centimetre_clearance_is_enforced_beyond_robot_radius(self):
        result = static_preflight(record([obstacle("near_start", .45, 0, .2, .2)]), 2.5, .175)
        self.assertEqual(result["status"], "STATIC_PREFLIGHT_FAIL")
        self.assertIn("START_FOOTPRINT_COLLISION", {issue["kind"] for issue in result["issues"]})

    def test_start_clearance_and_boundary_failures_are_visible(self):
        result = static_preflight(record([obstacle("start", .1, 0), obstacle("edge", 2.4, 0, 1, 1)]), 2.5, .16)
        self.assertEqual(result["status"], "STATIC_PREFLIGHT_FAIL")
        self.assertEqual({issue["kind"] for issue in result["issues"]}, {"START_FOOTPRINT_COLLISION", "WORLD_BOUNDARY"})

    def test_distinct_obstacle_overlap_is_rejected_but_compounds_are_one_object(self):
        result = static_preflight(record([obstacle("a", .5, 1), obstacle("b", .6, 1)]), 2.5, .16)
        self.assertIn("DISTINCT_OBSTACLE_OVERLAP", {issue["kind"] for issue in result["issues"]})
        self.assertTrue(boxes_overlap({"x": 0, "y": 0, "length": 1, "width": 1, "yaw": 0}, {"x": .5, "y": 0, "length": 1, "width": 1, "yaw": 0}))

    def test_open_area_has_geometric_path_without_kinematic_claim(self):
        result = geometric_path_check(record([]), 2.5, .175, .1)
        self.assertTrue(result["START_GOAL_VALID"])
        self.assertTrue(result["GEOMETRIC_PATH_EXISTS"])
        self.assertEqual(result["KINEMATICALLY_EXECUTABLE"], "UNKNOWN_KINEMATIC")
        self.assertGreater(len(result["path_xy"]), 1)

    def test_wall_across_usable_world_rejects_geometric_path(self):
        wall = obstacle("wall", 1.0, 0, .2, 5.0)
        scenario = record([wall])
        scenario["goal"]["x"] = 2.0
        result = geometric_path_check(scenario, 2.5, .175, .1)
        self.assertTrue(result["START_GOAL_VALID"])
        self.assertFalse(result["GEOMETRIC_PATH_EXISTS"])
        self.assertEqual(result["reason"], "NO_4_CONNECTED_PATH_AT_RECORDED_RESOLUTION")

    def test_resolution_sensitivity_is_reported_not_hidden(self):
        result = resolution_sensitivity(record([]), 2.5, .175, (.1, .2))
        self.assertFalse(result["resolution_sensitive"])
        self.assertEqual([item["resolution_m"] for item in result["results"]], [.1, .2])


if __name__ == "__main__":
    unittest.main()
