#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry_classifier import classify_provisional, obstacle_boxes, wrap
from geometry_feasibility import point_in_box
from scenario_design import candidate_record, load_yaml


def record(obstacles, goal=(2.0, 0.0)):
    return {"start": {"x": 0.0, "y": 0.0}, "goal": {"x": goal[0], "y": goal[1]}, "obstacles": obstacles}


def box(identifier, x, y):
    return {"object_id": identifier, "pose": {"x_m": x, "y_m": y, "yaw_rad": 0.0}, "dimensions_m": [.2, .2, .5], "components": []}


def complete_route(corridors=None, interactions=None):
    return {"complete": True, "corridors": corridors or [], "interactions": interactions or []}


class GeometryClassifierTests(unittest.TestCase):
    def test_clear_route_with_complete_evidence_is_open(self):
        scenario = record([])
        scenario["route_evidence"] = complete_route()
        result = classify_provisional(scenario)
        self.assertEqual(result["primary_family"], "OPEN_GOAL_APPROACH")
        self.assertEqual(result["status"], "PROVISIONAL")

    def test_centered_box_is_frontal(self):
        result = classify_provisional(record([box("o", 1, 0)]))
        self.assertTrue(result["predicate_evidence"]["P_FRONTAL"])
        self.assertEqual(result["frontal_object_ids"], ["o"])

    def test_episode_outcome_does_not_change_geometry_classification(self):
        success = record([box("o", 1, 0)])
        success["route_evidence"] = complete_route()
        success["episode_outcome"] = "GOAL"
        collision = dict(success)
        collision["episode_outcome"] = "COLLISION"
        first, second = classify_provisional(success), classify_provisional(collision)
        self.assertEqual(first["primary_family"], second["primary_family"])
        self.assertEqual(first["predicate_evidence"], second["predicate_evidence"])

    def test_at_most_one_quarter_direct_facing_intrusion_is_lateral(self):
        # Box edge is 0.125 m from the centre line: it enters the 0.175 m
        # planning radius by 0.05 m, below the 0.0875 m quarter-width limit.
        result = classify_provisional(record([box("o", 1, .225)]))
        self.assertTrue(result["predicate_evidence"]["P_LATERAL"])
        self.assertFalse(result["predicate_evidence"]["P_FRONTAL"])
        self.assertAlmostEqual(result["direct_path_intrusion_by_object_m"]["o"], .05)
        self.assertAlmostEqual(result["maximum_lateral_intrusion_m"], .0875)

    def test_more_than_one_quarter_direct_facing_intrusion_is_frontal(self):
        result = classify_provisional(record([box("o", 1, .15)]))
        self.assertTrue(result["predicate_evidence"]["P_FRONTAL"])
        self.assertFalse(result["predicate_evidence"]["P_LATERAL"])

    def test_compound_components_follow_object_world_yaw(self):
        obstacle = {"object_id": "l", "pose": {"x_m": 1, "y_m": 2, "yaw_rad": 1.57079632679}, "dimensions_m": None,
                    "components": [{"local_pose": [.5, 0, .25, 0, 0, 0], "size_xyz": [1.2, .3, .5], "type": "box"},
                                   {"local_pose": [0, .5, .25, 0, 0, 90], "size_xyz": [1.2, .3, .5], "type": "box"}]}
        first, second = obstacle_boxes(obstacle, 0)
        self.assertAlmostEqual(first["x"], 1.0, places=6)
        self.assertAlmostEqual(first["y"], 2.5, places=6)
        self.assertAlmostEqual(abs(wrap(second["yaw"] - first["yaw"])), 1.57079632679, places=6)

    def test_compound_concavities_are_not_filled_by_a_bounding_box(self):
        root = Path(__file__).resolve().parents[3]
        library = load_yaml(root / "real_test/obstacle_library.yaml")["obstacles"]
        scenarios = load_yaml(root / "real_test/scenarios/scenarios.yaml")["scenarios"]
        probes = {
            "l_shape": {"empty": (.5, .5), "arms": [(0.5, 0.0), (0.0, .5)]},
            "v_shape": {"empty": (.5, 0.0), "arms": [(0.5, .5), (0.5, -.5)]},
        }
        for shape, expected in probes.items():
            source = next(item for item in scenarios if item["obstacles"][0]["library_key"] == shape)
            obstacle = candidate_record(source, library, {"scenarios": "s", "obstacles": "o"})["obstacles"][0]
            obstacle["pose"] = {"x_m": 0.0, "y_m": 0.0, "yaw_rad": 0.0}
            boxes = obstacle_boxes(obstacle, 0.0)
            self.assertFalse(any(point_in_box(expected["empty"], item) for item in boxes), shape)
            for arm_point in expected["arms"]:
                self.assertTrue(any(point_in_box(arm_point, item) for item in boxes), (shape, arm_point))

    def test_multi_or_narrow_needs_connectivity_evidence(self):
        result = classify_provisional(record([box("a", 1, 1), box("b", 1, -1)]))
        self.assertEqual(result["primary_family"], "UNKNOWN")
        self.assertEqual(result["status"], "UNRESOLVED_CONNECTIVITY_OR_ROUTE_AFFECT")

    def test_corridor_inside_and_outside_approved_narrow_bounds(self):
        obstacles = [box("a", 1, 1), box("b", 1, -1)]
        corridor = {"corridor_id": "c", "route_segment_id": "r", "boundary_obstacle_ids": ["a", "b"],
                    "minimum_free_width_m": .75, "traversable": True}
        inside = record(obstacles)
        inside["route_evidence"] = complete_route([corridor])
        inside_result = classify_provisional(inside)
        self.assertTrue(inside_result["predicate_evidence"]["P_NARROW"])
        self.assertEqual(inside_result["primary_family"], "NARROW_PASSAGE")

        corridor["minimum_free_width_m"] = .7499
        too_tight = record(obstacles)
        too_tight["route_evidence"] = complete_route([corridor])
        too_tight_result = classify_provisional(too_tight)
        self.assertFalse(too_tight_result["predicate_evidence"]["P_NARROW"])
        self.assertEqual(too_tight_result["route_evidence"]["corridor_results"][0]["width_state"], "TOO_TIGHT")

        corridor["minimum_free_width_m"] = 1.1501
        outside = record(obstacles)
        outside["route_evidence"] = complete_route([corridor])
        outside_result = classify_provisional(outside)
        self.assertFalse(outside_result["predicate_evidence"]["P_NARROW"])
        self.assertEqual(outside_result["route_evidence"]["corridor_results"][0]["width_state"], "WIDE")

    def test_frontal_obstacle_in_narrow_corridor_is_mixed(self):
        obstacles = [box("front", 1, 0), box("side", 1, 1)]
        scenario = record(obstacles)
        scenario["route_evidence"] = complete_route([{
            "corridor_id": "c", "route_segment_id": "r", "boundary_obstacle_ids": ["front", "side"],
            "minimum_free_width_m": .8, "traversable": True,
        }])
        result = classify_provisional(scenario)
        self.assertTrue(result["predicate_evidence"]["P_FRONTAL"])
        self.assertTrue(result["predicate_evidence"]["P_NARROW"])
        self.assertEqual(result["primary_family"], "MIXED")

    def test_multi_requires_distinct_disjoint_route_interactions(self):
        obstacles = [box("a", .5, 1), box("b", 1.5, -1)]
        scenario = record(obstacles)
        scenario["route_evidence"] = complete_route(interactions=[
            {"obstacle_id": "a", "route_interval": [.1, .2]},
            {"obstacle_id": "b", "route_interval": [.6, .7]},
        ])
        result = classify_provisional(scenario)
        self.assertTrue(result["predicate_evidence"]["P_MULTI"])
        self.assertEqual(result["primary_family"], "MULTI_OBSTACLE_ROUTE")

    def test_two_irrelevant_obstacles_are_not_multi_when_route_evidence_is_complete(self):
        scenario = record([box("a", 1, 1), box("b", 1, -1)])
        scenario["route_evidence"] = complete_route()
        result = classify_provisional(scenario)
        self.assertFalse(result["predicate_evidence"]["P_MULTI"])
        self.assertEqual(result["primary_family"], "OPEN_GOAL_APPROACH")


if __name__ == "__main__":
    unittest.main()
