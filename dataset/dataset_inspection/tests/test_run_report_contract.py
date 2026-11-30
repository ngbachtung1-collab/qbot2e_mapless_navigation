#!/usr/bin/env python3
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_report_contract import aggregate_instance, circular_summary, feature_summary, run_capability_report, visited_extent


class RunReportContractTests(unittest.TestCase):
    def test_two_valued_feature_is_hand_verifiable(self):
        result = feature_summary([1.0, 3.0], [0.0, 2.0, 4.0], [1])
        self.assertEqual(result["histogram_counts"], [1, 1])
        self.assertEqual(result["median"], 2.0)
        self.assertEqual(result["mean"], 2.0)
        self.assertEqual(result["std"], 1.0)
        self.assertIsNone(result["autocorrelation"]["1"])

    def test_missing_and_histogram_tails_are_visible(self):
        result = feature_summary([None, -1.0, 1.0, 5.0], [0.0, 2.0], [])
        self.assertEqual(result["invalid_count"], 1)
        self.assertEqual(result["out_of_range_count"], 2)
        self.assertEqual(result["histogram_counts"], [1])

    def test_circular_mean_wraps_across_pi(self):
        result = circular_summary([math.pi - .1, -math.pi + .1], [-math.pi, 0.0, math.pi])
        self.assertAlmostEqual(abs(result["circular_mean_rad"]), math.pi)
        self.assertEqual(result["statistic_kind"], "CIRCULAR")
        self.assertNotIn("mean", result)

    def test_visited_extent_is_not_world_area(self):
        result = visited_extent([{"x": 1, "y": 2}, {"x": 3, "y": 4}],
                                {"min_x": -10, "max_x": 10, "min_y": -10, "max_y": 10})
        self.assertEqual(result["visited_extent"], {"min_x": 1.0, "max_x": 3.0, "min_y": 2.0, "max_y": 4.0})
        self.assertEqual(result["interpretation"], "VISITED_TRAJECTORY_EXTENT_NOT_WORLD_AREA")

    def test_sparse_episode_row_declares_unrecorded_layers(self):
        report = run_capability_report({"run_id": "r1", "scenario_instance_id": "s1",
                                        "terminal_outcome": "GOAL", "episode_length_steps": 12})
        self.assertEqual(report["capabilities"]["raw_depth"]["status"], "NOT_RECORDED")
        self.assertEqual(report["capabilities"]["actor_inputs"]["status"], "NOT_RECORDED")

    def test_repeated_runs_remain_one_instance(self):
        reports = [{"run_id": "r1", "scenario_instance_id": "s1", "terminal_outcome": "GOAL"},
                   {"run_id": "r2", "scenario_instance_id": "s1", "terminal_outcome": "COLLISION"}]
        result = aggregate_instance(reports)
        self.assertEqual(result["run_count"], 2)
        self.assertEqual(result["independent_scenario_instance_count"], 1)
        self.assertEqual(result["outcome_counts"], {"COLLISION": 1, "GOAL": 1})


if __name__ == "__main__":
    unittest.main()
