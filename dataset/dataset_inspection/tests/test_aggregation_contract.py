#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aggregation_contract import aggregate_binary_runs


class AggregationContractTests(unittest.TestCase):
    def test_required_two_run_fixture_separates_estimands(self):
        result = aggregate_binary_runs([
            {"scenario_instance_id": "i1", "hits": 900, "samples": 1000},
            {"scenario_instance_id": "i2", "hits": 0, "samples": 100},
        ])
        self.assertAlmostEqual(result["pooled_sample_weighted"], 900 / 1100)
        self.assertAlmostEqual(result["equal_run_proposed"], 0.45)
        self.assertAlmostEqual(result["equal_instance_proposed"], 0.45)
        self.assertEqual(result["policy_status"], "PROPOSED_AWAITING_USER_APPROVAL")

    def test_nested_runs_are_averaged_before_equal_instance_view(self):
        result = aggregate_binary_runs([
            {"scenario_instance_id": "i1", "hits": 9, "samples": 10},
            {"scenario_instance_id": "i1", "hits": 9, "samples": 10},
            {"scenario_instance_id": "i2", "hits": 0, "samples": 10},
        ])
        self.assertAlmostEqual(result["equal_run_proposed"], 0.6)
        self.assertAlmostEqual(result["equal_instance_proposed"], 0.45)

    def test_invalid_counts_are_rejected(self):
        with self.assertRaises(ValueError):
            aggregate_binary_runs([{"scenario_instance_id": "i", "hits": 2, "samples": 1}])


if __name__ == "__main__":
    unittest.main()
