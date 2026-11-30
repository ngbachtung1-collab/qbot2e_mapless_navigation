#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coverage_contract import behavior_coverage, scenario_coverage


class CoverageContractTests(unittest.TestCase):
    def test_two_instances_in_one_cell_count_one_distinct_cell(self):
        rows = [
            {"scenario_instance_id": "s1", "cell_id": "c1", "membership_status": "MATCHED"},
            {"scenario_instance_id": "s2", "cell_id": "c1", "membership_status": "MATCHED"},
        ]
        result = scenario_coverage(rows, {"c1", "c2"})
        self.assertEqual(result["observed_instance_cell_pairs"], 2)
        self.assertEqual(result["observed_distinct_cells"], 1)
        self.assertEqual(result["saturation"], 0.5)

    def test_unknown_denominator_withholds_saturation(self):
        result = scenario_coverage([], None)
        self.assertEqual(result["denominator_status"], "DENOMINATOR_UNKNOWN")
        self.assertIsNone(result["saturation"])

    def test_only_reviewed_behaviors_count(self):
        rows = [
            {"behavior_signature": "TURN_LEFT", "review_status": "ACCEPTED"},
            {"behavior_signature": "TURN_RIGHT", "review_status": "PROPOSED"},
            {"behavior_signature": "TURN_LEFT", "review_status": "ACCEPTED"},
        ]
        result = behavior_coverage(rows)
        self.assertEqual(result["confirmed_behavior_signatures"], ["TURN_LEFT"])
        self.assertFalse(result["sufficiency_claim"])


if __name__ == "__main__":
    unittest.main()
