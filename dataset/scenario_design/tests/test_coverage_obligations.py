#!/usr/bin/env python3
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coverage_obligations import build_coverage_obligations, write_coverage_obligations


def rule():
    return {"family_id": "FRONTAL_BLOCKAGE", "subtype_path": ["CENTERED"],
            "bin_definitions": {"intrusion_m": {"lower": .1, "upper": .2}},
            "feasibility_status": "STATIC_PREFLIGHT_PASS", "source_rule_ids": ["rule-1"],
            "approval_state": "APPROVED"}


def record(identifier, intrusion=.15, family="FRONTAL_BLOCKAGE"):
    return {"scenario_instance_id": identifier, "primary_family": family,
            "factor_values": {"intrusion_m": intrusion}}


class CoverageObligationTests(unittest.TestCase):
    def test_two_instances_in_one_cell_do_not_create_two_cells(self):
        result = build_coverage_obligations([record("a"), record("b")], [rule()], "tax-v1", denominator_approved=True)
        self.assertEqual(len(result["cells"]), 1)
        self.assertEqual(len(result["memberships"]), 2)
        self.assertEqual(len({item["cell_id"] for item in result["memberships"]}), 1)
        self.assertEqual(result["manifest"]["declared_feasible_cell_count"], 1)

    def test_unknown_family_or_missing_interval_is_unresolved(self):
        result = build_coverage_obligations([record("a", family="UNKNOWN"), record("b", intrusion=.25)],
                                            [rule()], "tax-v1", denominator_approved=True)
        self.assertEqual({item["cell_id"] for item in result["memberships"]}, {"CELL_UNRESOLVED"})
        self.assertEqual(result["manifest"]["denominator_status"], "DENOMINATOR_UNKNOWN")

    def test_unapproved_rule_cannot_create_a_cell(self):
        pending = rule(); pending["approval_state"] = "PENDING"
        result = build_coverage_obligations([record("a")], [pending], "tax-v1", denominator_approved=True)
        self.assertEqual(result["cells"], [])
        self.assertEqual(result["memberships"][0]["cell_id"], "CELL_UNRESOLVED")

    def test_writer_emits_declarations_without_observed_counts(self):
        result = build_coverage_obligations([record("a")], [rule()], "tax-v1", denominator_approved=True)
        with tempfile.TemporaryDirectory() as directory:
            paths = write_coverage_obligations(result, Path(directory))
            with Path(paths["scenario_cell_membership"]).open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["membership_status"], "DECLARED_MEMBER")
            self.assertFalse(result["manifest"]["observed_coverage_computed"])


if __name__ == "__main__":
    unittest.main()
