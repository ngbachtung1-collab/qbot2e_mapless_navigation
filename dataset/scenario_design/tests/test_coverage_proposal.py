#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coverage_proposal import build_proposal


class CoverageProposalTests(unittest.TestCase):
    def test_frozen_catalog_yields_a_complete_review_only_grid(self):
        root = Path(__file__).resolve().parents[3]
        proposal = build_proposal(root / "dataset/scenario_design/results/reviewed/frozen_scenario_catalog.jsonl")
        self.assertEqual(proposal["status"], "PROPOSED_NOT_APPROVED")
        self.assertEqual(proposal["scenario_count"], 100)
        self.assertEqual(len(proposal["assignments"]), 100)
        self.assertEqual(proposal["out_of_range_scenario_ids"], [])
        self.assertEqual(sum(proposal["proposed_cell_counts"].values()), 100)
        self.assertIn("coverage obligations", proposal["not_approved"])


if __name__ == "__main__":
    unittest.main()
