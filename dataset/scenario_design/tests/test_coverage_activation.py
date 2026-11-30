#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coverage_activation import activate


class CoverageActivationTests(unittest.TestCase):
    def test_approved_proposal_creates_complete_s7_s8_handoff(self):
        root = Path(__file__).resolve().parents[3]
        with self.subTest("activation"):
            import tempfile
            with tempfile.TemporaryDirectory() as directory:
                result = activate(
                    root / "dataset/scenario_design/results/reviewed/frozen_scenario_catalog.jsonl",
                    root / "dataset/scenario_design/results/reviewed/coverage_proposal.json",
                    root / "dataset/scenario_design/results/live_feasibility.jsonl",
                    root / "dataset/scenario_design/generated/materialization_index.json",
                    root / "dataset/scenario_design/obstacle_variants.yaml",
                    Path(directory),
                )
        self.assertEqual(result["status"], "S7_S8_READY")
        self.assertEqual(result["declared_feasible_cell_count"], 9)
        self.assertEqual(result["membership_count"], 100)
        self.assertIn("scenario_manifest", result["handoff_paths"])


if __name__ == "__main__":
    unittest.main()
