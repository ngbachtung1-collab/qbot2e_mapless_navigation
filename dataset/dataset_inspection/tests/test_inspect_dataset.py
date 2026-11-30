#!/usr/bin/env python3
import csv
import tempfile
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspect_dataset import classify_runs, inventory, outcome_estimands


class InventoryTests(unittest.TestCase):
    def test_inventory_counts_and_declares_missing_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trials.csv"
            fields = ["run_id", "instance", "scenario_id", "terminal_reason", "checkpoint_id", "scenario_manifest_checksum"]
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow(dict(zip(fields, ["r1", "baseline", "S001", "success", "c1", "m1"])))
                writer.writerow(dict(zip(fields, ["r2", "large", "S001", "collision", "c1", "m1"])))
            result = inventory(path)
        self.assertEqual(result["run_count"], 2)
        self.assertEqual(result["terminal_outcomes"], {"collision": 1, "success": 1})
        self.assertIn("raw_depth_frame_refs", result["not_recorded"])
        self.assertIn("No family is derived from terminal outcome.", result["interpretation_limits"])

    def test_candidate_join_is_deterministic_and_outcome_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trials = root / "trials.csv"
            catalog = root / "catalog.jsonl"
            fields = ["run_id", "instance", "scenario_id", "terminal_reason", "checkpoint_id", "scenario_manifest_checksum"]
            with trials.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow(dict(zip(fields, ["r-goal", "b", "S001", "success", "c", "m"])))
                writer.writerow(dict(zip(fields, ["r-hit", "b", "S001", "collision", "c", "m"])))
            catalog.write_text('{"source_scenario_id":"S001","scenario_instance_id":"CAND_1","configuration_hash":"h1","primary_family":"UNKNOWN","family_reason":"REQUIRES_APPROVAL"}\n')
            joined = classify_runs(trials, catalog)
        self.assertEqual([row["scenario_instance_id"] for row in joined], ["CAND_1", "CAND_1"])
        self.assertTrue(all(row["family_id"] == "UNKNOWN" for row in joined))

    def test_outcomes_keep_unobservable_estimands_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trials.csv"
            fields = ["run_id", "instance", "scenario_id", "terminal_reason", "checkpoint_id", "scenario_manifest_checksum"]
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow(dict(zip(fields, ["r1", "baseline", "S001", "success", "c1", "m1"])))
                writer.writerow(dict(zip(fields, ["r2", "baseline", "S002", "collision", "c1", "m1"])))
            result = outcome_estimands(path)
        self.assertEqual(result["O1_episode_outcomes"]["status"], "PASS_SYNTHETIC")
        self.assertEqual(result["O2_transition_outcomes"]["status"], "NOT_OBSERVABLE")
        self.assertEqual(result["O4_sampled_minibatches"]["status"], "NOT_OBSERVABLE")


if __name__ == "__main__":
    unittest.main()
