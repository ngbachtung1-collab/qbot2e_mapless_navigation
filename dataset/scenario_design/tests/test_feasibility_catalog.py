#!/usr/bin/env python3
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from feasibility_catalog import build_catalog, evaluate_record


def record(identifier: str = "S1"):
    return {
        "scenario_instance_id": identifier,
        "configuration_hash": "a" * 64,
        "start": {"x": -1.0, "y": 0.0},
        "goal": {"x": 1.0, "y": 0.0},
        "obstacles": [],
    }


class FeasibilityCatalogTests(unittest.TestCase):
    def test_evidence_withholds_live_kinematic_and_policy_claims(self):
        result = evaluate_record(record(), world_half_extent_m=2.5, robot_radius_m=.175,
                                 clearance_m=.20, resolutions_m=(.05, .10))
        self.assertEqual(result["status"], "PASS_SYNTHETIC")
        self.assertEqual(result["live_gazebo_feasibility"], "NOT_EVALUATED")
        self.assertEqual(result["kinematically_executable"], "UNKNOWN_KINEMATIC")
        self.assertEqual(len(result["resolution_sensitivity"]["results"]), 2)

    def test_catalog_is_hash_bound_and_keeps_one_row_per_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            catalog = root / "candidates.jsonl"
            catalog.write_text(json.dumps(record("S1")) + "\n" + json.dumps(record("S2")) + "\n", encoding="utf-8")
            output, summary_path = root / "evidence.jsonl", root / "summary.json"
            summary = build_catalog(catalog, output, summary_path, world_half_extent_m=2.5,
                                    robot_radius_m=.175, clearance_m=.20, resolutions_m=(.10,))
            self.assertEqual(summary["scenario_count"], 2)
            self.assertEqual(len(output.read_text(encoding="utf-8").splitlines()), 2)
            self.assertEqual(summary["status"], "PASS_SYNTHETIC")
            self.assertIn("live Gazebo feasibility", summary["claims_withheld"])

    def test_duplicate_candidate_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            catalog = root / "candidates.jsonl"
            catalog.write_text(json.dumps(record()) + "\n" + json.dumps(record()) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                build_catalog(catalog, root / "out.jsonl", root / "summary.json",
                              world_half_extent_m=2.5, robot_radius_m=.175,
                              clearance_m=.20, resolutions_m=(.10,))


if __name__ == "__main__":
    unittest.main()
