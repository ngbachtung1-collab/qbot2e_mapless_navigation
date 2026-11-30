#!/usr/bin/env python3
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_feasibility_catalog import build_live_feasibility_catalog, verify_live_candidate


def candidate(identifier="CAND_test"):
    return {"scenario_instance_id": identifier, "configuration_hash": "a" * 64}


class LiveFeasibilityCatalogTests(unittest.TestCase):
    @patch("live_feasibility_catalog.verify_gazebo_evidence", return_value={"status": "PASS_REAL", "issues": []})
    def test_verified_certificate_is_hash_bound_and_does_not_claim_navigation(self, verify):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = root / "CAND_test"
            scene.mkdir()
            evidence_path = scene / "gazebo_smoke_evidence.json"
            evidence_path.write_text(json.dumps({"gazebo_version": "8.11.0", "schema_version": "v2",
                                                 "reset_checks": [{}, {}]}), encoding="utf-8")
            manifest = {**candidate(), "status": "GAZEBO_CERTIFIED",
                        "gazebo_evidence_path": str(evidence_path)}
            (scene / "materialization_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            row = verify_live_candidate(candidate(), root)
            self.assertEqual(row["live_feasibility_status"], "GAZEBO_CERTIFIED")
            self.assertEqual(row["reset_check_count"], 2)
            self.assertIn("navigation success", row["claims_withheld"])
            self.assertTrue(row["live_feasibility_evidence_id"].startswith("GZCERT_"))

    def test_missing_certificate_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            row = verify_live_candidate(candidate(), Path(directory))
            self.assertEqual(row["live_feasibility_status"], "LIVE_FEASIBILITY_FAILED")
            self.assertIn("MATERIALIZATION_MANIFEST_MISSING", row["issues"])

    @patch("live_feasibility_catalog.verify_gazebo_evidence", return_value={"status": "PASS_REAL", "issues": []})
    def test_catalog_summary_requires_every_candidate_to_pass(self, verify):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "catalog.jsonl"
            source.write_text(json.dumps(candidate()) + "\n", encoding="utf-8")
            scene = root / "generated" / "CAND_test"
            scene.mkdir(parents=True)
            evidence = scene / "evidence.json"
            evidence.write_text("{}", encoding="utf-8")
            (scene / "materialization_manifest.json").write_text(json.dumps({
                **candidate(), "status": "GAZEBO_CERTIFIED", "gazebo_evidence_path": str(evidence),
            }), encoding="utf-8")
            summary = build_live_feasibility_catalog(
                source, root / "generated", root / "live.jsonl", root / "summary.json")
            self.assertEqual(summary["status"], "PASS_REAL")
            self.assertEqual(summary["status_counts"], {"GAZEBO_CERTIFIED": 1})
            self.assertFalse(summary["gazebo_started"])


if __name__ == "__main__":
    unittest.main()
