#!/usr/bin/env python3
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from family_review_catalog import build_review_catalog, review_record


def candidate(route_evidence=None):
    row = {
        "scenario_instance_id": "CAND_test",
        "configuration_hash": "a" * 64,
        "source_scenario_id": "S001",
        "start": {"x": 0.0, "y": 0.0},
        "goal": {"x": 2.0, "y": 0.0},
        "obstacles": [{
            "object_id": "O01", "pose": {"x_m": 1.0, "y_m": 1.5, "yaw_rad": 0.0},
            "dimensions_m": [0.2, 0.2, 0.5], "components": [],
        }],
    }
    if route_evidence is not None:
        row["route_evidence"] = route_evidence
    return row


class FamilyReviewCatalogTests(unittest.TestCase):
    def test_missing_route_evidence_is_exposed_not_approved(self):
        row = review_record(candidate())
        self.assertEqual(row["review_state"], "PENDING")
        self.assertIsNone(row["approved_primary_family"])
        self.assertIn("P_NARROW", row["unresolved_predicates"])
        self.assertFalse(row["outcome_used_for_classification"])

    def test_complete_empty_route_audit_can_reach_review(self):
        row = review_record(candidate({"complete": True, "corridors": [], "interactions": []}))
        self.assertEqual(row["review_state"], "READY_FOR_REVIEW")
        self.assertEqual(row["provisional_result"]["primary_family"], "OPEN_GOAL_APPROACH")
        self.assertIsNone(row["approved_primary_family"])

    def test_summary_is_hash_bound_and_does_not_claim_approval(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "catalog.jsonl"
            source.write_text(json.dumps(candidate()) + "\n", encoding="utf-8")
            summary = build_review_catalog(source, root / "review.jsonl", root / "summary.json")
            self.assertEqual(summary["approved_family_count"], 0)
            self.assertEqual(summary["status"], "REVIEW_REQUIRED")
            self.assertEqual(summary["scenario_count"], 1)


if __name__ == "__main__":
    unittest.main()
