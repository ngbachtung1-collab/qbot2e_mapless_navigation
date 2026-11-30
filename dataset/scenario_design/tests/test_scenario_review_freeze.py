#!/usr/bin/env python3
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scenario_review_freeze import approve_and_freeze


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def fixtures(root, unresolved=False):
    candidates, reviews, static, live = [], [], [], []
    for index, variant in enumerate(("BASELINE_BOX", "V_SHAPE"), 1):
        identifier = f"CAND_{index}"
        config_hash = str(index) * 64
        candidates.append({
            "scenario_instance_id": identifier, "configuration_hash": config_hash,
            "geometry_template_group": f"group-{index}",
            "obstacles": [{"geometry_variant_candidate": variant}],
        })
        reviews.append({
            "scenario_instance_id": identifier, "configuration_hash": config_hash,
            "review_state": "READY_FOR_REVIEW", "unresolved_predicates": ["P_MULTI"] if unresolved and index == 1 else [],
            "provisional_result": {
                "status": "PROVISIONAL", "primary_family": "OPEN_GOAL_APPROACH",
                "predicate_evidence": {"P_MULTI": "UNRESOLVED" if unresolved and index == 1 else False},
                "route_evidence": {"status": "COMPLETE", "corridor_results": [], "route_interaction_count": 0},
            },
        })
        static.append({"scenario_instance_id": identifier, "configuration_hash": config_hash,
                       "static_preflight": {"status": "STATIC_PREFLIGHT_PASS"}})
        live.append({"scenario_instance_id": identifier, "configuration_hash": config_hash,
                     "live_feasibility_status": "GAZEBO_CERTIFIED",
                     "live_feasibility_evidence_id": f"cert-{index}"})
    paths = []
    for name, rows in (("candidates", candidates), ("reviews", reviews), ("static", static), ("live", live)):
        path = root / f"{name}.jsonl"; write_jsonl(path, rows); paths.append(path)
    return paths


class ScenarioReviewFreezeTests(unittest.TestCase):
    def test_approved_evidence_freezes_family_and_partition_without_coverage_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = approve_and_freeze(*fixtures(root), root / "out")
            self.assertEqual(summary["status"], "S6_FROZEN")
            self.assertEqual(summary["family_counts"], {"OPEN_GOAL_APPROACH": 2})
            self.assertEqual(summary["coverage_status"], "BLOCKED_APPROVAL_FINITE_BINS")
            rows = [json.loads(line) for line in (root / "out/frozen_scenario_catalog.jsonl").read_text().splitlines()]
            self.assertEqual({row["reviewer_status"] for row in rows}, {"APPROVED"})
            self.assertEqual(next(row for row in rows if "V_SHAPE" in row["geometry_variants"])["partition"],
                             "STRUCTURAL_HOLDOUT")

    def test_unresolved_predicate_prevents_approval(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "not eligible"):
                approve_and_freeze(*fixtures(root, unresolved=True), root / "out")


if __name__ == "__main__":
    unittest.main()
