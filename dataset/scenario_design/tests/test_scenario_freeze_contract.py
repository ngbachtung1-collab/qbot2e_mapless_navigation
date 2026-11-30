#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scenario_freeze_contract import freeze_status, validate_frozen_scenario


def record(**overrides):
    value = {
        "scenario_instance_id": "S4_001", "configuration_hash": "a" * 64,
        "primary_family": "FRONTAL", "geometry_template_group": "template-a",
        "partition": "TRAIN_POOL", "live_feasibility_status": "GAZEBO_CERTIFIED",
        "live_feasibility_evidence_id": "feasibility-1", "reviewer_decision_id": "review-1",
        "reviewer_status": "APPROVED",
    }
    value.update(overrides)
    return value


class ScenarioFreezeContractTests(unittest.TestCase):
    def test_source_backed_review_is_static_eligible_without_mutation(self):
        result = freeze_status([record()])
        self.assertEqual(result["status"], "FROZEN_MANIFEST_ELIGIBLE")
        self.assertFalse(result["records_mutated"])

    def test_candidate_catalog_state_cannot_be_frozen(self):
        codes = {item.code for item in validate_frozen_scenario(record(
            primary_family="UNKNOWN", partition="UNASSIGNED_REQUIRES_APPROVAL", live_feasibility_status="NOT_EVALUATED"
        ))}
        self.assertIn("PRIMARY_FAMILY_UNRESOLVED", codes)
        self.assertIn("PARTITION_NOT_FROZEN", codes)
        self.assertIn("LIVE_FEASIBILITY_NOT_CERTIFIED", codes)

    def test_reviewer_and_live_evidence_are_required(self):
        codes = {item.code for item in validate_frozen_scenario(record(
            live_feasibility_evidence_id="", reviewer_decision_id="", reviewer_status="PENDING"
        ))}
        self.assertIn("UNBOUND_FREEZE_FIELD", codes)
        self.assertIn("REVIEW_NOT_APPROVED", codes)

    def test_duplicate_ids_block_manifest(self):
        result = freeze_status([record(), record()])
        self.assertEqual(result["status"], "FROZEN_MANIFEST_BLOCKED")
        self.assertIn("DUPLICATE_SCENARIO_ID", result["violations"])


if __name__ == "__main__":
    unittest.main()
