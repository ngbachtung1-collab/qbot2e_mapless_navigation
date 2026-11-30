#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_binding_gate import live_binding_status, validate_live_bindings


def bundle(**overrides):
    value = {name: {"status": "VERIFIED", "evidence_id": f"evidence-{name}"} for name in (
        "scenario_generation", "gazebo_teleop_safety", "collection_storage",
        "history_experiment_execution", "inspection_source_binding",
    )}
    value["requested_actions"] = []
    value.update(overrides)
    return value


class LiveBindingGateTests(unittest.TestCase):
    def test_complete_bindings_do_not_grant_execution_authority(self):
        result = live_binding_status(bundle())
        self.assertEqual(result["status"], "LIVE_BINDINGS_COMPLETE")
        self.assertFalse(result["execution_authorized"])

    def test_missing_or_unverified_binding_blocks(self):
        candidate = bundle()
        candidate.pop("collection_storage")
        candidate["gazebo_teleop_safety"] = {"status": "UNRESOLVED", "evidence_id": ""}
        codes = {item.code for item in validate_live_bindings(candidate)}
        self.assertIn("MISSING_LIVE_BINDING", codes)
        self.assertIn("LIVE_BINDING_NOT_VERIFIED", codes)
        self.assertIn("LIVE_BINDING_EVIDENCE_ID_MISSING", codes)

    def test_execution_request_remains_rejected(self):
        result = live_binding_status(bundle(requested_actions=["simulator_run", "training_experiment"]))
        self.assertEqual(result["status"], "LIVE_BINDINGS_INCOMPLETE")
        self.assertIn("EXECUTION_AUTHORITY_NOT_GRANTED", result["violations"])


if __name__ == "__main__":
    unittest.main()
