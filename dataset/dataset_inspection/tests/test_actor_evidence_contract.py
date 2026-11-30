#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from actor_evidence_contract import validate_actor_evidence


def base(status="LIVE_ACTOR_PRE_NOISE"):
    return {
        "actor_call_id": "a1", "run_id": "r1", "episode_id": "e1",
        "scenario_instance_id": "s1", "step_id": 1, "actor_output_status": status,
        "executed_action_normalized": [0.4, 0.2], "actor_action_normalized": [0.5, 0.0],
        "actor_history_hash": "h", "actor_checkpoint_id": "c", "model_history_length": 9,
        "observation_schema_version": "v1", "collection_phase": "AUTONOMOUS_EXPLORATION",
    }


class ActorEvidenceContractTests(unittest.TestCase):
    def test_live_proposal_and_noisy_executed_action_remain_distinct(self):
        self.assertEqual(validate_actor_evidence(base()), [])

    def test_shadow_actor_requires_checkpoint_and_history(self):
        candidate = base("SHADOW_FROZEN_ACTOR")
        candidate["actor_checkpoint_id"] = None
        codes = {item.code for item in validate_actor_evidence(candidate)}
        self.assertIn("MISSING_ACTOR_PROVENANCE", codes)

    def test_unavailable_actor_requires_reason_and_null_action(self):
        candidate = base("ACTOR_NOT_AVAILABLE")
        candidate["actor_action_normalized"] = None
        candidate["missing_reason"] = "NO_CHECKPOINT"
        self.assertEqual(validate_actor_evidence(candidate), [])

    def test_unavailable_actor_cannot_fabricate_action(self):
        candidate = base("ACTOR_NOT_AVAILABLE")
        candidate["missing_reason"] = "NO_CHECKPOINT"
        codes = {item.code for item in validate_actor_evidence(candidate)}
        self.assertIn("FABRICATED_MISSING_ACTOR_ACTION", codes)

    def test_expert_release_forbids_attached_actor_row(self):
        candidate = base("SHADOW_FROZEN_ACTOR")
        candidate.update({"collection_phase": "EXPERT_KEYBOARD", "keyboard_pressed": False})
        codes = {item.code for item in validate_actor_evidence(candidate)}
        self.assertIn("EXPERT_ACTOR_ROW_WITHOUT_HELD_KEY", codes)


if __name__ == "__main__":
    unittest.main()
