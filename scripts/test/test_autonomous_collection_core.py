from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.autonomous_collection import encode_action, parse_action
from core.expert_collection import ExpertTransitionCore


IDENTITY = {
    "run_id": "FREE_EXPLORE:r:1", "episode_id": 1, "step_id": 0,
    "scenario_instance_id": "CAND_x", "scenario_source_id": "S001",
    "scenario_family_id": "OPEN_GOAL_APPROACH", "configuration_hash": "a" * 64,
    "source_epoch_id": "epoch",
}


class AutonomousCollectionCoreTest(unittest.TestCase):
    def test_random_action_contract_round_trip(self):
        payload = encode_action(
            sequence=1, request_sequence=1, tick_start_ns=100,
            observation_source_stamp_ns=10,
            normalized_action=[0.4, -0.2], command_v_mps=0.2,
            command_omega_radps=-0.314, seed=7, draw_index=0)
        self.assertEqual(parse_action(payload)["mechanism"],
                         "REPRODUCIBLE_RANDOM_EXPLORATION")

    def test_autonomous_step_needs_no_keyboard_and_is_labeled(self):
        core = ExpertTransitionCore(collection_phase="AUTONOMOUS_EXPLORATION")
        core.add_observation(timestamp_ns=10, vector=[0.0] * 22,
                             raw_depth_frame_id="depth-10")
        opened = core.open_action(
            tick_start_ns=100, identity=IDENTITY,
            normalized_action=[0.4, -0.2], command_v_mps=0.2,
            command_omega_radps=-0.314,
            action_source_evidence={
                "schema_version": "reproducible-random-action-source-1.0",
                "mechanism": "REPRODUCIBLE_RANDOM_EXPLORATION",
                "seed": 7, "draw_index": 0, "action_sequence": 1,
                "request_sequence": 1, "observation_source_stamp_ns": 10,
            },
            actor_evidence={"actor_output_status": "ACTOR_NOT_AVAILABLE",
                            "actor_pre_noise_proposal": None,
                            "actor_missing_reason": "NO_HISTORY"})
        self.assertTrue(opened.accepted)
        consequence = core.add_observation(
            timestamp_ns=11, vector=[0.1] * 22, raw_depth_frame_id="depth-11")
        row = core.close_action(
            tick_end_ns=101, consequence=consequence,
            measured_v_mps=0.1, measured_omega_radps=-0.1,
            reward_total=0.2, reward_components={}, terminated=False,
            truncated=False, terminal_reason="NONE")
        self.assertEqual(row["collection_phase"], "AUTONOMOUS_EXPLORATION")
        self.assertEqual(row["command_source"], "REPRODUCIBLE_RANDOM_EXPLORATION")
        self.assertFalse(row["keyboard_pressed"])
        self.assertIsNone(row["key_event_id"])
        self.assertEqual(row["action_source_evidence"]["seed"], 7)
        self.assertEqual(row["action_source_evidence"]["draw_index"], 0)


if __name__ == "__main__":
    unittest.main()
