from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expert_transition_core import ExpertTransitionCore, ExpertTransitionError
from unified_collection_store import UnifiedCollectionStore, read_jsonl


IDENTITY = {
    "run_id": "expert-pilot", "episode_id": 1, "step_id": 0,
    "scenario_instance_id": "CAND_x", "scenario_source_id": "S001",
    "scenario_family_id": "OPEN_GOAL_APPROACH", "configuration_hash": "a" * 64,
    "source_epoch_id": "default",
}
NO_ACTOR = {"actor_output_status": "ACTOR_NOT_AVAILABLE",
            "actor_pre_noise_proposal": None, "actor_missing_reason": "NO_COMPATIBLE_CHECKPOINT"}


def event(seq, kind, key, stamp):
    return {"event_seq": seq, "event": kind, "key": key,
            "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": stamp}


class ExpertTransitionCoreTest(unittest.TestCase):
    def test_no_action_opens_before_press_or_after_release(self):
        core = ExpertTransitionCore()
        core.add_observation(timestamp_ns=10, vector=[0.0] * 22, raw_depth_frame_id="depth-10")
        self.assertFalse(core.open_action(tick_start_ns=100, identity=IDENTITY,
                         normalized_action=[1.0, 0.0], command_v_mps=0.2,
                         command_omega_radps=0.0, actor_evidence=NO_ACTOR).accepted)
        core.apply_key_event(event(1, "KEYDOWN", "W", 101))
        core.apply_key_event(event(2, "KEYUP", "W", 102))
        result = core.open_action(tick_start_ns=103, identity=IDENTITY,
                                  normalized_action=[1.0, 0.0], command_v_mps=0.2,
                                  command_omega_radps=0.0, actor_evidence=NO_ACTOR)
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "NO_HELD_MOVEMENT_KEY")

    def test_release_closes_eligibility_but_not_pending_consequence(self):
        core = ExpertTransitionCore(maximum_history_length=3)
        first = core.add_observation(timestamp_ns=10, vector=[1.0] * 22, raw_depth_frame_id="depth-10")
        core.apply_key_event(event(1, "KEYDOWN", "W", 100))
        opened = core.open_action(tick_start_ns=101, identity=IDENTITY,
                                  normalized_action=[1.0, 0.0], command_v_mps=0.2,
                                  command_omega_radps=0.0, actor_evidence=NO_ACTOR)
        self.assertTrue(opened.accepted)
        core.apply_key_event(event(2, "KEYUP", "W", 102))
        consequence = core.add_observation(timestamp_ns=11, vector=[2.0] * 22,
                                           raw_depth_frame_id="depth-11")
        row = core.close_action(tick_end_ns=103, consequence=consequence,
                                measured_v_mps=0.1, measured_omega_radps=0.0,
                                reward_total=0.5, reward_components=None,
                                terminated=False, truncated=False, terminal_reason="NONE")
        self.assertEqual(row["observation_t"], list(first.vector))
        self.assertEqual(row["observation_tp1"], list(consequence.vector))
        self.assertTrue(row["action_interrupted"])
        self.assertEqual(row["interrupting_key_event_id"], "teleop-event:2")
        self.assertEqual(row["history_source_ref"]["history_t_observation_stamps_ns"], [10])
        self.assertEqual(row["history_source_ref"]["history_tp1_observation_stamps_ns"], [10, 11])
        self.assertFalse(core.open_action(tick_start_ns=104, identity={**IDENTITY, "step_id": 1},
                         normalized_action=[0.0, 0.0], command_v_mps=0.0,
                         command_omega_radps=0.0, actor_evidence=NO_ACTOR).accepted)

    def test_focus_loss_marks_pending_action_interrupted(self):
        core = ExpertTransitionCore()
        core.add_observation(timestamp_ns=10, vector=[0.0] * 22, raw_depth_frame_id="depth-10")
        core.apply_key_event(event(1, "KEYDOWN", "A", 100))
        self.assertTrue(core.open_action(tick_start_ns=101, identity=IDENTITY,
                        normalized_action=[0.0, 1.0], command_v_mps=0.0,
                        command_omega_radps=0.5, actor_evidence=NO_ACTOR).accepted)
        core.apply_key_event(event(2, "FOCUS_LOST", "", 102))
        following = core.add_observation(timestamp_ns=11, vector=[0.1] * 22, raw_depth_frame_id="depth-11")
        row = core.close_action(tick_end_ns=103, consequence=following,
                                measured_v_mps=0.0, measured_omega_radps=0.2,
                                reward_total=-0.1, reward_components={},
                                terminated=False, truncated=False, terminal_reason="NONE")
        self.assertEqual(row["interrupt_reason"], "FOCUS_LOST_DISARMED")

    def test_shadow_actor_evidence_is_source_bound(self):
        core = ExpertTransitionCore()
        core.add_observation(timestamp_ns=10, vector=[0.0] * 22, raw_depth_frame_id="depth-10")
        core.apply_key_event(event(1, "KEYDOWN", "D", 100))
        with self.assertRaisesRegex(ExpertTransitionError, "checkpoint and call"):
            core.open_action(tick_start_ns=101, identity=IDENTITY,
                             normalized_action=[0.0, -1.0], command_v_mps=0.0,
                             command_omega_radps=-0.5, actor_evidence={
                                 "actor_output_status": "SHADOW_FROZEN_ACTOR",
                                 "actor_pre_noise_proposal": [0.1, -0.2],
                             })

    def test_cannot_skip_first_consequence_observation(self):
        core = ExpertTransitionCore()
        core.add_observation(timestamp_ns=10, vector=[0.0] * 22, raw_depth_frame_id="depth-10")
        core.apply_key_event(event(1, "KEYDOWN", "W", 100))
        self.assertTrue(core.open_action(tick_start_ns=101, identity=IDENTITY,
                        normalized_action=[1.0, 0.0], command_v_mps=0.2,
                        command_omega_radps=0.0, actor_evidence=NO_ACTOR).accepted)
        core.add_observation(timestamp_ns=11, vector=[0.1] * 22, raw_depth_frame_id="depth-11")
        with self.assertRaisesRegex(ExpertTransitionError, "first following"):
            core.add_observation(timestamp_ns=12, vector=[0.2] * 22, raw_depth_frame_id="depth-12")

    def test_key_release_flow_round_trips_through_level_a_and_b(self):
        core = ExpertTransitionCore()
        core.add_observation(timestamp_ns=10, vector=[0.0] * 22, raw_depth_frame_id="depth-10")
        core.apply_key_event(event(1, "KEYDOWN", "W", 100))
        self.assertTrue(core.open_action(tick_start_ns=101, identity=IDENTITY,
                        normalized_action=[1.0, 0.0], command_v_mps=0.2,
                        command_omega_radps=0.0, actor_evidence=NO_ACTOR).accepted)
        core.apply_key_event(event(2, "KEYUP", "W", 102))
        consequence = core.add_observation(timestamp_ns=11, vector=[0.1] * 22,
                                           raw_depth_frame_id="depth-11")
        row = core.close_action(tick_end_ns=103, consequence=consequence,
                                measured_v_mps=0.1, measured_omega_radps=0.0,
                                reward_total=0.2, reward_components={},
                                terminated=False, truncated=False, terminal_reason="NONE")
        with tempfile.TemporaryDirectory() as directory:
            level_a, level_b = UnifiedCollectionStore(Path(directory)).append(row)
            self.assertEqual(level_b["history_reconstruction_status"], "SOURCE_TRUE")
            self.assertTrue(level_a["action_interrupted"])
            self.assertEqual(len(read_jsonl(Path(directory) / "level_a.jsonl")), 1)
            rejected = core.open_action(tick_start_ns=104, identity={**IDENTITY, "step_id": 1},
                                        normalized_action=[0.0, 0.0], command_v_mps=0.0,
                                        command_omega_radps=0.0, actor_evidence=NO_ACTOR)
            self.assertFalse(rejected.accepted)
            self.assertEqual(len(read_jsonl(Path(directory) / "level_a.jsonl")), 1)


if __name__ == "__main__":
    unittest.main()
