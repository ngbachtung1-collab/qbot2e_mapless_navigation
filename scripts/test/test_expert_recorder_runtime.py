from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expert_recorder_runtime import ExpertRecorderRuntime
from sim09_shadow_actor import Sim09ShadowActor
from tld3_networks import TLD3Actor, TwinCritic
from unified_collection_store import read_jsonl


IDENTITY = {
    "run_id": "bounded", "episode_id": 1, "step_id": 0,
    "scenario_instance_id": "CAND_x", "scenario_source_id": "S001",
    "scenario_family_id": "OPEN_GOAL_APPROACH", "configuration_hash": "a" * 64,
    "source_epoch_id": "default",
}
NO_ACTOR = {"actor_output_status": "ACTOR_NOT_AVAILABLE",
            "actor_pre_noise_proposal": None,
            "actor_missing_reason": "NO_RANGE_COMPATIBLE_CHECKPOINT"}


def event(seq, kind, key, stamp):
    return {"event_seq": seq, "event": kind, "key": key,
            "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": stamp}


class ExpertRecorderRuntimeTests(unittest.TestCase):
    def test_release_completes_one_row_and_forbids_another(self):
        with tempfile.TemporaryDirectory() as root:
            runtime = ExpertRecorderRuntime(Path(root))
            runtime.add_observation(timestamp_ns=1_000_000_000, vector=[0.0] * 22,
                                    raw_depth_frame_id="depth-1", linear_velocity_mps=0.0,
                                    angular_velocity_radps=0.0)
            runtime.apply_key_event(event(1, "KEYDOWN", "W", 10))
            self.assertTrue(runtime.open_control_tick(
                tick_start_ns=11, identity=IDENTITY, normalized_action=[1.0, 0.0],
                command_v_mps=0.5, command_omega_radps=0.0,
                actor_evidence=NO_ACTOR).accepted)
            runtime.apply_key_event(event(2, "KEYUP", "W", 12))
            consequence = runtime.add_observation(
                timestamp_ns=1_100_000_000, vector=[0.1] * 22,
                raw_depth_frame_id="depth-2", linear_velocity_mps=0.2,
                angular_velocity_radps=0.0)
            level_a, _ = runtime.close_control_tick(
                tick_end_ns=13, consequence=consequence, reward_total=0.1,
                reward_components={"authoritative": 0.1}, terminated=False,
                truncated=False, terminal_reason="NONE")
            self.assertTrue(level_a["action_interrupted"])
            self.assertAlmostEqual(level_a["measured_linear_acceleration_mps2"], 2.0)
            rejected = runtime.open_control_tick(
                tick_start_ns=14, identity={**IDENTITY, "step_id": 1},
                normalized_action=[0.0, 0.0], command_v_mps=0.0,
                command_omega_radps=0.0, actor_evidence=NO_ACTOR)
            self.assertFalse(rejected.accepted)
            self.assertEqual(len(read_jsonl(Path(root) / "level_a.jsonl")), 1)

    def test_focus_loss_and_reset_are_fail_closed(self):
        with tempfile.TemporaryDirectory() as root:
            runtime = ExpertRecorderRuntime(Path(root))
            runtime.add_observation(timestamp_ns=1, vector=[0.0] * 22,
                                    raw_depth_frame_id="depth-1", linear_velocity_mps=0.0,
                                    angular_velocity_radps=0.0)
            runtime.apply_key_event(event(1, "KEYDOWN", "A", 10))
            runtime.open_control_tick(tick_start_ns=11, identity=IDENTITY,
                                      normalized_action=[0.0, 1.0], command_v_mps=0.0,
                                      command_omega_radps=1.57, actor_evidence=NO_ACTOR)
            runtime.apply_key_event(event(2, "FOCUS_LOST", "", 12))
            with self.assertRaisesRegex(RuntimeError, "cannot reset"):
                runtime.reset_episode()

    def test_h9_shadow_proposal_attaches_after_nine_source_observations(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            actor_path = root_path / "legacy_h9.pt"
            actor, critics = TLD3Actor(hidden_dim=128), TwinCritic()
            torch.save({
                "format": "qbot2e_tld3_checkpoint_v1",
                "config": {"history_length": 9, "warmup_transitions": 1,
                           "maximum_linear_speed_mps": 0.5,
                           "maximum_angular_speed_radps": 1.0},
                "environment_steps": 2, "actor_updates": 1, "critic_updates": 1,
                "actor": actor.state_dict(), "actor_target": actor.state_dict(),
                "critics": critics.state_dict(), "critics_target": critics.state_dict(),
            }, actor_path)
            runtime = ExpertRecorderRuntime(root_path / "capture")
            for index in range(9):
                runtime.add_observation(
                    timestamp_ns=1_000_000_000 + index,
                    vector=[float(index)] * 22,
                    raw_depth_frame_id=f"depth-{index}",
                    linear_velocity_mps=0.0, angular_velocity_radps=0.0,
                )
            shadow = Sim09ShadowActor(actor_path)
            history = runtime.actor_history(shadow.history_length)
            self.assertEqual(len(history), 9)
            proposal = shadow.propose(np.asarray(history, dtype=np.float32))
            self.assertLessEqual(abs(proposal["sim09_physical_action"][1]), 1.0 + 1e-6)
            runtime.apply_key_event(event(1, "KEYDOWN", "W", 10))
            result = runtime.open_control_tick(
                tick_start_ns=11, identity=IDENTITY, normalized_action=[1.0, 0.0],
                command_v_mps=0.5, command_omega_radps=0.0,
                actor_evidence={
                    "actor_output_status": proposal["actor_output_status"],
                    "actor_pre_noise_proposal": proposal["sim09_normalized_action"],
                    "actor_checkpoint_id": proposal["actor_checkpoint_id"],
                    "actor_call_id": "synthetic-epoch:0",
                    "actor_angular_saturation": proposal["actor_angular_saturation"],
                },
            )
            self.assertTrue(result.accepted)
            consequence = runtime.add_observation(
                timestamp_ns=1_000_000_009, vector=[9.0] * 22,
                raw_depth_frame_id="depth-9", linear_velocity_mps=0.0,
                angular_velocity_radps=0.0,
            )
            level_a, _ = runtime.close_control_tick(
                tick_end_ns=12, consequence=consequence, reward_total=0.0,
                reward_components={}, terminated=False, truncated=False,
                terminal_reason="NONE",
            )
            self.assertEqual(
                level_a["actor_angular_saturation"],
                proposal["actor_angular_saturation"],
            )


if __name__ == "__main__":
    unittest.main()
