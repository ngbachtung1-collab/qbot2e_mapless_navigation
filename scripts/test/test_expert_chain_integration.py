import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expert_episode_contract import ExpertEpisodeContract
from expert_recorder_runtime import ExpertRecorderRuntime
from expert_tick_contract import (encode_accepted_tick, encode_closed_tick,
                                  parse_accepted_tick, parse_closed_tick)
from sim09_expert_tick_authority import Sim09ExpertAuthorityConfig, Sim09ExpertTickAuthority
from tld3_training_core import RewardConfig


class ExpertChainIntegrationTests(unittest.TestCase):
    def test_terminal_chain_preserves_one_causal_transition_before_episode_end(self):
        identity = {
            "run_id": "EXPERT:request:1", "episode_id": 1, "source_epoch_id": "reset-1",
            "scenario_instance_id": "CAND_1", "scenario_source_id": "S001",
            "scenario_family_id": "OPEN_GOAL_APPROACH", "configuration_hash": "a" * 64,
        }
        episodes = ExpertEpisodeContract()
        episodes.apply({"event": "EPISODE_START", "event_seq": 1, **identity}, pending_action=False)
        authority = Sim09ExpertTickAuthority(Sim09ExpertAuthorityConfig(
            goal_threshold_m=0.15, maximum_episode_steps=20, reward_config=RewardConfig(),
            step_penalty=0.0, reward_scale=1.0, depth_near_range_m=0.15,
            depth_far_range_m=6.0, static_collision_distance_m=0.15,
            static_safe_distance_m=0.85, static_proximity_max_penalty=0.0))
        with tempfile.TemporaryDirectory() as temporary:
            runtime = ExpertRecorderRuntime(Path(temporary))
            runtime.apply_key_event({"event_seq": 1, "event": "KEYDOWN", "key": "W",
                                     "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": 10})
            runtime.add_observation(timestamp_ns=100, vector=[0.0] * 22, raw_depth_frame_id="depth-100",
                                    linear_velocity_mps=0.0, angular_velocity_radps=0.0,
                                    goal_distance_m=0.25, nearest_depth_normalized=1.0)
            opened = runtime.open_control_tick(
                tick_start_ns=11, identity={**identity, "step_id": 0},
                normalized_action=[0.2, 0.0], command_v_mps=0.1, command_omega_radps=0.0,
                actor_evidence={"actor_output_status": "ACTOR_NOT_AVAILABLE",
                                "actor_pre_noise_proposal": None,
                                "actor_missing_reason": "NO_HISTORY"})
            self.assertTrue(opened.accepted)
            tick = parse_accepted_tick(encode_accepted_tick(
                identity={**identity, "step_id": 0}, tick_start_ns=11,
                observation_source_stamp_ns=100, goal_distance_m=0.25,
                nearest_depth_normalized=1.0))
            authority.accept_tick(tick)
            successor = runtime.add_observation(
                timestamp_ns=200, vector=[0.0] * 22, raw_depth_frame_id="depth-200",
                linear_velocity_mps=0.1, angular_velocity_radps=0.0,
                goal_distance_m=0.1, nearest_depth_normalized=1.0)
            result = authority.evaluate_successor(
                observation_source_stamp_ns=200, goal_distance_m=0.1,
                nearest_depth_normalized=1.0, collision=False)
            row, _ = runtime.close_control_tick(
                tick_end_ns=20, consequence=successor, reward_total=float(result["reward_total"]),
                reward_components=result["reward_components"], terminated=bool(result["terminated"]),
                truncated=bool(result["truncated"]), terminal_reason=str(result["terminal_reason"]))
            closed = parse_closed_tick(encode_closed_tick(row=row))
            self.assertEqual((closed["terminal_reason"], closed["terminated"]), ("GOAL", True))
            self.assertFalse(runtime.has_pending_action)
            episodes.apply({"event": "EPISODE_END", "event_seq": 2, **identity}, pending_action=False)
            self.assertIsNone(episodes.active)
