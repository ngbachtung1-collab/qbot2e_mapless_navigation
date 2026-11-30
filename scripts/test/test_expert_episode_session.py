import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from episode_handler_runtime import EpisodeHandler, ObservationEvidence
from expert_episode_session import ExpertEpisodeSession
from expert_recorder_publishers import ExpertEpisodeRecorderBridge, ExpertRecorderPublisher
from scenario_handler_runtime import ScenarioReady


def _observation(stamp: int) -> ObservationEvidence:
    return ObservationEvidence(
        ref=f"obs-{stamp}", source_stamp_ns=stamp, receipt_monotonic_ns=stamp,
        source_epoch_id="epoch-1", vector=(0.0,) * 22, raw_depth_ref=f"depth-{stamp}")


class ExpertEpisodeSessionTests(unittest.TestCase):
    def setUp(self):
        self.episodes, self.results = [], []
        handler = EpisodeHandler(Path("/tmp") / "expert_episode_session_test")
        handler.accept_ready(ScenarioReady(
            request_id="request", scenario_instance_id="CAND_1", catalog_hash="catalog",
            reset_generation=1, world_name="lab", robot_start_pose_world=(0, 0, 0),
            goal_world_xy=(1, 1), scene_verified=True, robot_pose_verified=True,
            obstacle_poses_verified=True, goal_observation_verified=True,
            clock_epoch_id="epoch-1", ready_receipt_monotonic_ns=1,
            evidence_ref="fixture", configuration_hash="cfg-1",
            scenario_source_id="S001", scenario_family_id="OPEN_GOAL_APPROACH"),
            "EXPERT", "RUN_1")
        identity = ExpertEpisodeRecorderBridge.identity_from_handler(handler)
        publisher = ExpertRecorderPublisher(
            identity=identity, episode_publish=self.episodes.append,
            result_publish=self.results.append)
        self.session = ExpertEpisodeSession(
            handler=handler,
            recorder=ExpertEpisodeRecorderBridge(handler=handler, publisher=publisher))

    def test_key_gated_command_then_authoritative_result_is_published(self):
        self.session.start_after_fresh_observation(_observation(1))
        self.session.accept_key_event(json.dumps({
            "event_seq": 1, "event": "KEYDOWN", "key": "W",
            "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": 2,
        }))
        binding = self.session.bind_observed_command(json.dumps({
            "command_seq": 1, "clock_domain": "STEADY_MONOTONIC_NS",
            "timestamp_ns": 3, "linear_x_mps": 0.1, "angular_z_radps": 0.0,
        }), requested=(0.1, 0.0), start_stamp_ns=2, end_stamp_ns=4)
        self.assertTrue(binding.accepted)
        self.session.complete_authoritative_step(
            _observation(5), reward_total=1.0,
            reward_components={"progress": 1.0}, terminated=True, outcome="GOAL")
        self.assertEqual([json.loads(item)["event"] for item in self.episodes],
                         ["EPISODE_START", "EPISODE_END"])
        self.assertEqual(json.loads(self.results[0])["terminal_reason"], "GOAL")

    def test_no_key_means_no_action_ticket(self):
        self.session.start_after_fresh_observation(_observation(1))
        binding = self.session.bind_observed_command(json.dumps({
            "command_seq": 1, "clock_domain": "STEADY_MONOTONIC_NS",
            "timestamp_ns": 3, "linear_x_mps": 0.1, "angular_z_radps": 0.0,
        }), requested=(0.1, 0.0), start_stamp_ns=2, end_stamp_ns=4)
        self.assertFalse(binding.accepted)
        self.assertEqual(self.session.handler.state.value, "RUNNING")
