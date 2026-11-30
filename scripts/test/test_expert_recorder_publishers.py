import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expert_recorder_publishers import (
    EPISODE_EVENT_TOPIC,
    STEP_RESULT_TOPIC,
    ExpertRecorderIdentity,
    ExpertRecorderPublisher,
    ExpertRecorderRosTopics,
    ExpertEpisodeRecorderBridge,
)
from episode_handler_runtime import EpisodeHandler, KeyGate, ObservationEvidence
from scenario_handler_runtime import ScenarioReady
from expert_transition_recorder import parse_step_result


class ExpertRecorderPublisherTests(unittest.TestCase):
    def setUp(self):
        self.episodes, self.results = [], []
        identity = ExpertRecorderIdentity(
            run_id="RUN_1", episode_id=1, source_epoch_id="reset-1",
            scenario_instance_id="CAND_1", scenario_source_id="S001",
            scenario_family_id="OPEN_GOAL_APPROACH", configuration_hash="a" * 64,
        )
        self.publisher = ExpertRecorderPublisher(
            episode_publish=self.episodes.append, result_publish=self.results.append,
            identity=identity,
        )

    def test_publishes_recorder_contract_start_result_end(self):
        start = self.publisher.publish_start()
        result = self.publisher.publish_step_result({
            "run_id": "RUN_1", "next_obs_source_stamp_ns": 44,
            "reward_total": -20.0, "reward_components": {"terminal": -20.0},
            "terminated": True, "truncated": False, "outcome": "COLLISION",
        })
        end = self.publisher.publish_end()
        self.assertEqual((start["event"], end["event"]), ("EPISODE_START", "EPISODE_END"))
        self.assertEqual((start["event_seq"], end["event_seq"]), (1, 2))
        self.assertEqual(parse_step_result(self.results[0]), result)
        self.assertEqual(json.loads(self.episodes[0])["source_epoch_id"], "reset-1")
        self.assertEqual(result["terminal_reason"], "COLLISION")

    def test_rejects_result_before_start_and_foreign_row(self):
        with self.assertRaisesRegex(RuntimeError, "active"):
            self.publisher.publish_step_result({})
        self.publisher.publish_start()
        with self.assertRaisesRegex(ValueError, "run_id"):
            self.publisher.publish_step_result({"run_id": "OTHER"})

    def test_rejects_nonfinite_authoritative_reward(self):
        self.publisher.publish_start()
        with self.assertRaisesRegex(ValueError, "finite"):
            self.publisher.publish_step_result({
                "run_id": "RUN_1", "next_obs_source_stamp_ns": 44,
                "reward_total": float("nan"), "reward_components": {},
                "terminated": False, "truncated": False, "outcome": "RUNNING",
            })

    def test_ros_topic_binding_publishes_string_messages_to_both_topics(self):
        class FakeString:
            data = ""

        class FakeRosPublisher:
            def __init__(self):
                self.messages = []

            def publish(self, message):
                self.messages.append(message)

        episodes, results = FakeRosPublisher(), FakeRosPublisher()
        topics = ExpertRecorderRosTopics(
            episode_publisher=episodes, result_publisher=results,
            identity=self.publisher.identity, message_type=FakeString,
        )
        topics.publish_start()
        topics.publish_step_result({
            "run_id": "RUN_1", "next_obs_source_stamp_ns": 45,
            "reward_total": 0.25, "reward_components": {"progress": 0.25},
            "terminated": False, "truncated": False, "outcome": "RUNNING",
        })
        topics.publish_end()
        self.assertEqual(len(episodes.messages), 2)
        self.assertEqual(len(results.messages), 1)
        self.assertEqual(parse_step_result(results.messages[0].data)["terminal_reason"], "NONE")
        self.assertEqual(EPISODE_EVENT_TOPIC, "/qbot2e/expert_episode_events")
        self.assertEqual(STEP_RESULT_TOPIC, "/qbot2e/expert_step_results")

    def test_bridge_publishes_only_after_handler_lifecycle(self):
        handler = EpisodeHandler(Path("/tmp") / "expert_recorder_publisher_bridge_test")
        handler.accept_ready(ScenarioReady(
            request_id="request", scenario_instance_id="CAND_1", catalog_hash="catalog",
            reset_generation=1, world_name="lab", robot_start_pose_world=(0, 0, 0),
            goal_world_xy=(1, 1), scene_verified=True, robot_pose_verified=True,
            obstacle_poses_verified=True, goal_observation_verified=True,
            clock_epoch_id="reset-1", ready_receipt_monotonic_ns=1,
            evidence_ref="fixture", configuration_hash="cfg-1",
            scenario_source_id="S001", scenario_family_id="OPEN_GOAL_APPROACH"),
            "EXPERT", "RUN_HANDLER")
        handler.add_initial_observation(ObservationEvidence(
            "obs-1", 1, 1, "reset-1", (0.0,) * 22, "depth-1"))
        identity = ExpertEpisodeRecorderBridge.identity_from_handler(handler)
        episodes, results = [], []
        publisher = ExpertRecorderPublisher(
            episode_publish=episodes.append, result_publish=results.append, identity=identity)
        bridge = ExpertEpisodeRecorderBridge(handler=handler, publisher=publisher)
        bridge.publish_started_after_handler()
        handler.issue_action(
            requested=(0.1, 0.0), applied=(0.1, 0.0), start_stamp_ns=2,
            end_stamp_ns=3, command_applied_verified=True, command_evidence_ref="cmd-1",
            key_gate=KeyGate("key-1", 0, None))
        row = handler.complete_action(ObservationEvidence(
            "obs-4", 4, 4, "reset-1", (0.0,) * 22, "depth-4"),
            reward_total=1.0, reward_components={"progress": 1.0},
            terminated=True, outcome="GOAL")
        bridge.publish_committed_after_handler(row)
        bridge.publish_ended_after_handler()
        self.assertEqual([json.loads(value)["event"] for value in episodes],
                         ["EPISODE_START", "EPISODE_END"])
        self.assertEqual(parse_step_result(results[0])["terminal_reason"], "GOAL")
