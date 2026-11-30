from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from expert_transition_recorder import (ExpertTransitionRecorder, command_sequence_is_unopened,
                                        held_command_is_current,
                                        normalized_command, parse_step_result)
from teleop_evidence import TeleopEvidenceGate


class ExpertTransitionRecorderTests(unittest.TestCase):
    def test_one_transition_per_new_teleop_command_sequence(self):
        command = {"command_seq": 17}
        self.assertTrue(command_sequence_is_unopened(command, None))
        self.assertFalse(command_sequence_is_unopened(command, 17))
        self.assertTrue(command_sequence_is_unopened({"command_seq": 18}, 17))

    def test_held_command_remains_sampleable_only_until_release_or_focus_loss(self):
        gate = TeleopEvidenceGate()
        down = gate.apply_event({"event": "KEYDOWN", "key": "W", "timestamp_ns": 10,
                                 "clock_domain": "STEADY_MONOTONIC_NS"})
        command = {"source_key_event_seq": 1}
        self.assertTrue(held_command_is_current(command, down, down, 1))
        self.assertTrue(held_command_is_current(command, down, down, 1))
        up = gate.apply_event({"event": "KEYUP", "key": "W", "timestamp_ns": 20,
                               "clock_domain": "STEADY_MONOTONIC_NS"})
        self.assertFalse(held_command_is_current(command, up, down, 2))
        down_again = gate.apply_event({"event": "KEYDOWN", "key": "W", "timestamp_ns": 30,
                                       "clock_domain": "STEADY_MONOTONIC_NS"})
        self.assertFalse(held_command_is_current(command, down_again, down, 3))
        focus = gate.apply_event({"event": "FOCUS_LOST", "key": "", "timestamp_ns": 40,
                                  "clock_domain": "STEADY_MONOTONIC_NS"})
        self.assertFalse(held_command_is_current({"source_key_event_seq": 3}, focus, down_again, 4))

    def test_autonomous_request_waits_for_h9_without_shadow_actor(self):
        sent = []
        runtime = SimpleNamespace(has_pending_action=False,
            latest=SimpleNamespace(goal_angle_normalized=0.2, source=SimpleNamespace(timestamp_ns=100)),
            actor_history=lambda length: None)
        host = SimpleNamespace(_collection_phase="AUTONOMOUS_EXPLORATION", _terminal_closed=False,
            _identity={"run_id": "test"}, _runtime=runtime, _autonomous_request=None,
            _shadow_actor=None, _autonomous_request_sequence=0,
            _autonomous_request_publisher=SimpleNamespace(publish=lambda msg: sent.append(msg.data)))
        ExpertTransitionRecorder._request_autonomous_action(host)
        self.assertEqual(sent, [])
        runtime.actor_history = lambda length: [[0.0] * 22] * length
        ExpertTransitionRecorder._request_autonomous_action(host)
        self.assertEqual(len(sent), 1)
        self.assertEqual(host._autonomous_request["observation_source_stamp_ns"], 100)

    def test_command_uses_approved_sim09_ranges(self):
        self.assertEqual(normalized_command({"linear_x_mps": 0.5, "angular_z_radps": -1.57}, 0.5, 1.57), [1.0, -1.0])

    def test_authoritative_result_is_source_stamp_bound(self):
        row = parse_step_result('{"observation_source_stamp_ns":12,"reward_total":0.2,"reward_components":{},"terminated":false,"truncated":false,"terminal_reason":"NONE"}')
        self.assertEqual(row["observation_source_stamp_ns"], 12)

    def test_missing_reward_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "misses"):
            parse_step_result('{"observation_source_stamp_ns":12}')

    def test_recorder_requires_episode_epoch_stream(self):
        source = (Path(__file__).resolve().parents[2] / "scripts" / "expert_transition_recorder.py").read_text()
        self.assertIn("ExpertEpisodeContract", source)
        self.assertIn("source_epoch_id=self._source_epoch_id", source)

    def test_recorder_uses_reliable_observation_aligned_depth(self):
        source = (Path(__file__).resolve().parents[2] / "scripts" / "expert_transition_recorder.py").read_text()
        self.assertIn('("depth_topic", "/qbot2e/depth/observation_source")', source)
        self.assertIn("ReliabilityPolicy.RELIABLE", source)
        self.assertNotIn('Image, "/qbot2e/depth/image_raw"', source)

    def test_recorder_defers_observations_until_authoritative_result_closes_action(self):
        source = (Path(__file__).resolve().parents[2] / "scripts" / "expert_transition_recorder.py").read_text()
        self.assertIn("self._deferred_observations", source)
        self.assertIn("def _drain_deferred_observations", source)
        self.assertIn('"event": "GOAL_REACHED"', source)


if __name__ == "__main__": unittest.main()
