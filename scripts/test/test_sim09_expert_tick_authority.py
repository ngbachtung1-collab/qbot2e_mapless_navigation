import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim09_expert_tick_authority import (
    Sim09ExpertAuthorityConfig, Sim09ExpertTickAuthority, SuccessorEvidence,
    SuccessorEvidenceBuffer,
)
from tld3_training_core import RewardConfig


def authority(maximum_episode_steps=3):
    return Sim09ExpertTickAuthority(Sim09ExpertAuthorityConfig(
        goal_threshold_m=0.15, maximum_episode_steps=maximum_episode_steps,
        reward_config=RewardConfig(), step_penalty=0.0, reward_scale=1.0,
        depth_near_range_m=0.15, depth_far_range_m=6.0,
        static_collision_distance_m=0.15, static_safe_distance_m=0.85,
        static_proximity_max_penalty=0.0))


def tick(stamp=10):
    return {"observation_source_stamp_ns": stamp, "goal_distance_m": 1.0}


class Sim09ExpertTickAuthorityTests(unittest.TestCase):
    def test_buffer_recovers_first_successor_delivered_before_tick(self):
        buffer = SuccessorEvidenceBuffer()
        buffer.add(SuccessorEvidence(12, 0.8, 1.0, False))
        buffer.add(SuccessorEvidence(11, 0.9, 1.0, False))
        self.assertEqual(buffer.first_strictly_after(10).observation_source_stamp_ns, 11)

    def test_same_source_observation_can_be_replayed_after_contact_evidence(self):
        buffer = SuccessorEvidenceBuffer()
        self.assertTrue(buffer.add(SuccessorEvidence(11, 0.9, 0.4, False)))
        # The later collision bit describes arrival interval evidence, not a
        # different source-stamped observation.  It must remain available for
        # the next source frame rather than corrupting this one.
        self.assertFalse(buffer.add(SuccessorEvidence(11, 0.9, 0.4, True)))
        stored = buffer.first_strictly_after(10)
        self.assertFalse(stored.collision)

    def test_same_source_timestamp_with_changed_observation_is_rejected(self):
        buffer = SuccessorEvidenceBuffer()
        buffer.add(SuccessorEvidence(11, 0.9, 0.4, False))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            buffer.add(SuccessorEvidence(11, 0.8, 0.4, False))

    def test_first_later_observation_is_evaluated(self):
        value = authority()
        value.accept_tick(tick())
        result = value.evaluate_successor(
            observation_source_stamp_ns=11, goal_distance_m=0.9,
            nearest_depth_normalized=1.0, collision=False)
        self.assertEqual(result["terminal_reason"], "NONE")
        self.assertFalse(value.has_pending_tick)

    def test_stale_successor_and_double_tick_are_rejected(self):
        value = authority()
        value.accept_tick(tick())
        with self.assertRaisesRegex(RuntimeError, "prior"):
            value.accept_tick(tick(12))
        with self.assertRaisesRegex(ValueError, "strictly later"):
            value.evaluate_successor(
                observation_source_stamp_ns=10, goal_distance_m=0.9,
                nearest_depth_normalized=1.0, collision=False)

    def test_step_limit_becomes_timeout(self):
        value = authority(maximum_episode_steps=1)
        value.accept_tick(tick())
        result = value.evaluate_successor(
            observation_source_stamp_ns=11, goal_distance_m=1.0,
            nearest_depth_normalized=1.0, collision=False)
        self.assertEqual(result["terminal_reason"], "TIMEOUT")
        self.assertTrue(result["truncated"])

    def test_depth_guard_terminates_when_contact_transport_is_missing(self):
        value = authority()
        value.accept_tick(tick())
        result = value.evaluate_successor(
            observation_source_stamp_ns=11, goal_distance_m=1.0,
            nearest_depth_normalized=0.0, collision=False)
        self.assertEqual(result["terminal_reason"], "COLLISION")
        self.assertTrue(result["terminated"])
