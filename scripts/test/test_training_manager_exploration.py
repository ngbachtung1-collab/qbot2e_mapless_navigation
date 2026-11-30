"""TM2 synthetic causality tests; no Gazebo or keyboard backend is started."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training_manager_exploration import ExpertEligibilityGate


def event(seq: int, kind: str, key: str, stamp: int) -> dict[str, object]:
    return {"event_seq": seq, "event": kind, "key": key, "timestamp_ns": stamp, "clock_domain": "STEADY_MONOTONIC_NS"}


class ExpertEligibilityGateTest(unittest.TestCase):
    def test_held_interval_is_accepted_after_next_observation(self) -> None:
        gate = ExpertEligibilityGate()
        gate.ingest(event(1, "KEYDOWN", "W", 101))
        self.assertEqual(gate.open_step("t1", action_start_ns=106, action_end_ns=112, clock_domain="STEADY_MONOTONIC_NS").reason, "PENDING_NEXT_OBSERVATION")
        self.assertTrue(gate.finalize_step("t1", next_observation_stamp_ns=113, clock_domain="STEADY_MONOTONIC_NS").accepted)

    def test_release_between_ticks_and_residual_motion_are_rejected(self) -> None:
        gate = ExpertEligibilityGate()
        gate.ingest(event(1, "KEYDOWN", "W", 101))
        gate.open_step("before", action_start_ns=106, action_end_ns=112, clock_domain="STEADY_MONOTONIC_NS")
        gate.ingest(event(2, "KEYUP", "W", 115))
        rejected = gate.open_step("crossed", action_start_ns=112, action_end_ns=118, clock_domain="STEADY_MONOTONIC_NS")
        self.assertFalse(rejected.accepted)
        self.assertEqual(rejected.reason, "NO_HELD_MOVEMENT_KEY")
        self.assertTrue(gate.finalize_step("before", next_observation_stamp_ns=119, clock_domain="STEADY_MONOTONIC_NS").accepted)

    def test_release_inside_interval_revokes_pending_action(self) -> None:
        gate = ExpertEligibilityGate()
        gate.ingest(event(1, "KEYDOWN", "W", 101))
        gate.open_step("t", action_start_ns=106, action_end_ns=118, clock_domain="STEADY_MONOTONIC_NS")
        gate.ingest(event(2, "KEYUP", "W", 115))
        decision = gate.finalize_step("t", next_observation_stamp_ns=119, clock_domain="STEADY_MONOTONIC_NS")
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.reason, "EVENT_CROSSES_ACTION_INTERVAL")

    def test_focus_loss_and_unrelated_clock_fail_closed(self) -> None:
        gate = ExpertEligibilityGate()
        gate.ingest(event(1, "KEYDOWN", "W", 101))
        gate.ingest(event(2, "FOCUS_LOST", "", 102))
        self.assertEqual(gate.open_step("t", action_start_ns=103, action_end_ns=104, clock_domain="STEADY_MONOTONIC_NS").reason, "NO_HELD_MOVEMENT_KEY")
        self.assertEqual(gate.open_step("bad", action_start_ns=103, action_end_ns=104, clock_domain="ROS_HEADER").reason, "BLOCKED_CAUSAL_GATE_CLOCK_DOMAIN")


if __name__ == "__main__":
    unittest.main()
