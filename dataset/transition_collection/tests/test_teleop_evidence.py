#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from core.expert_collection import TeleopEvidenceError, TeleopEvidenceGate, decide_expert_step


def event(kind, key, timestamp):
    return {
        "event": kind,
        "key": key,
        "clock_domain": "STEADY_MONOTONIC_NS",
        "timestamp_ns": timestamp,
    }


class TeleopEvidenceGateTests(unittest.TestCase):
    def test_key_release_immediately_closes_expert_eligibility(self):
        gate = TeleopEvidenceGate()
        pressed = gate.apply_event(event("KEYDOWN", "W", 10))
        released = gate.apply_event(event("KEYUP", "W", 20))
        self.assertTrue(pressed.expert_eligible)
        self.assertEqual(pressed.held_movement_keys, ("W",))
        self.assertFalse(released.expert_eligible)
        self.assertEqual(released.eligibility_status, "NO_HELD_MOVEMENT_KEY")

    def test_focus_loss_disarms_without_claiming_a_keyup(self):
        gate = TeleopEvidenceGate()
        gate.apply_event(event("KEYDOWN", "W", 10))
        focused_out = gate.apply_event(event("FOCUS_LOST", "", 20))
        self.assertFalse(focused_out.expert_eligible)
        self.assertEqual(focused_out.eligibility_status, "FOCUS_LOST_DISARMED")
        # A delayed physical release is retained as source evidence but cannot
        # create another eligible expert action after the focus abort.
        self.assertFalse(gate.apply_event(event("KEYUP", "W", 30)).expert_eligible)

    def test_release_and_focus_loss_cannot_open_new_expert_step(self):
        gate = TeleopEvidenceGate()
        pressed = gate.apply_event(event("KEYDOWN", "W", 10))
        self.assertTrue(decide_expert_step(pressed, tick_start_ns=10, key_event_id="event-10").accepted)
        released = gate.apply_event(event("KEYUP", "W", 20))
        self.assertFalse(decide_expert_step(released, tick_start_ns=20, key_event_id="event-10").accepted)
        gate.apply_event(event("KEYDOWN", "W", 30))
        lost = gate.apply_event(event("FOCUS_LOST", "", 40))
        self.assertFalse(decide_expert_step(lost, tick_start_ns=40, key_event_id="event-30").accepted)

    def test_non_movement_key_never_opens_expert_eligibility(self):
        gate = TeleopEvidenceGate()
        snapshot = gate.apply_event(event("KEYDOWN", "Q", 10))
        self.assertFalse(snapshot.expert_eligible)

    def test_out_of_order_and_unpaired_lifecycle_are_rejected(self):
        gate = TeleopEvidenceGate()
        with self.assertRaises(TeleopEvidenceError):
            gate.apply_event(event("KEYUP", "W", 10))
        gate.apply_event(event("KEYDOWN", "W", 20))
        with self.assertRaises(TeleopEvidenceError):
            gate.apply_event(event("KEYUP", "W", 20))


if __name__ == "__main__":
    unittest.main()
