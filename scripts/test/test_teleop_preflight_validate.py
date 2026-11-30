from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.teleop_validation import validate_preflight as validate


def event(seq: int, name: str) -> dict[str, object]:
    return {"kind": "KEY_EVENT", "event_seq": seq, "event": name}


class TeleopPreflightValidationTest(unittest.TestCase):
    def test_missing_events_are_blocked_not_passed(self) -> None:
        report = validate([event(1, "KEYDOWN")])
        self.assertTrue(any(status.startswith("BLOCKED_MISSING") for status in report["status"]))

    def test_complete_presence_trace_is_not_causal_pass(self) -> None:
        rows = [event(1, "KEYDOWN"), event(2, "KEYUP"), event(3, "FOCUS_LOST"), {"kind": "COMMAND"}, {"kind": "ODOMETRY"}]
        report = validate(rows)
        self.assertEqual(report["status"], ["BLOCKED_EVENT_CLOCK_UNAVAILABLE"])
        self.assertTrue(report["causal_gate_status"].startswith("BLOCKED"))

    def test_w_key_release_and_focus_loss_are_causally_safe(self) -> None:
        rows = [
            {"kind": "KEY_EVENT", "event_seq": 1, "event": "KEYDOWN", "key": "W", "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": 10},
            {"kind": "COMMAND", "command_seq": 1, "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": 11, "linear_x_mps": 0.5, "angular_z_radps": 0.0},
            {"kind": "KEY_EVENT", "event_seq": 2, "event": "KEYUP", "key": "W", "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": 12},
            {"kind": "COMMAND", "command_seq": 2, "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": 13, "linear_x_mps": 0.0, "angular_z_radps": 0.0},
            {"kind": "KEY_EVENT", "event_seq": 3, "event": "FOCUS_LOST", "key": "", "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": 14},
            {"kind": "COMMAND", "command_seq": 3, "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": 15, "linear_x_mps": 0.0, "angular_z_radps": 0.0},
            {"kind": "ODOMETRY"},
        ]
        report = validate(rows)
        self.assertEqual(report["status"], ["PASS_CAUSAL_KEY_RELEASE_AND_FOCUS_STOP"])


if __name__ == "__main__":
    unittest.main()
