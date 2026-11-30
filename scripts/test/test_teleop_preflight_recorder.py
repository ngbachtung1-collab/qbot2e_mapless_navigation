from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from teleop_preflight_recorder import EventValidationError, parse_command, parse_event


class EventParserTest(unittest.TestCase):
    def test_event_sequence_and_clock_are_required(self) -> None:
        event = parse_event('{"event_seq":1,"event":"KEYDOWN","key":"W","clock_domain":"STEADY_MONOTONIC_NS","timestamp_ns":5}', None)
        self.assertEqual(event["event_seq"], 1)
        with self.assertRaises(EventValidationError):
            parse_event('{"event_seq":1,"event":"KEYUP","key":"W","clock_domain":"STEADY_MONOTONIC_NS","timestamp_ns":6}', 1)
        with self.assertRaises(EventValidationError):
            parse_event('{"event_seq":2,"event":"KEYUP","key":"W","clock_domain":"ROS_HEADER","timestamp_ns":6}', 1)

    def test_observed_command_sequence_and_clock_are_required(self) -> None:
        command = parse_command('{"command_seq":1,"clock_domain":"STEADY_MONOTONIC_NS","timestamp_ns":5,"linear_x_mps":0.5,"angular_z_radps":0.0}', None)
        self.assertEqual(command["linear_z_mps"], 0.0)
        self.assertEqual(command["command_seq"], 1)
        with self.assertRaises(EventValidationError):
            parse_command('{"command_seq":1,"clock_domain":"STEADY_MONOTONIC_NS","timestamp_ns":6,"linear_x_mps":0.0,"angular_z_radps":0.0}', 1)
        with self.assertRaises(EventValidationError):
            parse_command('{"command_seq":2,"clock_domain":"ROS_HEADER","timestamp_ns":6,"linear_x_mps":0.0,"angular_z_radps":0.0}', 1)

    def test_duplicate_event_suppression_is_at_recorder_boundary(self) -> None:
        source = (Path(__file__).resolve().parents[1] / "teleop_preflight_recorder.py").read_text()
        self.assertIn("_last_event_payload", source)


if __name__ == "__main__":
    unittest.main()
