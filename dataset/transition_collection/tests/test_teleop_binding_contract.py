#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from teleop_binding_contract import keyboard_evidence_status, validate_gazebo_gui_binding


def binding(**overrides):
    value = {
        "backend_id": "gazebo-gui-teleop-v1",
        "controller_scope": "GAZEBO_GUI_TELEOP",
        "source_status": "VERIFIED",
        "keydown_events": True,
        "keyup_events": True,
        "event_timestamp_clock": "STEADY_MONOTONIC_NS",
        "focus_evidence": True,
        "focus_loss_stop_test": "PASS",
        "release_emits_zero_command": True,
        "native_stop_control_test": "PASS",
    }
    value.update(overrides)
    return value


class TeleopBindingContractTests(unittest.TestCase):
    def test_complete_binding_is_only_static_ready_evidence(self):
        result = keyboard_evidence_status(binding())
        self.assertEqual(result["status"], "KEYBOARD_EVIDENCE_READY")
        self.assertFalse(result["creates_events"])
        self.assertFalse(result["starts_collection"])

    def test_terminal_character_reader_cannot_substitute_for_key_lifecycle(self):
        codes = {v.code for v in validate_gazebo_gui_binding(binding(
            backend_id="teleop_twist_keyboard", controller_scope="TERMINAL_CHARACTER_READER", keyup_events=False
        ))}
        self.assertIn("COMPETING_OR_NON_GUI_CONTROLLER", codes)
        self.assertIn("REQUIRED_CAPABILITY_ABSENT", codes)

    def test_focus_clock_and_release_are_required(self):
        codes = {v.code for v in validate_gazebo_gui_binding(binding(
            event_timestamp_clock="", focus_evidence=False, release_emits_zero_command=False
        ))}
        self.assertIn("EVENT_CLOCK_UNBOUND", codes)
        self.assertIn("REQUIRED_CAPABILITY_ABSENT", codes)

    def test_native_stop_stays_blocked_until_verified(self):
        result = keyboard_evidence_status(binding(native_stop_control_test="NOT_RUN"))
        self.assertEqual(result["status"], "KEYBOARD_EVIDENCE_BLOCKED")
        self.assertIn("NATIVE_STOP_UNVERIFIED", result["violations"])

    def test_focus_loss_stop_stays_blocked_until_verified(self):
        result = keyboard_evidence_status(binding(focus_loss_stop_test="STOCK_PLUGIN_DOES_NOT_STOP"))
        self.assertEqual(result["status"], "KEYBOARD_EVIDENCE_BLOCKED")
        self.assertIn("FOCUS_LOSS_STOP_UNVERIFIED", result["violations"])


if __name__ == "__main__":
    unittest.main()
