"""Static C2 checks for a future Gazebo-GUI teleoperation source binding.

This module evaluates a declared capability record only.  It neither attaches to
Gazebo nor creates keyboard events, commands, or collection rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TeleopBindingViolation:
    code: str
    detail: str


REQUIRED_BINDING_FIELDS = {
    "backend_id",
    "controller_scope",
    "source_status",
    "keydown_events",
    "keyup_events",
    "event_timestamp_clock",
    "focus_evidence",
    "focus_loss_stop_test",
    "release_emits_zero_command",
    "native_stop_control_test",
}


def validate_gazebo_gui_binding(binding: dict[str, Any]) -> list[TeleopBindingViolation]:
    """Validate C2 source capabilities without upgrading an unbound backend.

    A terminal character reader is intentionally not equivalent to this contract:
    the future source must expose timestamped press *and* release events while the
    Gazebo GUI has verified focus and focus-loss stopping.  The installed stock Teleop provides an
    explicit GUI Stop control; this contract intentionally does not invent a
    Space-key shortcut that the stock plugin does not implement.
    """
    violations: list[TeleopBindingViolation] = []
    for field in sorted(REQUIRED_BINDING_FIELDS - binding.keys()):
        violations.append(TeleopBindingViolation("MISSING_BINDING_FIELD", field))
    if violations:
        return violations
    if binding["controller_scope"] != "GAZEBO_GUI_TELEOP":
        violations.append(TeleopBindingViolation("COMPETING_OR_NON_GUI_CONTROLLER", str(binding["controller_scope"])))
    if binding["source_status"] != "VERIFIED":
        violations.append(TeleopBindingViolation("UNVERIFIED_SOURCE_BINDING", str(binding["source_status"])))
    for field in ("keydown_events", "keyup_events", "focus_evidence", "release_emits_zero_command"):
        if binding[field] is not True:
            violations.append(TeleopBindingViolation("REQUIRED_CAPABILITY_ABSENT", field))
    if not isinstance(binding["event_timestamp_clock"], str) or not binding["event_timestamp_clock"].strip():
        violations.append(TeleopBindingViolation("EVENT_CLOCK_UNBOUND", "event_timestamp_clock"))
    if binding["native_stop_control_test"] != "PASS":
        violations.append(TeleopBindingViolation("NATIVE_STOP_UNVERIFIED", str(binding["native_stop_control_test"])))
    if binding["focus_loss_stop_test"] != "PASS":
        violations.append(TeleopBindingViolation("FOCUS_LOSS_STOP_UNVERIFIED", str(binding["focus_loss_stop_test"])))
    return violations


def keyboard_evidence_status(binding: dict[str, Any]) -> dict[str, Any]:
    """Return a withholding-aware status for the immutable ledger gate."""
    violations = validate_gazebo_gui_binding(binding)
    return {
        "status": "KEYBOARD_EVIDENCE_READY" if not violations else "KEYBOARD_EVIDENCE_BLOCKED",
        "violations": [violation.code for violation in violations],
        "creates_events": False,
        "starts_collection": False,
    }
