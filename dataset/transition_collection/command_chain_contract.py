"""Static C3 provenance gate for command and measured-velocity evidence.

It does not subscribe, publish Twist messages, or execute a controller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CommandChainViolation:
    code: str
    detail: str


REQUIRED_FIELDS = {
    "binding_status", "controller_id", "command_topic", "command_timestamp_clock",
    "executed_command_reference", "velocity_source_id", "velocity_timestamp_clock",
    "measured_velocity_reference", "independent_velocity_source",
}


def validate_command_chain(binding: dict[str, Any]) -> list[CommandChainViolation]:
    """Require one verified command authority and independent measurement provenance."""
    violations: list[CommandChainViolation] = []
    for field in sorted(REQUIRED_FIELDS - binding.keys()):
        violations.append(CommandChainViolation("MISSING_BINDING_FIELD", field))
    if violations:
        return violations
    if binding["binding_status"] != "VERIFIED":
        violations.append(CommandChainViolation("UNVERIFIED_COMMAND_CHAIN", str(binding["binding_status"])))
    for field in ("controller_id", "command_topic", "command_timestamp_clock", "executed_command_reference",
                  "velocity_source_id", "velocity_timestamp_clock", "measured_velocity_reference"):
        if not isinstance(binding[field], str) or not binding[field].strip():
            violations.append(CommandChainViolation("UNBOUND_PROVENANCE_FIELD", field))
    if binding["independent_velocity_source"] is not True:
        violations.append(CommandChainViolation("VELOCITY_NOT_INDEPENDENT", "independent_velocity_source"))
    if binding.get("additional_command_publishers"):
        violations.append(CommandChainViolation("COMPETING_COMMAND_AUTHORITY", str(binding["additional_command_publishers"])))
    if binding["command_timestamp_clock"] != binding["velocity_timestamp_clock"]:
        violations.append(CommandChainViolation("COMMAND_VELOCITY_CLOCK_MISMATCH", "source clocks differ"))
    return violations


def command_chain_status(binding: dict[str, Any]) -> dict[str, Any]:
    """Evaluate binding declarations without issuing a command."""
    violations = validate_command_chain(binding)
    return {"status": "COMMAND_CHAIN_READY" if not violations else "COMMAND_CHAIN_BLOCKED",
            "violations": [item.code for item in violations], "command_published": False}
