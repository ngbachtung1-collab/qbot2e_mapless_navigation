"""Strict adapter from passive Teleop observer JSON to Episode Handler proof.

This module does not subscribe, publish, or control the robot.  It converts the
existing ``/qbot2e/teleop_observed_commands`` payload into a traceable,
monotonic evidence object that the Episode Handler can bind to an action.
"""

from __future__ import annotations

from episode_handler_runtime import ObservedCommandEvidence
from teleop_preflight_recorder import parse_command


class ObservedCommandTracker:
    def __init__(self, topic: str = "/qbot2e/teleop_observed_commands") -> None:
        if not topic.startswith("/"):
            raise ValueError("observed command topic must be absolute")
        self.topic = topic
        self._last_sequence: int | None = None

    def accept(self, payload: str) -> ObservedCommandEvidence:
        command = parse_command(payload, self._last_sequence)
        self._last_sequence = int(command["command_seq"])
        return ObservedCommandEvidence(
            ref=(f"gz-observed:{self.topic}@{command['timestamp_ns']}"
                 f"#command_seq={command['command_seq']}"),
            sequence=int(command["command_seq"]),
            timestamp_ns=int(command["timestamp_ns"]),
            clock_domain=str(command["clock_domain"]),
            linear_x_mps=float(command["linear_x_mps"]),
            angular_z_radps=float(command["angular_z_radps"]),
        )
