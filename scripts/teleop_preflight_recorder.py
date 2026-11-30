#!/usr/bin/python3
"""Evidence-only TM2 recorder for a manual Gazebo GUI teleop preflight.

It observes the passive key-event stream, ROS command topic, and odometry.
It never controls the robot and never creates replay or collection records.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

try:  # Keep pure event validation usable in a non-ROS test environment.
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String
except ModuleNotFoundError:  # pragma: no cover - exercised by node startup, not parser tests.
    rclpy = None
    Twist = Odometry = String = Any
    Node = object
    qos_profile_sensor_data = None

from unified_ledger import AppendOnlyLedger


class EventValidationError(ValueError):
    pass


def parse_event(payload: str, previous_sequence: int | None) -> dict[str, Any]:
    try:
        event = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise EventValidationError("invalid teleop event JSON") from exc
    required = ("event_seq", "event", "key", "clock_domain", "timestamp_ns")
    if not isinstance(event, dict) or any(key not in event for key in required):
        raise EventValidationError("teleop event misses required provenance")
    if not isinstance(event["event_seq"], int) or event["event_seq"] < 1:
        raise EventValidationError("event_seq must be positive integer")
    if previous_sequence is not None and event["event_seq"] <= previous_sequence:
        raise EventValidationError("event_seq is nonmonotonic")
    if event["event"] not in {"KEYDOWN", "KEYUP", "FOCUS_LOST"}:
        raise EventValidationError("unsupported teleop event")
    if not isinstance(event["key"], str) or event["clock_domain"] != "STEADY_MONOTONIC_NS":
        raise EventValidationError("event key/clock is invalid")
    if not isinstance(event["timestamp_ns"], int) or event["timestamp_ns"] < 0:
        raise EventValidationError("event timestamp is invalid")
    return event


def parse_command(payload: str, previous_sequence: int | None) -> dict[str, Any]:
    try:
        command = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise EventValidationError("invalid observed command JSON") from exc
    required = ("command_seq", "clock_domain", "timestamp_ns", "linear_x_mps", "angular_z_radps")
    if not isinstance(command, dict) or any(key not in command for key in required):
        raise EventValidationError("observed command misses required provenance")
    if not isinstance(command["command_seq"], int) or command["command_seq"] < 1:
        raise EventValidationError("command_seq must be positive integer")
    if previous_sequence is not None and command["command_seq"] <= previous_sequence:
        raise EventValidationError("command_seq is nonmonotonic")
    if command["clock_domain"] != "STEADY_MONOTONIC_NS" or not isinstance(command["timestamp_ns"], int):
        raise EventValidationError("observed command clock is invalid")
    if not all(isinstance(command[key], (int, float)) for key in ("linear_x_mps", "angular_z_radps")):
        raise EventValidationError("observed command velocity is invalid")
    if "linear_z_mps" not in command:
        command["linear_z_mps"] = 0.0
    if not isinstance(command["linear_z_mps"], (int, float)):
        raise EventValidationError("observed vertical command velocity is invalid")
    key_sequence = command.get("source_key_event_seq")
    if key_sequence is not None and (
            isinstance(key_sequence, bool) or not isinstance(key_sequence, int)
            or key_sequence < 1):
        raise EventValidationError("source_key_event_seq must be a positive integer when present")
    return command


class TeleopPreflightRecorder(Node):
    def __init__(self) -> None:
        if rclpy is None:
            raise RuntimeError("rclpy is unavailable; source the ROS 2 environment before starting recorder")
        super().__init__("qbot2e_teleop_preflight_recorder")
        self.declare_parameter("evidence_directory", "")
        self.declare_parameter("event_topic", "/qbot2e/teleop_events")
        self.declare_parameter("command_topic", "/qbot2e/teleop_observed_commands")
        self.declare_parameter("odom_topic", "/odom")
        root = str(self.get_parameter("evidence_directory").value).strip()
        if not root:
            raise ValueError("evidence_directory must be explicit")
        self._ledger = AppendOnlyLedger(Path(root) / "teleop_preflight_events.jsonl")
        self._sequence: int | None = None
        self._last_event_payload: dict[str, Any] | None = None
        self._command_sequence: int | None = None
        self._last_command_payload: dict[str, Any] | None = None
        self._row = 0
        self.create_subscription(String, str(self.get_parameter("event_topic").value), self._on_event, 20)
        self.create_subscription(String, str(self.get_parameter("command_topic").value), self._on_command, 20)
        self.create_subscription(Odometry, str(self.get_parameter("odom_topic").value), self._on_odom, qos_profile_sensor_data)

    def _append(self, kind: str, details: dict[str, Any]) -> None:
        self._row += 1
        self._ledger.append({
            "schema_version": "tm2-teleop-preflight-v1",
            "ledger_row_id": f"teleop-preflight:{self._row}",
            "kind": kind,
            "recorder_monotonic_ns": time.monotonic_ns(),
            **details,
        })

    def _on_event(self, message: String) -> None:
        try:
            try:
                raw = json.loads(message.data)
            except json.JSONDecodeError:
                raw = None
            if (isinstance(raw, dict) and self._last_event_payload == raw
                    and raw.get("event_seq") == self._sequence):
                return
            event = parse_event(message.data, self._sequence)
            self._sequence = event["event_seq"]
            self._last_event_payload = event
            self._append("KEY_EVENT", event)
        except EventValidationError as exc:
            self._append("INVALID_KEY_EVENT", {"error": str(exc), "payload": message.data})
            self.get_logger().error(f"Rejected teleop evidence: {exc}")

    def _on_command(self, message: String) -> None:
        try:
            try:
                raw = json.loads(message.data)
            except json.JSONDecodeError:
                raw = None
            if (isinstance(raw, dict) and self._last_command_payload == raw
                    and raw.get("command_seq") == self._command_sequence):
                return
            command = parse_command(message.data, self._command_sequence)
            self._command_sequence = command["command_seq"]
            self._last_command_payload = command
            self._append("COMMAND", command)
        except EventValidationError as exc:
            self._append("INVALID_COMMAND", {"error": str(exc), "payload": message.data})
            self.get_logger().error(f"Rejected command evidence: {exc}")

    def _on_odom(self, message: Odometry) -> None:
        stamp_ns = int(message.header.stamp.sec) * 1_000_000_000 + int(message.header.stamp.nanosec)
        self._append("ODOMETRY", {
            "source_stamp_ns": stamp_ns,
            "clock_domain": "ROS_HEADER",
            "linear_x_mps": float(message.twist.twist.linear.x),
            "angular_z_radps": float(message.twist.twist.angular.z),
            "measurement_independence": "REQUIRES_DIFFDRIVE_OPEN_LOOP_SOURCE_CHECK",
        })


def main() -> None:
    if rclpy is None:
        raise RuntimeError("rclpy is unavailable; source the ROS 2 environment before starting recorder")
    rclpy.init()
    node = TeleopPreflightRecorder()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
