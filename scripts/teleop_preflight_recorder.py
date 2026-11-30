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

from core.dataset import AppendOnlyLedger
from core.expert_collection import EventValidationError, parse_event, parse_command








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
