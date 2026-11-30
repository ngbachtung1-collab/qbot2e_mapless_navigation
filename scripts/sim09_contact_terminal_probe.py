#!/usr/bin/env python3
"""Event-driven, non-collection probe for the Sim09 physical-contact path.

Start this observer before an action-capable, fixed-S8 ``PILOT`` run.  It waits
for the handler's *actual* ``episode_started`` event, injects one deliberate
overlap through Gazebo's pose-vector service, and records the contact message
and the handler's terminal event.  It never resets a world, publishes no
velocity, and does not touch replay, trajectory, ledger, or checkpoint files.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from ros_gz_interfaces.msg import Contacts
from std_msgs.msg import String


def is_episode_started(text: str) -> bool:
    if text.startswith("episode_started "):
        return True
    try:
        return json.loads(text).get("event") == "EPISODE_START"
    except (json.JSONDecodeError, AttributeError):
        return False


def is_contact_terminal(text: str) -> bool:
    if text.startswith("episode_ended ") and "outcome=collision" in text and "reason=contact:" in text:
        return True
    try:
        return json.loads(text).get("terminal_reason") == "COLLISION"
    except (json.JSONDecodeError, AttributeError):
        return False


def pose_vector_request(entity: str, x: float, y: float, z: float, yaw: float) -> str:
    """Return the Gazebo text-format Pose_V request for exactly one entity."""
    return (
        "pose: { "
        f'name: "{entity}" '
        f"position: {{ x: {x:.9f} y: {y:.9f} z: {z:.9f} }} "
        f"orientation: {{ z: {math.sin(yaw / 2.0):.12f} w: {math.cos(yaw / 2.0):.12f} }} "
        "}"
    )


class ContactTerminalProbe(Node):
    def __init__(self) -> None:
        super().__init__("qbot_sim09_contact_terminal_probe")
        for name, default in (
            ("world_name", "lab"), ("robot_entity_name", "qbot2e"),
            ("episode_event_topic", "/qbot2e/episode_event"),
            ("result_topic", "/qbot2e/expert_step_results"),
            ("contact_topic", "/qbot2e/contacts"), ("expected_run_id", ""),
            ("output_path", ""),
        ):
            self.declare_parameter(name, default)
        self.declare_parameter("probe_x", 0.0)
        self.declare_parameter("probe_y", 0.0)
        self.declare_parameter("probe_z", 0.01)
        self.declare_parameter("probe_yaw", 0.0)
        self.declare_parameter("timeout_s", 60.0)
        self.declare_parameter("dynamic_command_speed_mps", 0.0)
        self.declare_parameter("dynamic_command_duration_s", 0.0)
        self.declare_parameter("dynamic_command_rate_hz", 100.0)
        self.declare_parameter("command_topic", "/cmd_vel")

        self._world = str(self.get_parameter("world_name").value)
        self._robot = str(self.get_parameter("robot_entity_name").value)
        self._expected_run_id = str(self.get_parameter("expected_run_id").value).strip()
        self._output = Path(str(self.get_parameter("output_path").value)).expanduser()
        self._x = float(self.get_parameter("probe_x").value)
        self._y = float(self.get_parameter("probe_y").value)
        self._z = float(self.get_parameter("probe_z").value)
        self._yaw = float(self.get_parameter("probe_yaw").value)
        self._deadline = time.monotonic() + float(self.get_parameter("timeout_s").value)
        self._dynamic_speed = float(self.get_parameter("dynamic_command_speed_mps").value)
        self._dynamic_duration = float(self.get_parameter("dynamic_command_duration_s").value)
        self._dynamic_rate = float(self.get_parameter("dynamic_command_rate_hz").value)
        if self._dynamic_speed < 0.0 or self._dynamic_duration < 0.0 or self._dynamic_rate <= 0.0:
            raise ValueError("dynamic command speed/duration must be non-negative and rate positive")
        if not str(self._output):
            raise ValueError("output_path is required")

        self._injected = False
        self._dynamic_until = 0.0
        self._dynamic_command_count = 0
        self._finished = False
        self._evidence: dict[str, object] = {
            "schema_version": "sim09-contact-terminal-probe-1.0",
            "status": "RUNNING",
            "world_name": self._world,
            "robot_entity_name": self._robot,
            "probe_pose": [self._x, self._y, self._z, self._yaw],
            "episode_events": [],
            "contact_pairs": [],
        }
        event_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(String, str(self.get_parameter("episode_event_topic").value), self._on_event, event_qos)
        self.create_subscription(String, str(self.get_parameter("result_topic").value), self._on_result, event_qos)
        # ros_gz_bridge publishes contacts with sensor-data (best-effort) QoS.
        # A reliable subscription is incompatible and would silently invalidate
        # this test's contact evidence.
        self.create_subscription(
            Contacts, str(self.get_parameter("contact_topic").value),
            self._on_contact, qos_profile_sensor_data,
        )
        self._command_pub = self.create_publisher(
            Twist, str(self.get_parameter("command_topic").value), 10,
        )
        self.create_timer(0.20, self._check_timeout)
        self.create_timer(1.0 / self._dynamic_rate, self._publish_dynamic_command)

    def _on_event(self, message: String) -> None:
        if self._finished:
            return
        text = message.data
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            decoded = None
        if (self._expected_run_id and isinstance(decoded, dict)
                and decoded.get("run_id") != self._expected_run_id):
            return
        if self._expected_run_id and decoded is None:
            return
        events = self._evidence["episode_events"]
        assert isinstance(events, list)
        events.append({"receipt_monotonic_ns": time.monotonic_ns(), "text": text})
        self.get_logger().info(f"episode-event: {text}")
        if not self._injected and is_episode_started(text):
            self._inject_after_activation()
            return
        if self._injected and is_contact_terminal(text):
            self._finish("PASS_CONTACT_TERMINAL")
        elif self._injected and text.startswith("episode_ended "):
            self._finish("FAIL_NONCONTACT_TERMINAL")

    def _on_contact(self, message: Contacts) -> None:
        if self._finished or not self._injected:
            return
        pairs = self._evidence["contact_pairs"]
        assert isinstance(pairs, list)
        for contact in message.contacts:
            pairs.append({
                "receipt_monotonic_ns": time.monotonic_ns(),
                "collision1": contact.collision1.name,
                "collision2": contact.collision2.name,
            })

    def _on_result(self, message: String) -> None:
        if self._finished or not self._injected:
            return
        text = message.data
        results = self._evidence.setdefault("step_results", [])
        assert isinstance(results, list)
        results.append({"receipt_monotonic_ns": time.monotonic_ns(), "text": text})
        if is_contact_terminal(text):
            self._finish("PASS_CONTACT_TERMINAL")

    def _inject_after_activation(self) -> None:
        self._injected = True
        request = pose_vector_request(self._robot, self._x, self._y, self._z, self._yaw)
        reply = subprocess.run(
            ["gz", "service", "-s", f"/world/{self._world}/set_pose_vector",
             "--reqtype", "gz.msgs.Pose_V", "--reptype", "gz.msgs.Boolean",
             "--timeout", "1000", "--req", request],
            text=True, capture_output=True, timeout=3.0, check=False,
        )
        self._evidence["injection"] = {
            "returncode": reply.returncode,
            "stdout": reply.stdout.strip(), "stderr": reply.stderr.strip(),
            "request": request,
            "receipt_monotonic_ns": time.monotonic_ns(),
        }
        self.get_logger().info(
            "pose injection reply: "
            f"returncode={reply.returncode}; stdout={reply.stdout.strip()!r}; "
            f"stderr={reply.stderr.strip()!r}"
        )
        if reply.returncode != 0 or "data: true" not in reply.stdout:
            self._finish("FAIL_POSE_INJECTION")
            return
        pose_reply = subprocess.run(
            ["gz", "topic", "-e", "-t", f"/world/{self._world}/pose/info", "-n", "1"],
            text=True, capture_output=True, timeout=4.0, check=False,
        )
        self._evidence["pose_readback"] = {
            "returncode": pose_reply.returncode,
            "stdout": pose_reply.stdout.strip(), "stderr": pose_reply.stderr.strip(),
            "receipt_monotonic_ns": time.monotonic_ns(),
        }
        if self._dynamic_speed > 0.0 and self._dynamic_duration > 0.0:
            self._dynamic_until = time.monotonic() + self._dynamic_duration
            self._evidence["dynamic_command"] = {
                "linear_x_mps": self._dynamic_speed,
                "duration_s": self._dynamic_duration,
                "rate_hz": self._dynamic_rate,
                "started_monotonic_ns": time.monotonic_ns(),
            }

    def _publish_dynamic_command(self) -> None:
        if self._finished or not self._dynamic_until:
            return
        if time.monotonic() >= self._dynamic_until:
            self._dynamic_until = 0.0
            return
        command = Twist()
        command.linear.x = self._dynamic_speed
        self._command_pub.publish(command)
        self._dynamic_command_count += 1

    def _check_timeout(self) -> None:
        if not self._finished and time.monotonic() >= self._deadline:
            self._finish("FAIL_TIMEOUT")

    def _finish(self, status: str) -> None:
        if self._finished:
            return
        self._finished = True
        self._dynamic_until = 0.0
        self._evidence["status"] = status
        self._evidence["finished_monotonic_ns"] = time.monotonic_ns()
        self._evidence["dynamic_command_count"] = self._dynamic_command_count
        self._output.parent.mkdir(parents=True, exist_ok=True)
        self._output.write_text(json.dumps(self._evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        self.get_logger().info(f"contact-terminal probe {status}: {self._output}")
        rclpy.shutdown()


def main() -> None:
    rclpy.init()
    node = ContactTerminalProbe()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
