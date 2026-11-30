#!/usr/bin/env python3
"""Independent Gazebo-pose terminal authority with retried ROS messages."""
from __future__ import annotations

import json
from pathlib import Path
import site
import threading
import time

system_packages = Path("/usr/lib/python3/dist-packages")
if system_packages.is_dir():
    site.addsitedir(str(system_packages))
try:
    from gz.transport import Node as GazeboTransportNode
    from gz.msgs.pose_v_pb2 import Pose_V as GazeboPoseVector
except ModuleNotFoundError:
    from gz.transport13 import Node as GazeboTransportNode
    from gz.msgs10.pose_v_pb2 import Pose_V as GazeboPoseVector

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from terminal_authority_protocol import TerminalAuthorityProtocol


class TerminalAuthorityNode(Node):
    def __init__(self):
        super().__init__("qbot_terminal_authority")
        self.declare_parameter("world_name", "lab")
        self.declare_parameter("command_topic", "/qbot2e/terminal_authority/commands")
        self.declare_parameter("event_topic", "/qbot2e/terminal_authority/events")
        self.declare_parameter("retry_interval_s", 0.1)
        interval = float(self.get_parameter("retry_interval_s").value)
        if not 0 < interval < float("inf"):
            raise ValueError("retry_interval_s must be positive and finite")
        qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
        self._publisher = self.create_publisher(
            String, str(self.get_parameter("event_topic").value), qos)
        self._subscription = self.create_subscription(
            String, str(self.get_parameter("command_topic").value), self._on_command, qos)
        self._protocol = TerminalAuthorityProtocol(producer_id="gazebo-terminal-authority",
                                                   receiver_id="sim09-trainer")
        self._lock = threading.Lock()
        self._last_pose_error = "no fresh Gazebo pose received"
        self._fault = None
        self._transport = GazeboTransportNode()
        topic = f"/world/{self.get_parameter('world_name').value}/pose/info"
        if not self._transport.subscribe(GazeboPoseVector, topic, self._on_pose):
            raise RuntimeError(f"failed to subscribe to Gazebo pose stream {topic}")
        self._timer = self.create_timer(interval, self._retry)
        self.get_logger().info(f"Terminal authority subscribed to {topic}")

    def _publish(self, payload):
        message = String()
        message.data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self._publisher.publish(message)

    def _on_pose(self, message):
        with self._lock:
            try:
                self._protocol.observe_pose(message, receipt_monotonic_ns=time.monotonic_ns())
                self._last_pose_error = ""
            except (ValueError, AttributeError) as error:
                # A new or partial pose update can lack either entity. The
                # candidate remains pending until a valid pose or timeout.
                self._last_pose_error = f"{type(error).__name__}: {error}"

    def _on_command(self, message):
        try:
            payload = json.loads(message.data)
            if not isinstance(payload, dict) or set(payload) != {"kind", "data"}:
                raise ValueError("invalid authority command envelope")
            kind, data = payload["kind"], payload["data"]
            if not isinstance(data, dict):
                raise ValueError("authority command data must be an object")
            now = time.monotonic()
            with self._lock:
                if kind == "arm":
                    result = self._protocol.start(data, receipt_monotonic_ns=time.monotonic_ns())
                elif kind == "candidate":
                    result = self._protocol.propose(data, now=now)
                elif kind == "receipt":
                    result = self._protocol.acknowledge(data, now=now)
                elif kind == "commit":
                    result = self._protocol.commit(data)
                else:
                    raise ValueError("unknown authority command")
            if result is not None:
                self._publish(result)
        except (ValueError, TypeError, KeyError, RuntimeError, TimeoutError, json.JSONDecodeError) as error:
            self.get_logger().warning(f"Terminal authority rejected {type(error).__name__}: {error}")
            with self._lock:
                if self._protocol.failed and self._protocol.arm is not None:
                    self._fault = self._protocol._envelope(
                        "fault", reason=f"{type(error).__name__}: {error}",
                        last_pose_error=self._last_pose_error)
            if self._fault is not None:
                self._publish(self._fault)

    def _retry(self):
        try:
            with self._lock:
                result = self._fault if self._fault is not None else self._protocol.poll(now=time.monotonic())
            if result is not None:
                self._publish(result)
        except TimeoutError as error:
            with self._lock:
                self._fault = self._protocol._envelope(
                    "fault", reason=str(error), last_pose_error=self._last_pose_error)
            self._publish(self._fault)


def main():
    rclpy.init()
    node = None
    try:
        node = TerminalAuthorityNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
