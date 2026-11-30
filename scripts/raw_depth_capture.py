#!/usr/bin/env python3
"""ROS2 recorder for original depth payloads and exact 22-D observations."""

from __future__ import annotations

from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image

from qbot2e_sim.msg import QbotObservation
from raw_capture_core import RawDepthStore


def stamp_ns(header) -> int:
    return int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)


class RawDepthCaptureNode(Node):
    def __init__(self) -> None:
        super().__init__("qbot2e_raw_depth_capture")
        self.declare_parameter("depth_topic", "/qbot2e/depth/image_raw")
        self.declare_parameter("observation_topic", "/qbot2e/observation")
        self.declare_parameter("capture_directory", "")
        root = str(self.get_parameter("capture_directory").value).strip()
        if not root:
            raise ValueError("capture_directory must be explicit")
        self._store = RawDepthStore(Path(root))
        self.declare_parameter("depth_reliability", "best_effort")
        reliability_text = str(self.get_parameter("depth_reliability").value).strip().lower()
        if reliability_text not in {"best_effort", "reliable"}:
            raise ValueError("depth_reliability must be 'best_effort' or 'reliable'")
        depth_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=256,
            reliability=(
                ReliabilityPolicy.RELIABLE
                if reliability_text == "reliable"
                else ReliabilityPolicy.BEST_EFFORT
            ),
            durability=DurabilityPolicy.VOLATILE,
        )
        self.create_subscription(Image, str(self.get_parameter("depth_topic").value), self._on_depth, depth_qos)
        self.create_subscription(QbotObservation, str(self.get_parameter("observation_topic").value), self._on_observation, qos_profile_sensor_data)

    def _on_depth(self, message: Image) -> None:
        record = self._store.add_frame(
            stamp_ns=stamp_ns(message.header), encoding=message.encoding,
            height=int(message.height), width=int(message.width), step_bytes=int(message.step),
            frame_id_text=message.header.frame_id, payload=bytes(message.data),
            is_bigendian=int(message.is_bigendian),
        )
        self.get_logger().debug(f"captured {record['raw_depth_frame_id']}")

    def _on_observation(self, message: QbotObservation) -> None:
        record = self._store.add_observation(
            stamp_ns=stamp_ns(message.header), vector=[float(value) for value in message.vector],
            frame_id_text=message.header.frame_id,
        )
        if record["raw_depth_frame_id"] is None:
            self.get_logger().debug("observation pending exact source-timestamp depth frame")

    def destroy_node(self):
        unresolved = self._store.flush_unmatched()
        if unresolved:
            try:
                self.get_logger().warning(f"unmatched exact-source observations at shutdown: {unresolved}")
            except KeyboardInterrupt:
                pass
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = RawDepthCaptureNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except KeyboardInterrupt:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
