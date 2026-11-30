#!/usr/bin/env python3
"""Inspect bridged QBot 2e depth images without OpenCV or NumPy."""

from __future__ import annotations

from array import array
import math
import sys
from typing import Iterable

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class DepthDiagnostic(Node):
    """Report image metadata and sampled finite depth statistics."""

    def __init__(self) -> None:
        super().__init__("depth_diagnostic")

        self.declare_parameter("topic", "/qbot2e/depth/image_raw")
        self.declare_parameter("report_every_n_frames", 30)
        self.declare_parameter("maximum_samples", 5000)

        self._topic = str(self.get_parameter("topic").value)
        self._report_every = max(
            1, int(self.get_parameter("report_every_n_frames").value)
        )
        self._maximum_samples = max(
            1, int(self.get_parameter("maximum_samples").value)
        )
        self._frame_count = 0
        self._warned_encoding = False

        self.create_subscription(
            Image,
            self._topic,
            self._on_image,
            qos_profile_sensor_data,
        )
        self.get_logger().info(f"Waiting for depth images on {self._topic}")

    @staticmethod
    def _decode_values(message: Image) -> tuple[Iterable[float], float] | None:
        """Return raw depth values and the unit scale to metres."""
        encoding = message.encoding.upper()

        if encoding == "32FC1":
            values = array("f")
            values.frombytes(bytes(message.data))
            if bool(message.is_bigendian) != (sys.byteorder == "big"):
                values.byteswap()
            return values, 1.0

        if encoding in {"16UC1", "MONO16"}:
            values = array("H")
            values.frombytes(bytes(message.data))
            if bool(message.is_bigendian) != (sys.byteorder == "big"):
                values.byteswap()
            # Common depth-image convention: unsigned 16-bit millimetres.
            return values, 0.001

        return None

    def _on_image(self, message: Image) -> None:
        self._frame_count += 1
        if self._frame_count != 1 and self._frame_count % self._report_every != 0:
            return

        decoded = self._decode_values(message)
        if decoded is None:
            if not self._warned_encoding:
                self.get_logger().warning(
                    "Unsupported depth encoding %r; expected 32FC1 or 16UC1."
                    % message.encoding
                )
                self._warned_encoding = True
            return

        values, scale = decoded
        total_values = len(values)
        stride = max(1, total_values // self._maximum_samples)

        finite_depths = []
        for index in range(0, total_values, stride):
            depth_m = float(values[index]) * scale
            if math.isfinite(depth_m) and depth_m > 0.0:
                finite_depths.append(depth_m)

        sampled = (total_values + stride - 1) // stride
        valid_ratio = len(finite_depths) / sampled if sampled else 0.0

        if finite_depths:
            minimum = min(finite_depths)
            maximum = max(finite_depths)
            mean = sum(finite_depths) / len(finite_depths)
            stats = (
                f"sampled_min={minimum:.3f} m, "
                f"sampled_mean={mean:.3f} m, "
                f"sampled_max={maximum:.3f} m, "
                f"valid={100.0 * valid_ratio:.1f}%"
            )
        else:
            stats = "no finite positive depth samples"

        stamp = message.header.stamp
        self.get_logger().info(
            f"frame={self._frame_count}, stamp={stamp.sec}.{stamp.nanosec:09d}, "
            f"frame_id={message.header.frame_id!r}, "
            f"size={message.width}x{message.height}, "
            f"encoding={message.encoding}, step={message.step}, {stats}"
        )


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = DepthDiagnostic()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
