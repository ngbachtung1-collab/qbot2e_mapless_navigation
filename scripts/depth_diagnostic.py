#!/usr/bin/env python3
"""Inspect bridged QBot 2e depth images without OpenCV or NumPy."""

from __future__ import annotations

if __name__ == "__main__" and __file__.endswith("/raw_depth_capture.py"):
    from depth_diagnostic import raw_depth_main
    raw_depth_main()
    raise SystemExit

from array import array
from pathlib import Path
import math
import sys
from typing import Iterable

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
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


class Viewer(Node):
    """Show the camera's depth values without recording them."""

    def __init__(self):
        import threading

        super().__init__('qbot_live_depth_view')
        self.lock = threading.Lock()
        self.latest = None
        self.frames = 0
        self.sub = self.create_subscription(Image, '/qbot2e/depth/image_raw', self.receive, qos_profile_sensor_data)

    def receive(self, msg):
        import numpy as np

        if msg.encoding not in ('32FC1', '16UC1', 'mono16'):
            return
        dtype = np.dtype(('>' if msg.is_bigendian else '<') + ('f4' if msg.encoding == '32FC1' else 'u2'))
        row_bytes = msg.width * dtype.itemsize
        if msg.step < row_bytes or len(msg.data) < msg.height * msg.step:
            return
        arr = np.ndarray((msg.height, msg.width), dtype=dtype, buffer=bytes(msg.data),
                         strides=(msg.step, dtype.itemsize)).astype(np.float32)
        if msg.encoding != '32FC1':
            arr *= 0.001
        arr[(arr <= 0) | (~np.isfinite(arr))] = np.nan
        with self.lock:
            self.latest = arr
            self.frames += 1


def view_main():
    import threading
    import numpy as np
    import matplotlib

    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    rclpy.init()
    node = Viewer()
    worker = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    worker.start()
    fig, ax = plt.subplots()
    img = ax.imshow(np.full((480, 640), np.nan), cmap='turbo_r', vmin=0.15, vmax=6.0, interpolation='nearest')
    fig.colorbar(img, ax=ax, label='Depth (m)')
    ax.set_title('Live depth camera — waiting for frames')
    ax.set_xlabel('Image x (pixels)')
    ax.set_ylabel('Image y (pixels)')

    def refresh(_):
        with node.lock:
            frame, count = node.latest, node.frames
        if frame is not None:
            img.set_data(frame)
            ax.set_title(f'Live depth camera — frame {count}')
        return (img,)

    animation = FuncAnimation(fig, refresh, interval=150, cache_frame_data=False)
    try:
        plt.show()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        worker.join(timeout=1)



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
        from core.dataset import RawDepthStore
        from qbot2e_sim.msg import QbotObservation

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


def raw_depth_main() -> None:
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
    if len(sys.argv) > 1 and sys.argv[1] == "--view":
        sys.argv.pop(1)
        view_main()
    else:
        main()

elif __name__ == "raw_depth_capture":
    from depth_diagnostic import RawDepthCaptureNode, stamp_ns, raw_depth_main as main
    from core.dataset import RawDepthStore
    from qbot2e_sim.msg import QbotObservation
