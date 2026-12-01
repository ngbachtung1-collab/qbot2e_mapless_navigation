#!/usr/bin/env python3
"""Build and publish the 22-dimensional QBot local-navigation observation.

The node is intentionally safe to start before Gazebo spawns the robot.
Missing, stale, malformed, or unsupported input is reported explicitly and
causes only the current callback / publication cycle to be skipped. It never
terminates the process silently.
"""

from __future__ import annotations

if __name__ == "__main__" and __file__.endswith("/qbot_observation.py"):
    from core.observation import main
    main()
    raise SystemExit

import math
import json
from pathlib import Path
import site
import sys
import time
import traceback
from collections import deque
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose2D
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import Image

from qbot2e_sim.msg import QbotObservation
from dataclasses import dataclass
import threading


# Gazebo publishes the simulator's authoritative model pose on its transport
# graph.  It is available to native ROS 2 processes even when they run from a
# Python virtual environment that does not include Ubuntu's dist-packages.
_SYSTEM_DIST_PACKAGES = "/usr/lib/python3/dist-packages"
if __import__("os").path.isdir(_SYSTEM_DIST_PACKAGES):
    site.addsitedir(_SYSTEM_DIST_PACKAGES)
try:
    from gz.transport import Node as GazeboTransportNode
except ModuleNotFoundError:  # Gazebo Harmonic's versioned Python bindings.
    from gz.transport13 import Node as GazeboTransportNode
try:
    from gz.msgs.pose_v_pb2 import Pose_V as GazeboPoseVector
except ModuleNotFoundError:
    from gz.msgs10.pose_v_pb2 import Pose_V as GazeboPoseVector


SECTOR_COUNT = 18
VECTOR_SIZE = 22


def clamp(value: float, lower: float, upper: float) -> float:
    """Clamp one scalar to the closed interval [lower, upper]."""
    return max(lower, min(upper, value))


def wrap_to_pi(angle: float) -> float:
    """Wrap an angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """Return planar yaw after validating and normalizing the quaternion."""
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm < 1.0e-12:
        raise ValueError("Odometry contains an invalid zero-length quaternion.")

    x /= norm
    y /= norm
    z /= norm
    w /= norm

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


class QbotObservationNode(Node):
    """Fuse depth, goal geometry, and odometry into one 22-D observation."""

    def __init__(self) -> None:
        super().__init__("qbot_observation")

        # ROS interfaces.
        self.declare_parameter("depth_topic", "/qbot2e/depth/image_raw")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("gazebo_pose_topic", "")
        self.declare_parameter("gazebo_robot_entity_name", "qbot2e")
        self.declare_parameter("observation_topic", "/qbot2e/observation")
        self.declare_parameter("accepted_depth_topic", "")
        self.declare_parameter("pose_sync_evidence_path", "")
        self.declare_parameter("goal_topic", "/qbot2e/training_goal")
        self.declare_parameter("odom_origin_topic", "/qbot2e/episode_odom_origin")
        # Collection must not publish the default pre-scenario goal while the
        # handler is still delivering retained episode state.
        self.declare_parameter("require_episode_references", False)
        self.declare_parameter("observation_frame_id", "base_footprint")

        # Goal keeps the original Sim09 meaning: coordinates in the episode-local
        # frame used by the scenario and the visible Gazebo goal marker. Raw
        # DiffDrive odometry is rebased to this frame before goal geometry is built.
        self.declare_parameter("goal_x", 3.50)
        self.declare_parameter("goal_y", -3.50)

        # Depth processing. The retained vertical ROI excludes most sky / upper
        # background and the lower ground-dominated rows.
        self.declare_parameter("near_range_m", 0.50)
        self.declare_parameter("far_range_m", 6.00)
        self.declare_parameter("roi_top_fraction", 0.30)
        self.declare_parameter("roi_bottom_fraction", 0.60)
        self.declare_parameter("sector_percentile", 10.0)

        # Normalization limits.
        self.declare_parameter("maximum_goal_distance_m", math.sqrt(50.0))
        self.declare_parameter("maximum_linear_speed_mps", 0.50)
        self.declare_parameter("maximum_angular_speed_radps", 1.57)

        # Runtime behavior.
        self.declare_parameter("publish_rate_hz", 10.0)
        self.declare_parameter("maximum_input_age_s", 0.50)
        # A Gazebo reset can leave a few old camera frames in transport
        # queues.  Their header stamps belong to the pre-reset clock epoch
        # and are therefore ahead of the restarted /clock value.
        self.declare_parameter("maximum_depth_clock_lead_s", 0.25)
        self.declare_parameter("waiting_log_interval_s", 2.0)
        self.declare_parameter("log_every_n_published", 10)

        self._depth_topic = str(self.get_parameter("depth_topic").value)
        self._odom_topic = str(self.get_parameter("odom_topic").value)
        self._gazebo_pose_topic = str(
            self.get_parameter("gazebo_pose_topic").value
        ).strip()
        self._gazebo_robot_entity_name = str(
            self.get_parameter("gazebo_robot_entity_name").value
        ).strip()
        self._use_gazebo_world_pose = bool(self._gazebo_pose_topic)
        if self._use_gazebo_world_pose and not self._gazebo_robot_entity_name:
            raise ValueError("gazebo_robot_entity_name is required with gazebo_pose_topic")
        self._observation_topic = str(
            self.get_parameter("observation_topic").value
        )
        self._accepted_depth_topic = str(
            self.get_parameter("accepted_depth_topic").value
        ).strip()
        self._goal_topic = str(self.get_parameter("goal_topic").value)
        self._odom_origin_topic = str(self.get_parameter("odom_origin_topic").value)
        self._require_episode_references = bool(
            self.get_parameter("require_episode_references").value)
        self._frame_id = str(
            self.get_parameter("observation_frame_id").value
        )

        self._goal_x = float(self.get_parameter("goal_x").value)
        self._goal_y = float(self.get_parameter("goal_y").value)

        self._near = float(self.get_parameter("near_range_m").value)
        self._far = float(self.get_parameter("far_range_m").value)
        self._roi_top = float(self.get_parameter("roi_top_fraction").value)
        self._roi_bottom = float(
            self.get_parameter("roi_bottom_fraction").value
        )
        self._percentile = float(
            self.get_parameter("sector_percentile").value
        )

        self._max_goal_distance = float(
            self.get_parameter("maximum_goal_distance_m").value
        )
        self._max_linear_speed = float(
            self.get_parameter("maximum_linear_speed_mps").value
        )
        self._max_angular_speed = float(
            self.get_parameter("maximum_angular_speed_radps").value
        )

        self._publish_rate = float(
            self.get_parameter("publish_rate_hz").value
        )
        self._maximum_input_age = float(
            self.get_parameter("maximum_input_age_s").value
        )
        self._maximum_depth_clock_lead_ns = int(
            float(self.get_parameter("maximum_depth_clock_lead_s").value) * 1_000_000_000)
        self._waiting_log_interval = float(
            self.get_parameter("waiting_log_interval_s").value
        )
        self._log_every = max(
            1,
            int(self.get_parameter("log_every_n_published").value),
        )

        self._validate_parameters()

        # Latest valid depth state.
        self._latest_sectors: Optional[np.ndarray] = None
        self._latest_depth_receive_time: Optional[float] = None
        self._latest_depth_stamp = None
        self._latest_depth_message: Optional[Image] = None
        self._pending_depth_frames = deque(maxlen=32)
        self._depth_pose_sync = DepthPoseSync()
        evidence_text = str(self.get_parameter("pose_sync_evidence_path").value).strip()
        self._pose_sync_evidence_path = Path(evidence_text).expanduser() if evidence_text else None
        if self._pose_sync_evidence_path is not None:
            self._pose_sync_evidence_path.parent.mkdir(parents=True, exist_ok=True)
        self._last_published_depth_stamp_ns: Optional[int] = None
        self._last_accepted_depth_stamp_ns: Optional[int] = None
        self._last_depth_clock_ns: Optional[int] = None
        self._depth_frame_count = 0
        self._depth_rejected_count = 0
        self._depth_metadata_logged = False
        self._last_empty_sector_count: Optional[int] = None

        # Latest valid odometry state.
        self._robot_x: Optional[float] = None
        self._robot_y: Optional[float] = None
        self._robot_yaw: Optional[float] = None
        # In a certified expert scene this is a direct simulator pose, not
        # integrated wheel odometry.  It avoids declaring success from a stale
        # DiffDrive estimate after a model-pose correction or reset.
        self._gazebo_robot_x: Optional[float] = None
        self._gazebo_robot_y: Optional[float] = None
        self._gazebo_robot_yaw: Optional[float] = None
        self._latest_gazebo_pose_receive_time: Optional[float] = None
        # Raw DiffDrive odometry may continue across Gazebo resets. The episode
        # manager publishes the fresh post-reset odometry origin. Goal state
        # remains in the old episode-local coordinates; only robot pose is rebased.
        self._odom_origin_x = 0.0
        self._odom_origin_y = 0.0
        self._odom_origin_yaw = 0.0
        self._odom_origin_received = False
        self._goal_received = False
        self._linear_velocity: Optional[float] = None
        self._angular_velocity: Optional[float] = None
        self._latest_odom_receive_time: Optional[float] = None
        self._odom_message_count = 0
        self._odom_rejected_count = 0

        # Publication / readiness state.
        self._published_count = 0
        self._last_wait_signature = ""
        self._last_wait_log_time = 0.0
        self._observation_ready = False

        # Keep explicit references to ROS entities.
        self._depth_subscription = self.create_subscription(
            Image,
            self._depth_topic,
            self._on_depth,
            qos_profile_sensor_data,
        )
        self._odom_subscription = self.create_subscription(
            Odometry,
            self._odom_topic,
            self._on_odom,
            qos_profile_sensor_data,
        )
        self._gazebo_transport_node = None
        if self._use_gazebo_world_pose:
            self._gazebo_transport_node = GazeboTransportNode()
            subscribed = self._gazebo_transport_node.subscribe(
                GazeboPoseVector, self._gazebo_pose_topic, self._on_gazebo_pose
            )
            if subscribed is False:
                raise RuntimeError(
                    f"unable to subscribe to Gazebo pose topic {self._gazebo_pose_topic}"
                )
        goal_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._goal_subscription = self.create_subscription(
            Point,
            self._goal_topic,
            self._on_goal,
            goal_qos,
        )
        self._odom_origin_subscription = self.create_subscription(
            Pose2D,
            self._odom_origin_topic,
            self._on_odom_origin,
            goal_qos,
        )
        self._publisher = self.create_publisher(
            QbotObservation,
            self._observation_topic,
            10,
        )
        reliable_depth_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=16,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._accepted_depth_publisher = (
            self.create_publisher(Image, self._accepted_depth_topic, reliable_depth_qos)
            if self._accepted_depth_topic
            else None
        )
        self._publish_timer = self.create_timer(
            1.0 / self._publish_rate,
            self._publish_observation_guarded,
        )

        self._log(
            "info",
            "startup",
            "observation-node",
            "ready",
            (
                f"depth={self._depth_topic}, odom={self._odom_topic}, goal_topic={self._goal_topic}, "
                f"odom_origin_topic={self._odom_origin_topic}, output={self._observation_topic}, "
                f"pose_source={'GAZEBO_WORLD' if self._use_gazebo_world_pose else 'ODOMETRY'}, "
                f"goal=({self._goal_x:.2f}, {self._goal_y:.2f}) m, "
                f"ROI=[{self._roi_top:.2f}, {self._roi_bottom:.2f}), "
                f"rate={self._publish_rate:.1f} Hz"
            ),
        )
        self._log(
            "warning",
            "pub-sub",
            "depth+odom",
            "waiting",
            "Node is alive and will wait for valid depth and odometry data.",
        )

    def _log(
        self,
        level: str,
        subsystem: str,
        channel: str,
        event: str,
        message: str,
    ) -> None:
        """Emit one consistently searchable context-wrapped ROS log.

        Each severity is called from a different source line.  rclpy associates
        logging call sites with a fixed severity, so routing several severities
        through one dynamic ``method(text)`` line raises:
        ``ValueError: Logger severity cannot be changed between calls.``
        """
        text = f"[{subsystem}][{channel}][{event}] {message}"
        logger = self.get_logger()

        if level == "debug":
            logger.debug(text)
        elif level == "info":
            logger.info(text)
        elif level in {"warning", "warn"}:
            logger.warning(text)
        elif level == "error":
            logger.error(text)
        elif level in {"fatal", "critical"}:
            logger.fatal(text)
        else:
            logger.error(
                f"[logging][{channel}][error] Unsupported log level "
                f"{level!r}: {message}"
            )

    def _log_exception(
        self,
        subsystem: str,
        channel: str,
        event: str,
        error: BaseException,
    ) -> None:
        """Log an exception and its traceback on one searchable line."""
        trace = " | ".join(
            line.strip()
            for line in traceback.format_exception(
                type(error), error, error.__traceback__
            )
            if line.strip()
        )
        self._log(
            "error",
            subsystem,
            channel,
            event,
            f"{type(error).__name__}: {error}; traceback={trace}",
        )

    def _validate_parameters(self) -> None:
        errors: list[str] = []

        if not 0.0 <= self._roi_top < self._roi_bottom <= 1.0:
            errors.append("0 <= roi_top_fraction < roi_bottom_fraction <= 1")
        if not 0.0 <= self._percentile <= 100.0:
            errors.append("sector_percentile must be in [0, 100]")
        if not 0.0 < self._near < self._far:
            errors.append("0 < near_range_m < far_range_m")
        if self._max_goal_distance <= 0.0:
            errors.append("maximum_goal_distance_m must be positive")
        if self._max_linear_speed <= 0.0:
            errors.append("maximum_linear_speed_mps must be positive")
        if self._max_angular_speed <= 0.0:
            errors.append("maximum_angular_speed_radps must be positive")
        if self._publish_rate <= 0.0:
            errors.append("publish_rate_hz must be positive")
        if self._maximum_input_age <= 0.0:
            errors.append("maximum_input_age_s must be positive")
        if self._maximum_depth_clock_lead_ns < 0:
            errors.append("maximum_depth_clock_lead_s must be nonnegative")
        if self._waiting_log_interval <= 0.0:
            errors.append("waiting_log_interval_s must be positive")

        if errors:
            raise ValueError("; ".join(errors))

    @staticmethod
    def _decode_depth_image(
        message: Image,
    ) -> tuple[np.ndarray, str, float]:
        """Decode a ROS depth image into metres.

        Returns:
            depth_m: Native-endian float32 array in metres.
            raw_unit: Human-readable raw unit label.
            scale_to_m: Scale applied to raw values.
        """
        encoding = message.encoding.strip().upper()

        if encoding == "32FC1":
            bytes_per_pixel = 4
            dtype = np.dtype(">f4" if message.is_bigendian else "<f4")
            raw_unit = "m"
            scale_to_m = 1.0
        elif encoding in {"16UC1", "MONO16"}:
            bytes_per_pixel = 2
            dtype = np.dtype(">u2" if message.is_bigendian else "<u2")
            raw_unit = "mm"
            scale_to_m = 0.001
        else:
            raise ValueError(
                f"Unsupported encoding {message.encoding!r}; expected "
                "32FC1 (raw metres) or 16UC1/MONO16 (raw millimetres)."
            )

        if message.width <= 0 or message.height <= 0:
            raise ValueError(
                f"Invalid image size {message.width}x{message.height}."
            )
        if message.step < message.width * bytes_per_pixel:
            raise ValueError(
                f"row step={message.step} B is smaller than the required "
                f"{message.width * bytes_per_pixel} B"
            )
        if message.step % bytes_per_pixel != 0:
            raise ValueError(
                f"row step={message.step} B is not aligned to "
                f"{bytes_per_pixel}-byte pixels"
            )

        required_bytes = message.step * message.height
        actual_bytes = len(message.data)
        if actual_bytes < required_bytes:
            raise ValueError(
                f"data buffer has {actual_bytes} B, but metadata requires "
                f"{required_bytes} B"
            )

        elements_per_row = message.step // bytes_per_pixel
        element_count = elements_per_row * message.height
        raw = np.frombuffer(
            memoryview(message.data),
            dtype=dtype,
            count=element_count,
        )
        raw = raw.reshape(message.height, elements_per_row)
        raw = raw[:, : message.width]

        # Copy into native-endian float32 so later arithmetic is predictable.
        depth_m = raw.astype(np.float32, copy=True)
        if scale_to_m != 1.0:
            depth_m *= np.float32(scale_to_m)

        return depth_m, raw_unit, scale_to_m

    def _reduce_depth_to_sectors(
        self,
        depth_m: np.ndarray,
    ) -> tuple[np.ndarray, int, int, int, float]:
        """Crop the vertical ROI and return 18 normalized clearances."""
        if depth_m.ndim != 2:
            raise ValueError(f"Depth array must be 2-D, got shape={depth_m.shape}.")

        height, width = depth_m.shape
        if width < SECTOR_COUNT:
            raise ValueError(
                f"Depth width={width} is smaller than sector_count={SECTOR_COUNT}."
            )

        top = int(math.floor(self._roi_top * height))
        bottom = int(math.ceil(self._roi_bottom * height))
        bottom = min(height, max(top + 1, bottom))
        roi = depth_m[top:bottom, :]

        valid_roi = (
            np.isfinite(roi)
            & (roi >= self._near)
            & (roi <= self._far)
        )
        valid_ratio = float(np.count_nonzero(valid_roi) / roi.size)

        normalized = np.empty(SECTOR_COUNT, dtype=np.float32)
        empty_sector_count = 0

        for index, sector in enumerate(
            np.array_split(roi, SECTOR_COUNT, axis=1)
        ):
            valid = sector[
                np.isfinite(sector)
                & (sector >= self._near)
                & (sector <= self._far)
            ]

            if valid.size == 0:
                empty_sector_count += 1
                distance_m = self._far
            else:
                distance_m = float(np.percentile(valid, self._percentile))

            clearance = (distance_m - self._near) / (self._far - self._near)
            normalized[index] = np.float32(clamp(clearance, 0.0, 1.0))

        return normalized, top, bottom, empty_sector_count, valid_ratio

    def _on_depth(self, message: Image) -> None:
        """Accept one valid depth frame; reject bad frames without exiting."""
        try:
            stamp_ns = (int(message.header.stamp.sec) * 1_000_000_000
                        + int(message.header.stamp.nanosec))
            clock_ns = self.get_clock().now().nanoseconds
            if self._last_depth_clock_ns is not None and clock_ns < self._last_depth_clock_ns:
                # Full world reset starts a new simulation-time epoch even if
                # the durable odometry-origin coordinates are unchanged.
                self._last_accepted_depth_stamp_ns = None
                self._last_published_depth_stamp_ns = None
                self._pending_depth_frames.clear()
                self._depth_pose_sync.clear()
                self._log("info", "sensor", "depth", "clock-reset",
                          f"simulation clock moved backward: {self._last_depth_clock_ns} -> {clock_ns}")
            self._last_depth_clock_ns = clock_ns
            if stamp_ns > clock_ns + self._maximum_depth_clock_lead_ns:
                self._log(
                    "warning", "sensor", "depth", "rejected",
                    f"future source stamp={stamp_ns}; clock={clock_ns}; likely pre-reset backlog",
                )
                return
            if (self._last_accepted_depth_stamp_ns is not None
                    and stamp_ns <= self._last_accepted_depth_stamp_ns):
                self._log(
                    "warning", "sensor", "depth", "rejected",
                    f"non-monotonic source stamp={stamp_ns}; "
                    f"last={self._last_accepted_depth_stamp_ns}",
                )
                return
            depth_m, raw_unit, scale_to_m = self._decode_depth_image(message)
            (
                sectors,
                roi_top_row,
                roi_bottom_row,
                empty_sector_count,
                valid_ratio,
            ) = self._reduce_depth_to_sectors(depth_m)

            self._latest_sectors = sectors
            self._latest_depth_receive_time = time.monotonic()
            self._latest_depth_stamp = message.header.stamp
            self._latest_depth_message = message
            if self._use_gazebo_world_pose:
                self._pending_depth_frames.append((stamp_ns, message, sectors.copy(), self._latest_depth_receive_time))
            self._last_accepted_depth_stamp_ns = stamp_ns
            self._depth_frame_count += 1

            if not self._depth_metadata_logged:
                finite = depth_m[np.isfinite(depth_m)]
                finite_min = float(np.min(finite)) if finite.size else math.nan
                finite_max = float(np.max(finite)) if finite.size else math.nan
                self._log(
                    "info",
                    "sensor",
                    "depth",
                    "units",
                    (
                        f"encoding={message.encoding}, raw_unit={raw_unit}, "
                        f"scale_to_m={scale_to_m:g}, internal_unit=m, "
                        f"shape={message.width}x{message.height}, "
                        f"step={message.step} B, finite_range="
                        f"[{finite_min:.3f}, {finite_max:.3f}] m"
                    ),
                )
                self._log(
                    "info",
                    "sensor",
                    "depth",
                    "roi",
                    (
                        f"retained_rows=[{roi_top_row}, {roi_bottom_row}), "
                        f"retained_height={roi_bottom_row - roi_top_row}, "
                        f"valid_ratio={valid_ratio:.3f}"
                    ),
                )
                self._depth_metadata_logged = True

            if self._depth_frame_count == 1:
                self._log(
                    "info",
                    "pub-sub",
                    "depth",
                    "received",
                    "First valid depth frame accepted.",
                )

            if empty_sector_count != self._last_empty_sector_count:
                level = "warning" if empty_sector_count > 0 else "info"
                event = "partial" if empty_sector_count > 0 else "valid"
                self._log(
                    level,
                    "sensor",
                    "depth-sectors",
                    event,
                    (
                        f"empty_sectors={empty_sector_count}/{SECTOR_COUNT}; "
                        "empty sectors are assigned far-range clearance"
                    ),
                )
                self._last_empty_sector_count = empty_sector_count

        except Exception as error:  # Keep the ROS process alive.
            self._depth_rejected_count += 1
            self._log_exception("pub-sub", "depth", "error", error)
            self._log(
                "warning",
                "pub-sub",
                "depth",
                "skipped",
                (
                    f"Rejected frame count={self._depth_rejected_count}; "
                    "the node remains active and waits for the next frame."
                ),
            )
            return

    def _on_goal(self, message: Point) -> None:
        """Update the episode goal without restarting the observation node."""
        try:
            x = float(message.x)
            y = float(message.y)
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("Training goal contains NaN or infinity")
            self._goal_x = x
            self._goal_y = y
            self._goal_received = True
            self._log(
                "info",
                "pub-sub",
                "training-goal",
                "received",
                f"goal=({x:.3f}, {y:.3f}) m in "
                f"{'Gazebo world' if self._use_gazebo_world_pose else 'episode-local'} frame",
            )
        except Exception as error:
            self._log_exception("pub-sub", "training-goal", "error", error)

    def _on_odom_origin(self, message: Pose2D) -> None:
        """Receive the raw-odom pose that defines episode-local (0, 0, 0)."""
        try:
            x = float(message.x)
            y = float(message.y)
            yaw = float(message.theta)
            if not all(math.isfinite(value) for value in (x, y, yaw)):
                raise ValueError("Episode odometry origin contains NaN or infinity")
            previous_origin = (
                self._odom_origin_x, self._odom_origin_y, self._odom_origin_yaw)
            if (self._odom_origin_received
                    and (x, y, yaw) == previous_origin):
                # The reference topics are durable.  A reconnect can replay
                # the unchanged origin; it is not a new reset and must not
                # permit the current depth frame to be published twice.
                self._log("debug", "pub-sub", "odom-origin", "duplicate",
                          "ignored unchanged durable origin announcement")
                return
            self._odom_origin_x = x
            self._odom_origin_y = y
            self._odom_origin_yaw = yaw
            self._odom_origin_received = True
            # The handler publishes this only after it has reset Gazebo.  A
            # new source-time epoch may now start at a lower timestamp.
            self._last_accepted_depth_stamp_ns = None
            self._last_published_depth_stamp_ns = None
            self._pending_depth_frames.clear()
            self._depth_pose_sync.clear()
            self._log(
                "info",
                "pub-sub",
                "odom-origin",
                "received",
                (
                    f"raw origin=({x:.3f}, {y:.3f}, {yaw:.3f}); "
                    "goal state remains in original episode-local coordinates"
                ),
            )
        except Exception as error:
            self._log_exception("pub-sub", "odom-origin", "error", error)

    def _episode_local_robot_pose(self) -> tuple[float, float, float]:
        """Rebase raw wheel odometry without changing the goal representation."""
        if self._use_gazebo_world_pose:
            assert self._gazebo_robot_x is not None
            assert self._gazebo_robot_y is not None
            assert self._gazebo_robot_yaw is not None
            # Materialized scenario start/goal poses and the goal marker are
            # world coordinates.  Compare like with like; do not apply the
            # raw-odometry origin to a direct Gazebo world pose.
            return (self._gazebo_robot_x, self._gazebo_robot_y,
                    self._gazebo_robot_yaw)
        assert self._robot_x is not None
        assert self._robot_y is not None
        assert self._robot_yaw is not None

        # Before the first episode-origin message, preserve original Sim09
        # behavior. During training the reset gate will not activate an episode
        # until a fresh origin has been published.
        if not self._odom_origin_received:
            return self._robot_x, self._robot_y, self._robot_yaw

        dx = self._robot_x - self._odom_origin_x
        dy = self._robot_y - self._odom_origin_y
        c = math.cos(self._odom_origin_yaw)
        ss = math.sin(self._odom_origin_yaw)
        x_local = c * dx + ss * dy
        y_local = -ss * dx + c * dy
        yaw_local = wrap_to_pi(self._robot_yaw - self._odom_origin_yaw)
        return x_local, y_local, yaw_local

    def _on_odom(self, message: Odometry) -> None:
        """Accept one valid odometry sample; reject bad samples without exiting."""
        try:
            position = message.pose.pose.position
            orientation = message.pose.pose.orientation
            twist = message.twist.twist

            values = {
                "position.x": float(position.x),
                "position.y": float(position.y),
                "orientation.x": float(orientation.x),
                "orientation.y": float(orientation.y),
                "orientation.z": float(orientation.z),
                "orientation.w": float(orientation.w),
                "twist.linear.x": float(twist.linear.x),
                "twist.angular.z": float(twist.angular.z),
            }
            non_finite = [
                name for name, value in values.items() if not math.isfinite(value)
            ]
            if non_finite:
                raise ValueError(
                    "Non-finite odometry fields: " + ", ".join(non_finite)
                )

            yaw = yaw_from_quaternion(
                values["orientation.x"],
                values["orientation.y"],
                values["orientation.z"],
                values["orientation.w"],
            )

            if not self._use_gazebo_world_pose:
                self._robot_x = values["position.x"]
                self._robot_y = values["position.y"]
                self._robot_yaw = yaw
            self._linear_velocity = values["twist.linear.x"]
            self._angular_velocity = values["twist.angular.z"]
            self._latest_odom_receive_time = time.monotonic()
            self._odom_message_count += 1

            if self._odom_message_count == 1:
                self._log(
                    "info",
                    "pub-sub",
                    "odom",
                    "received",
                    (
                        f"First valid odometry sample accepted: "
                        f"x={values['position.x']:.3f} m, y={values['position.y']:.3f} m, "
                        f"yaw={yaw:.3f} rad"
                    ),
                )

        except Exception as error:  # Keep the ROS process alive.
            self._odom_rejected_count += 1
            self._log_exception("pub-sub", "odom", "error", error)
            self._log(
                "warning",
                "pub-sub",
                "odom",
                "skipped",
                (
                    f"Rejected sample count={self._odom_rejected_count}; "
                    "the node remains active and waits for the next sample."
                ),
            )
            return

    def _on_gazebo_pose(self, message: GazeboPoseVector) -> None:
        """Accept the live world pose of this node's robot entity.

        Pose_V includes static scene entities as well as the robot.  The name
        check prevents a marker or obstacle pose from being mistaken for the
        robot.  Invalid samples leave the last known good pose intact.
        """
        try:
            pose = next(
                (item for item in message.pose
                 if item.name == self._gazebo_robot_entity_name),
                None,
            )
            if pose is None:
                return
            values = (float(pose.position.x), float(pose.position.y),
                      float(pose.orientation.x), float(pose.orientation.y),
                      float(pose.orientation.z), float(pose.orientation.w))
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Gazebo pose contains NaN or infinity")
            self._gazebo_robot_x, self._gazebo_robot_y = values[:2]
            self._gazebo_robot_yaw = yaw_from_quaternion(*values[2:])
            self._latest_gazebo_pose_receive_time = time.monotonic()
            stamp = message.header.stamp
            self._depth_pose_sync.add(int(stamp.sec) * 1_000_000_000 + int(stamp.nsec),
                                      self._gazebo_robot_x, self._gazebo_robot_y,
                                      self._gazebo_robot_yaw, self._latest_gazebo_pose_receive_time)
        except Exception as error:
            self._log_exception("gazebo-transport", "pose", "error", error)

    def _readiness_problem(self) -> Optional[tuple[str, str]]:
        """Return (channel, reason) when input is missing or stale."""
        now = time.monotonic()
        missing: list[str] = []

        if self._latest_sectors is None or self._latest_depth_receive_time is None:
            missing.append("depth")
        position_missing = (
            self._gazebo_robot_x is None
            or self._gazebo_robot_y is None
            or self._gazebo_robot_yaw is None
            or self._latest_gazebo_pose_receive_time is None
        ) if self._use_gazebo_world_pose else (
            self._robot_x is None
            or self._robot_y is None
            or self._robot_yaw is None
        )
        if (
            position_missing
            or self._linear_velocity is None
            or self._angular_velocity is None
            or self._latest_odom_receive_time is None
        ):
            missing.append("odom")

        if missing:
            channel = "+".join(missing)
            reason = (
                f"missing={','.join(missing)}; "
                f"depth_publishers={self.count_publishers(self._depth_topic)}, "
                f"odom_publishers={self.count_publishers(self._odom_topic)}"
            )
            return channel, reason

        if self._require_episode_references:
            references_missing: list[str] = []
            if not self._goal_received:
                references_missing.append("episode_goal")
            if not self._odom_origin_received:
                references_missing.append("episode_odom_origin")
            if references_missing:
                return "episode-references", (
                    "waiting_for=" + ",".join(references_missing)
                )

        assert self._latest_depth_receive_time is not None
        assert self._latest_odom_receive_time is not None

        depth_age = now - self._latest_depth_receive_time
        odom_age = now - self._latest_odom_receive_time
        pose_age = (now - self._latest_gazebo_pose_receive_time
                    if self._use_gazebo_world_pose else 0.0)
        stale: list[str] = []
        if depth_age > self._maximum_input_age:
            stale.append(f"depth_age={depth_age:.3f}s")
        if odom_age > self._maximum_input_age:
            stale.append(f"odom_age={odom_age:.3f}s")
        if self._use_gazebo_world_pose and pose_age > self._maximum_input_age:
            stale.append(f"gazebo_pose_age={pose_age:.3f}s")

        if stale:
            labels = [item.split("_", 1)[0] for item in stale]
            return "+".join(labels), (
                f"stale={','.join(stale)}; "
                f"limit={self._maximum_input_age:.3f}s"
            )

        return None

    def _report_waiting(self, channel: str, reason: str) -> None:
        """Log a changed waiting reason immediately and repeat it periodically."""
        now = time.monotonic()
        signature = f"{channel}|{reason}"
        changed = signature != self._last_wait_signature
        interval_elapsed = (
            now - self._last_wait_log_time >= self._waiting_log_interval
        )

        if changed or interval_elapsed:
            self._log(
                "warning",
                "pub-sub",
                channel,
                "waiting",
                reason,
            )
            self._last_wait_signature = signature
            self._last_wait_log_time = now

    def _publish_observation_guarded(self) -> None:
        """Prevent an unexpected timer exception from terminating rclpy.spin."""
        try:
            self._publish_observation()
        except Exception as error:
            self._log_exception("state", "observation", "error", error)
            self._log(
                "warning",
                "state",
                "observation",
                "skipped",
                "Current publication cycle was skipped; the node remains active.",
            )

    def _publish_observation(self) -> None:
        problem = self._readiness_problem()
        if problem is not None:
            channel, reason = problem
            if self._observation_ready:
                self._log(
                    "warning",
                    "state",
                    "observation",
                    "degraded",
                    reason,
                )
                self._observation_ready = False
            self._report_waiting(channel, reason)
            return

        if not self._observation_ready:
            self._log(
                "info",
                "state",
                "observation",
                "ready",
                "Depth and odometry are valid and fresh; publishing begins.",
            )
            self._observation_ready = True
            self._last_wait_signature = ""

        assert self._latest_sectors is not None
        if self._use_gazebo_world_pose:
            assert self._gazebo_robot_x is not None
            assert self._gazebo_robot_y is not None
            assert self._gazebo_robot_yaw is not None
        else:
            assert self._robot_x is not None
            assert self._robot_y is not None
            assert self._robot_yaw is not None
        assert self._linear_velocity is not None
        assert self._angular_velocity is not None
        assert self._latest_depth_stamp is not None
        assert self._latest_depth_message is not None

        source_depth = self._latest_depth_message
        source_sectors = self._latest_sectors
        matched_pose = None
        if self._use_gazebo_world_pose:
            now = time.monotonic()
            for stamp_ns, frame, sectors, receipt in reversed(self._pending_depth_frames):
                if (self._last_published_depth_stamp_ns is not None and
                        stamp_ns <= self._last_published_depth_stamp_ns):
                    break
                if now - receipt > self._maximum_input_age:
                    continue
                matched_pose = self._depth_pose_sync.match(
                    stamp_ns, now=now, maximum_age_s=self._maximum_input_age)
                if matched_pose is not None:
                    source_depth, source_sectors = frame, sectors
                    break
            if matched_pose is None:
                self._report_waiting("depth-pose-sync", "waiting for Gazebo poses bracketing an unpublished depth frame")
                return
        depth_stamp_ns = (int(source_depth.header.stamp.sec) * 1_000_000_000
                          + int(source_depth.header.stamp.nanosec))
        if depth_stamp_ns == self._last_published_depth_stamp_ns:
            # The timer may run faster than the camera or between camera
            # updates. A repeated sensor frame is not a new chronological
            # observation and must not form a false one-step transition.
            return

        # IMPORTANT: keep the goal exactly as old Sim09 represented it.
        # The scenario goal and visible marker are both episode-local. We fix
        # continuous /odom by rebasing the ROBOT pose, rather than transforming
        # the goal into raw odometry coordinates.
        robot_x_local, robot_y_local, robot_yaw_local = self._episode_local_robot_pose()
        if matched_pose is not None:
            robot_x_local, robot_y_local, robot_yaw_local = matched_pose.x, matched_pose.y, matched_pose.yaw
        delta_x = self._goal_x - robot_x_local
        delta_y = self._goal_y - robot_y_local
        goal_distance = math.hypot(delta_x, delta_y)
        goal_bearing = math.atan2(delta_y, delta_x)
        goal_angle = wrap_to_pi(goal_bearing - robot_yaw_local)

        goal_distance_normalized = clamp(
            goal_distance / self._max_goal_distance,
            0.0,
            1.0,
        )
        goal_angle_normalized = clamp(goal_angle / math.pi, -1.0, 1.0)
        linear_velocity_normalized = clamp(
            self._linear_velocity / self._max_linear_speed,
            -1.0,
            1.0,
        )
        angular_velocity_normalized = clamp(
            self._angular_velocity / self._max_angular_speed,
            -1.0,
            1.0,
        )

        depth_values = [float(value) for value in source_sectors]
        vector = depth_values + [
            float(goal_distance_normalized),
            float(goal_angle_normalized),
            float(linear_velocity_normalized),
            float(angular_velocity_normalized),
        ]
        if len(vector) != VECTOR_SIZE:
            raise RuntimeError(
                f"Observation has {len(vector)} values; expected {VECTOR_SIZE}."
            )

        message = QbotObservation()
        # The observation is derived from this raw sensor frame; preserve its
        # original source timestamp rather than replacing it with timer time.
        message.header.stamp = source_depth.header.stamp
        message.header.frame_id = self._frame_id
        message.depth_sectors = depth_values
        message.goal_distance_m = float(goal_distance)
        message.goal_distance_normalized = float(goal_distance_normalized)
        message.goal_angle_rad = float(goal_angle)
        message.goal_angle_normalized = float(goal_angle_normalized)
        message.linear_velocity_mps = float(self._linear_velocity)
        message.linear_velocity_normalized = float(linear_velocity_normalized)
        message.angular_velocity_radps = float(self._angular_velocity)
        message.angular_velocity_normalized = float(
            angular_velocity_normalized
        )
        message.vector = vector
        if matched_pose is not None and self._pose_sync_evidence_path is not None:
            evidence = {
                "schema_version": "depth-bracketed-gazebo-pose-1.0",
                "depth_source_stamp_ns": depth_stamp_ns,
                "pose_before_stamp_ns": matched_pose.before_ns,
                "pose_after_stamp_ns": matched_pose.after_ns,
                "robot_world_pose": [matched_pose.x, matched_pose.y, matched_pose.yaw],
                "goal_world_xy": [self._goal_x, self._goal_y],
                "goal_distance_m": goal_distance,
            }
            with self._pose_sync_evidence_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True, allow_nan=False) + "\n")

        # When capture is enabled, publish the exact accepted source image on a
        # reliable additive topic before its derived observation.  The raw
        # recorder therefore cannot bind an observation to a different
        # best-effort subscriber's incomplete view of the camera stream.
        if self._accepted_depth_publisher is not None:
            self._accepted_depth_publisher.publish(source_depth)
        self._publisher.publish(message)
        self._last_published_depth_stamp_ns = depth_stamp_ns
        self._published_count += 1

        if (
            self._published_count == 1
            or self._published_count % self._log_every == 0
        ):
            nearest_index = int(np.argmin(source_sectors))
            nearest_clearance = float(source_sectors[nearest_index])
            self._log(
                "info",
                "pub-sub",
                "observation",
                "published",
                (
                    f"count={self._published_count}, vector_size={len(vector)}, "
                    f"goal_distance={goal_distance:.3f} m, "
                    f"goal_angle={goal_angle:.3f} rad, "
                    f"linear_velocity={self._linear_velocity:.3f} m/s, "
                    f"angular_velocity={self._angular_velocity:.3f} rad/s, "
                    f"nearest_sector={nearest_index}, "
                    f"clearance_normalized={nearest_clearance:.3f}"
                ),
            )


def main(args: Optional[list[str]] = None) -> None:
    """Start the node and distinguish normal ROS shutdown from real faults."""
    print(
        "[process][qbot-observation][starting] Python process entered main().",
        flush=True,
    )

    node: Optional[QbotObservationNode] = None
    initialized = False
    exit_code = 0

    try:
        rclpy.init(args=args)
        initialized = True

        node = QbotObservationNode()
        node._log(
            "info",
            "process",
            "executor",
            "spinning",
            "Entering rclpy.spin(); the process remains alive until shutdown.",
        )
        rclpy.spin(node)

        # Do not use the ROS logger after its context has been shut down.
        if rclpy.ok():
            node._log(
                "warning",
                "process",
                "executor",
                "returned",
                "rclpy.spin() returned while the ROS context is still valid.",
            )
        else:
            print(
                "[shutdown][executor][returned] ROS context is already shut down.",
                flush=True,
            )

    except KeyboardInterrupt:
        # Ctrl+C is an intentional shutdown, not a node fault.
        print(
            "[shutdown][observation-node][keyboard-interrupt] Ctrl+C received.",
            flush=True,
        )

    except ExternalShutdownException:
        # This is expected when launch, timeout, or another ROS owner shuts down
        # the context. ROS logging is no longer safe at this point.
        print(
            "[shutdown][observation-node][external] "
            "ROS context was shut down externally.",
            flush=True,
        )

    except Exception as error:
        exit_code = 1
        trace = "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        )

        # Use ROS logging only while the context remains valid. Otherwise write
        # directly to stderr so the original fault is not masked by rosout.
        if node is not None and rclpy.ok():
            node.get_logger().fatal(
                f"[process][observation-node][fatal] "
                f"{type(error).__name__}: {error}\n{trace}"
            )
        else:
            print(
                f"[process][observation-node][fatal] "
                f"{type(error).__name__}: {error}\n{trace}",
                file=sys.stderr,
                flush=True,
            )

    finally:
        if node is not None:
            try:
                node.destroy_node()
            except (Exception, KeyboardInterrupt) as error:
                print(
                    "[shutdown][observation-node][destroy-error] "
                    f"{type(error).__name__}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
                if not isinstance(error, KeyboardInterrupt):
                    exit_code = 1

        if initialized and rclpy.ok():
            rclpy.shutdown()

        print(
            f"[shutdown][qbot-observation][complete] exit_code={exit_code}",
            flush=True,
        )

    if exit_code != 0:
        raise SystemExit(exit_code)




@dataclass(frozen=True)
class PoseMatch:
    x: float
    y: float
    yaw: float
    before_ns: int
    after_ns: int


class DepthPoseSync:
    def __init__(self, *, maximum_gap_ns=200_000_000, capacity=256):
        if maximum_gap_ns <= 0 or capacity < 2:
            raise ValueError("invalid pose association limits")
        self.maximum_gap_ns = maximum_gap_ns
        self._poses = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def clear(self):
        with self._lock:
            self._poses.clear()

    def add(self, stamp_ns, x, y, yaw, receipt):
        if stamp_ns <= 0 or not all(math.isfinite(v) for v in (x, y, yaw, receipt)):
            raise ValueError("invalid timestamped Gazebo pose")
        with self._lock:
            if self._poses and stamp_ns < self._poses[-1][0]:
                self._poses.clear()  # Simulation clock changed epoch.
            if self._poses and stamp_ns == self._poses[-1][0]:
                return
            self._poses.append((stamp_ns, x, y, yaw, receipt))

    def match(self, stamp_ns, *, now, maximum_age_s):
        with self._lock:
            poses = tuple(self._poses)
        before = None
        for after in poses:
            if now - after[4] > maximum_age_s:
                continue
            if after[0] == stamp_ns:
                return PoseMatch(*after[1:4], stamp_ns, stamp_ns)
            if after[0] < stamp_ns:
                before = after
                continue
            if before is None or after[0] - before[0] > self.maximum_gap_ns:
                return None
            fraction = (stamp_ns - before[0]) / (after[0] - before[0])
            yaw_delta = math.atan2(math.sin(after[3] - before[3]), math.cos(after[3] - before[3]))
            return PoseMatch(before[1] + fraction * (after[1] - before[1]),
                             before[2] + fraction * (after[2] - before[2]),
                             before[3] + fraction * yaw_delta, before[0], after[0])
        return None  # Never extrapolate from a later or earlier lone pose.


@dataclass(frozen=True)
class LaserMinimum:
    stamp_ns: int
    valid: bool
    minimum_range_m: float | None
    status: str


def extract_laser_minimum(scan) -> LaserMinimum:
    stamp = 0
    try:
        stamp = int(scan.header.stamp.sec) * 1_000_000_000 + int(scan.header.stamp.nanosec)
        low, high = float(scan.range_min), float(scan.range_max)
        ranges = list(scan.ranges)
        angle_min = float(scan.angle_min)
        angle_max = float(scan.angle_max)
        angle_increment = float(scan.angle_increment)
        if (stamp <= 0 or not (math.isfinite(low) and math.isfinite(high) and 0 < low < high)
                or len(ranges) != 360 or not math.isclose(angle_min, -math.pi / 2, abs_tol=1e-3)
                or not math.isclose(angle_max, math.pi / 2, abs_tol=1e-3)
                or not math.isclose(angle_increment * (len(ranges) - 1), math.pi, abs_tol=1e-3)):
            raise ValueError('invalid metadata')
        hits = []
        no_hit = 0
        invalid = 0
        for sample in ranges:
            value = float(sample)
            if math.isinf(value) and value > 0:
                no_hit += 1
            elif math.isfinite(value) and 0 < value and low <= value <= high:
                hits.append(value)
            else:
                invalid += 1
        if hits:
            return LaserMinimum(stamp, True, min(hits), 'hit')
        if no_hit == len(ranges):
            return LaserMinimum(stamp, True, high, 'no_hit')
    except (AttributeError, TypeError, ValueError, OverflowError):
        pass
    return LaserMinimum(stamp, False, None, 'invalid')


class LaserBuffer:
    def __init__(self, tolerance_s=0.15):
        if not math.isfinite(tolerance_s) or tolerance_s <= 0:
            raise ValueError('laser tolerance must be finite and positive')
        self.tolerance_ns = int(tolerance_s * 1e9)
        self._scans = deque(maxlen=64)
        self._minimum_stamp_ns = 0

    def reset(self, minimum_stamp_ns=0):
        self._scans.clear()
        self._minimum_stamp_ns = int(minimum_stamp_ns)

    def add(self, scan):
        result = extract_laser_minimum(scan)
        if result.stamp_ns > self._minimum_stamp_ns:
            if self._scans and result.stamp_ns < self._scans[-1].stamp_ns:
                self._scans.clear()
            self._scans.append(result)
        return result

    def diagnostic(self, stamp_ns):
        """Summarize timestamp evidence without changing synchronization policy."""
        return {"observation_stamp_ns": int(stamp_ns), "tolerance_ns": self.tolerance_ns,
                "minimum_stamp_ns": self._minimum_stamp_ns,
                "recent_scans": [{"stamp_ns": scan.stamp_ns, "status": scan.status,
                                  "valid": scan.valid} for scan in list(self._scans)[-8:]]}

    def match(self, stamp_ns):
        # Only use scans at or before the observation. This avoids a future
        # measurement changing the reward for a completed action.
        eligible = [s for s in self._scans if 0 <= stamp_ns - s.stamp_ns <= self.tolerance_ns]
        result = max(eligible, key=lambda s: s.stamp_ns) if eligible else None
        return result if result is not None and result.valid else None


if __name__ == "__main__":
    main()
elif __name__ == "qbot_observation":
    # Preserve the former wrapper's installed class and entry-point imports.
    from core.observation import QbotObservationNode, main
