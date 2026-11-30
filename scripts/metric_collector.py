#!/usr/bin/env python3
"""Controller-independent trial and planner metrics collector."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Optional

import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import String

from core.metrics import (
    TRIAL_FIELDS, TIMING_FIELDS, MetricCollectorCore,
    FINAL_EVENT_TYPES,
    TRIAL_START,
    PlannerTimingRecord,
    TrialEvent,
    decode_timing_record,
    decode_trial_event,
)




class MetricCollector(Node):
    """ROS adapter around the shared metric state machine."""

    def __init__(self) -> None:
        super().__init__("qbot_metric_collector")
        self.declare_parameter("trial_event_topic", "/qbot2e/trial_event")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("planner_timing_topic", "/qbot2e/planner_timing")
        self.declare_parameter(
            "output_directory", "~/.ros/qbot2e_shared_metrics"
        )
        output = Path(
            str(self.get_parameter("output_directory").value)
        ).expanduser()
        self._core = MetricCollectorCore(
            output / "trial_metrics.csv", output / "planner_timing.csv"
        )
        lifecycle_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._event_subscription = self.create_subscription(
            String,
            str(self.get_parameter("trial_event_topic").value),
            self._on_trial_event,
            lifecycle_qos,
        )
        self._odom_subscription = self.create_subscription(
            Odometry,
            str(self.get_parameter("odom_topic").value),
            self._on_odometry,
            qos_profile_sensor_data,
        )
        self._timing_subscription = self.create_subscription(
            String,
            str(self.get_parameter("planner_timing_topic").value),
            self._on_timing,
            100,
        )
        self.get_logger().info(
            f"[startup][shared-metrics][ready] output={output.resolve()}"
        )

    def _on_trial_event(self, message: String) -> None:
        try:
            self._core.handle_trial_event(decode_trial_event(message.data))
        except Exception as error:
            self.get_logger().error(f"Rejected trial event: {error}")

    def _on_odometry(self, message: Odometry) -> None:
        try:
            position = message.pose.pose.position
            self._core.update_pose(position.x, position.y)
        except Exception as error:
            self.get_logger().error(f"Rejected odometry sample: {error}")

    def _on_timing(self, message: String) -> None:
        try:
            self._core.handle_timing(decode_timing_record(message.data))
        except Exception as error:
            self.get_logger().error(f"Rejected planner timing: {error}")

    def destroy_node(self) -> bool:
        self._core.close()
        return super().destroy_node()


def main(args: Optional[list[str]] = None) -> None:
    rclpy.init(args=args)
    node: Optional[MetricCollector] = None
    try:
        node = MetricCollector()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main(sys.argv)
