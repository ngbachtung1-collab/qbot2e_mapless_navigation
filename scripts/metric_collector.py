#!/usr/bin/env python3
"""Controller-independent trial and planner metrics collector."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any, Optional

import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import String

from planner_timing import (
    FINAL_EVENT_TYPES,
    TRIAL_START,
    PlannerTimingRecord,
    TrialEvent,
    decode_timing_record,
    decode_trial_event,
)


TRIAL_FIELDS = (
    "controller",
    "scenario",
    "trial_id",
    "seed",
    "outcome",
    "success",
    "collision",
    "deadlock",
    "timeout",
    "path_length_m",
    "time_to_goal_s",
    "planner_cycles",
)

TIMING_FIELDS = (
    "controller",
    "scenario",
    "trial_id",
    "cycle_id",
    "compute_time_ms",
    "deadline_miss",
)

EVENT_TO_OUTCOME = {
    "SUCCESS": "success",
    "COLLISION": "collision",
    "DEADLOCK": "deadlock",
    "TIMEOUT": "timeout",
}


class CsvTable:
    """Line-buffered CSV output with an immutable schema."""

    def __init__(self, path: Path, fields: tuple[str, ...]) -> None:
        self.path = path.expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fields = fields
        exists = self.path.exists() and self.path.stat().st_size > 0
        if exists:
            with self.path.open("r", encoding="utf-8", newline="") as stream:
                header = tuple(csv.DictReader(stream).fieldnames or ())
            if header != fields:
                raise ValueError(
                    f"CSV header mismatch for {self.path}: {header} != {fields}"
                )
        self._stream = self.path.open(
            "a", encoding="utf-8", newline="", buffering=1
        )
        self._writer = csv.DictWriter(self._stream, fieldnames=fields)
        if not exists:
            self._writer.writeheader()

    def write(self, row: dict[str, Any]) -> None:
        if set(row) != set(self.fields):
            raise ValueError("CSV row fields do not match the table schema")
        self._writer.writerow(row)

    def close(self) -> None:
        if not self._stream.closed:
            self._stream.flush()
            self._stream.close()


@dataclass
class ActiveTrial:
    trial_id: int
    scenario_id: str
    controller_name: str
    seed: int
    start_time: float
    path_length_m: Optional[float]
    previous_pose: Optional[tuple[float, float]]
    planner_cycles: int = 0

    @property
    def key(self) -> tuple[str, str, int]:
        return self.controller_name, self.scenario_id, self.trial_id


class MetricCollectorCore:
    """Pure lifecycle state machine used by the ROS node and unit tests."""

    def __init__(self, trial_csv: Path, timing_csv: Path) -> None:
        self._trial_table = CsvTable(trial_csv, TRIAL_FIELDS)
        self._timing_table = CsvTable(timing_csv, TIMING_FIELDS)
        self._latest_pose: Optional[tuple[float, float]] = None
        self._active: Optional[ActiveTrial] = None
        self._completed_keys: set[tuple[str, str, int]] = set()
        self._cycle_keys: set[tuple[str, str, int, int]] = set()

    @property
    def active_trial(self) -> Optional[ActiveTrial]:
        return self._active

    def update_pose(self, x_m: float, y_m: float) -> None:
        x = float(x_m)
        y = float(y_m)
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("odometry pose must be finite")
        pose = (x, y)
        self._latest_pose = pose
        active = self._active
        if active is None:
            return
        if active.previous_pose is None:
            active.previous_pose = pose
            active.path_length_m = 0.0
            return
        assert active.path_length_m is not None
        active.path_length_m += math.hypot(
            x - active.previous_pose[0], y - active.previous_pose[1]
        )
        active.previous_pose = pose

    def handle_trial_event(self, event: TrialEvent) -> Optional[dict[str, Any]]:
        event.validate()
        if event.event_type == TRIAL_START:
            self._start_trial(event)
            return None
        if event.event_type not in FINAL_EVENT_TYPES:
            raise ValueError(f"unsupported terminal event={event.event_type!r}")
        return self._finish_trial(event)

    def _start_trial(self, event: TrialEvent) -> None:
        if self._active is not None:
            raise ValueError("cannot start a trial while another trial is active")
        key = (event.controller_name, event.scenario_id, event.trial_id)
        if key in self._completed_keys:
            raise ValueError(f"trial already completed: {key}")
        self._active = ActiveTrial(
            trial_id=event.trial_id,
            scenario_id=event.scenario_id,
            controller_name=event.controller_name,
            seed=event.seed,
            start_time=event.start_time,
            path_length_m=0.0 if self._latest_pose is not None else None,
            previous_pose=self._latest_pose,
        )

    def _finish_trial(self, event: TrialEvent) -> dict[str, Any]:
        active = self._active
        if active is None:
            raise ValueError("terminal event received without an active trial")
        event_key = (event.controller_name, event.scenario_id, event.trial_id)
        if event_key != active.key:
            raise ValueError(
                f"terminal event identity {event_key} does not match {active.key}"
            )
        if event.start_time != active.start_time or event.seed != active.seed:
            raise ValueError("terminal event trial metadata changed")
        if event_key in self._completed_keys:
            raise ValueError(f"duplicate terminal event for {event_key}")

        outcome = EVENT_TO_OUTCOME[event.event_type]
        is_success = outcome == "success"
        if is_success and active.path_length_m is None:
            raise ValueError("successful trial has no odometry/path measurement")
        time_to_goal: Optional[float] = None
        if is_success:
            time_to_goal = event.timestamp - active.start_time
            if not math.isfinite(time_to_goal) or time_to_goal < 0.0:
                raise ValueError("invalid successful time-to-goal")

        row: dict[str, Any] = {
            "controller": active.controller_name,
            "scenario": active.scenario_id,
            "trial_id": active.trial_id,
            "seed": active.seed,
            "outcome": outcome,
            "success": int(outcome == "success"),
            "collision": int(outcome == "collision"),
            "deadlock": int(outcome == "deadlock"),
            "timeout": int(outcome == "timeout"),
            "path_length_m": (
                "" if active.path_length_m is None else f"{active.path_length_m:.9f}"
            ),
            "time_to_goal_s": (
                "" if time_to_goal is None else f"{time_to_goal:.9f}"
            ),
            "planner_cycles": active.planner_cycles,
        }
        self._trial_table.write(row)
        self._completed_keys.add(event_key)
        self._active = None
        return row

    def handle_timing(self, record: PlannerTimingRecord) -> dict[str, Any]:
        record.validate()
        active = self._active
        if active is None:
            raise ValueError("planner timing received without an active trial")
        key = (record.controller_name, record.scenario_id, record.trial_id)
        if key != active.key:
            raise ValueError(f"orphan timing record {key}; active trial is {active.key}")
        cycle_key = (*key, record.cycle_id)
        if cycle_key in self._cycle_keys:
            raise ValueError(f"duplicate planner cycle: {cycle_key}")
        row: dict[str, Any] = {
            "controller": record.controller_name,
            "scenario": record.scenario_id,
            "trial_id": record.trial_id,
            "cycle_id": record.cycle_id,
            "compute_time_ms": f"{record.compute_time_ms:.9f}",
            "deadline_miss": int(record.deadline_miss),
        }
        self._timing_table.write(row)
        self._cycle_keys.add(cycle_key)
        active.planner_cycles += 1
        return row

    def close(self) -> None:
        self._trial_table.close()
        self._timing_table.close()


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
