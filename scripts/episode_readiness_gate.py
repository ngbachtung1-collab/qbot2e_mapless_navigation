"""Epoch-local reset readiness proof shared by Scenario and Episode handlers.

It intentionally records source stamps without comparing them across reset
epochs.  Freshness is established from a new arm event plus independent
post-reset receipts; causality to the new goal is established separately.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


class ReadinessGateError(RuntimeError):
    pass


@dataclass(frozen=True)
class OdomSample:
    source_stamp_ns: int
    receipt_monotonic_ns: int
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class ObservationSample:
    source_stamp_ns: int
    receipt_monotonic_ns: int
    vector_length: int
    goal_distance_m: float
    raw_depth_ref: str | None


class EpisodeReadinessGate:
    """Prove a reset-local origin, goal publication, and fresh observation."""

    def __init__(self, *, odom_tolerance_m: float, yaw_tolerance_rad: float,
                 goal_distance_tolerance_m: float) -> None:
        if min(odom_tolerance_m, yaw_tolerance_rad, goal_distance_tolerance_m) < 0.0:
            raise ValueError("readiness tolerances must be non-negative")
        self.odom_tolerance_m = odom_tolerance_m
        self.yaw_tolerance_rad = yaw_tolerance_rad
        self.goal_distance_tolerance_m = goal_distance_tolerance_m
        self.reset_generation: int | None = None
        self.clock_epoch_id: str | None = None
        self.armed_at_ns: int | None = None
        self._origin: OdomSample | None = None
        self._goal_xy: tuple[float, float] | None = None
        self._goal_published_at_ns: int | None = None
        self._odom: OdomSample | None = None
        self._observation: ObservationSample | None = None

    def arm(self, *, reset_generation: int, clock_epoch_id: str, armed_at_ns: int) -> None:
        if reset_generation <= 0 or not clock_epoch_id or armed_at_ns <= 0:
            raise ReadinessGateError("INVALID_RESET_ARM")
        self.reset_generation = reset_generation
        self.clock_epoch_id = clock_epoch_id
        self.armed_at_ns = armed_at_ns
        self._origin = self._odom = self._observation = None
        self._goal_xy = None
        self._goal_published_at_ns = None

    def observe_odom(self, sample: OdomSample) -> None:
        self._require_armed()
        self._validate_odom(sample)
        if sample.receipt_monotonic_ns <= self.armed_at_ns:
            return
        self._odom = sample
        if self._origin is None:
            self._origin = sample

    def set_origin_from_latest_odom(self) -> None:
        """Bind the gate to the settled odometry sample used by the handler."""
        self._require_armed()
        if self._odom is None or self._odom.receipt_monotonic_ns <= self.armed_at_ns:
            raise ReadinessGateError("WAITING_FRESH_ODOMETRY")
        if self._goal_published_at_ns is not None:
            raise ReadinessGateError("ORIGIN_ALREADY_BOUND_TO_GOAL")
        self._origin = self._odom

    def publish_goal(self, goal_x: float, goal_y: float, receipt_monotonic_ns: int) -> None:
        self._require_armed()
        if self._origin is None:
            raise ReadinessGateError("GOAL_BEFORE_FRESH_ODOM_ORIGIN")
        if receipt_monotonic_ns <= self.armed_at_ns:
            raise ReadinessGateError("GOAL_PUBLISH_NOT_AFTER_ARM")
        if not all(math.isfinite(value) for value in (goal_x, goal_y)):
            raise ReadinessGateError("NONFINITE_GOAL")
        self._goal_xy = (float(goal_x), float(goal_y))
        self._goal_published_at_ns = int(receipt_monotonic_ns)

    def observe_observation(self, sample: ObservationSample) -> None:
        self._require_armed()
        if sample.source_stamp_ns <= 0:
            raise ReadinessGateError("INVALID_OBSERVATION_SOURCE_TIMESTAMP")
        if sample.receipt_monotonic_ns <= self.armed_at_ns:
            raise ReadinessGateError("OBSERVATION_RECEIVED_BEFORE_RESET_ARM")
        if sample.vector_length != 22 or not math.isfinite(sample.goal_distance_m):
            raise ReadinessGateError("INVALID_GOAL_AWARE_OBSERVATION")
        self._observation = sample

    def evidence(self) -> dict[str, Any]:
        self._require_armed()
        if self._origin is None or self._odom is None:
            raise ReadinessGateError("WAITING_FRESH_ODOMETRY")
        if self._goal_xy is None or self._goal_published_at_ns is None:
            raise ReadinessGateError("WAITING_GOAL_PUBLICATION")
        if self._observation is None:
            raise ReadinessGateError(
                "WAITING_GOAL_AWARE_OBSERVATION: no post-reset observation recorded by the gate"
            )
        if self._observation.receipt_monotonic_ns <= self._goal_published_at_ns:
            raise ReadinessGateError(
                "WAITING_GOAL_AWARE_OBSERVATION: observation receipt "
                f"{self._observation.receipt_monotonic_ns} is not after goal "
                f"publication {self._goal_published_at_ns}"
            )
        dx = self._odom.x - self._origin.x
        dy = self._odom.y - self._origin.y
        local_distance = math.hypot(dx, dy)
        local_yaw = _wrap(self._odom.yaw - self._origin.yaw)
        if local_distance > self.odom_tolerance_m or abs(local_yaw) > self.yaw_tolerance_rad:
            raise ReadinessGateError("ROBOT_NOT_SETTLED_AT_RESET_ORIGIN")
        expected_goal_distance = math.hypot(*self._goal_xy)
        if abs(self._observation.goal_distance_m - expected_goal_distance) > self.goal_distance_tolerance_m:
            raise ReadinessGateError("GOAL_NOT_REFLECTED_IN_OBSERVATION")
        return {
            "reset_generation": self.reset_generation,
            "clock_epoch_id": self.clock_epoch_id,
            "robot_pose_verified": True,
            "goal_observation_verified": True,
            "odom_source_stamp_ns": self._odom.source_stamp_ns,
            "observation_source_stamp_ns": self._observation.source_stamp_ns,
            "observation_raw_depth_ref": self._observation.raw_depth_ref,
            "source_stamp_rule": "RECORDED_WITHIN_EPOCH_NOT_COMPARED_ACROSS_EPOCHS",
        }

    def _require_armed(self) -> None:
        if self.armed_at_ns is None:
            raise ReadinessGateError("RESET_GATE_NOT_ARMED")

    @staticmethod
    def _validate_odom(sample: OdomSample) -> None:
        if sample.source_stamp_ns <= 0 or sample.receipt_monotonic_ns <= 0:
            raise ReadinessGateError("INVALID_ODOM_TIMESTAMP")
        if not all(math.isfinite(value) for value in (sample.x, sample.y, sample.yaw)):
            raise ReadinessGateError("NONFINITE_ODOMETRY")


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))
