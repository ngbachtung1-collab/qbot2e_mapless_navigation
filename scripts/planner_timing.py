"""Shared high-resolution planner timing and ROS publication utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import time
from typing import Callable, Generic, Optional, TypeVar

from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


ALLOWED_CONTROLLERS = frozenset({"tld3", "apf", "dwa"})
TRIAL_START = "TRIAL_START"
FINAL_EVENT_TYPES = frozenset({"SUCCESS", "COLLISION", "TIMEOUT", "DEADLOCK"})
# The experiment contract freezes the displayed 30 Hz budget at 33.33 ms.
DEADLINE_BUDGET_MS = 33.33

T = TypeVar("T")


@dataclass(frozen=True)
class TrialEvent:
    trial_id: int
    scenario_id: str
    controller_name: str
    seed: int
    start_time: float
    event_type: str
    timestamp: float

    def validate(self) -> None:
        if self.trial_id <= 0:
            raise ValueError("trial_id must be positive")
        if not self.scenario_id:
            raise ValueError("scenario_id must not be empty")
        if self.controller_name not in ALLOWED_CONTROLLERS:
            raise ValueError(f"unsupported controller={self.controller_name!r}")
        if self.event_type not in {TRIAL_START, *FINAL_EVENT_TYPES}:
            raise ValueError(f"unsupported event_type={self.event_type!r}")
        if not math.isfinite(self.start_time) or not math.isfinite(self.timestamp):
            raise ValueError("trial timestamps must be finite")
        if self.timestamp < self.start_time:
            raise ValueError("event timestamp precedes trial start_time")


@dataclass(frozen=True)
class PlannerTimingRecord:
    controller_name: str
    scenario_id: str
    trial_id: int
    cycle_id: int
    compute_time_ms: float

    def validate(self) -> None:
        if self.controller_name not in ALLOWED_CONTROLLERS:
            raise ValueError(f"unsupported controller={self.controller_name!r}")
        if not self.scenario_id:
            raise ValueError("scenario_id must not be empty")
        if self.trial_id <= 0 or self.cycle_id <= 0:
            raise ValueError("trial_id and cycle_id must be positive")
        if not math.isfinite(self.compute_time_ms) or self.compute_time_ms < 0.0:
            raise ValueError("compute_time_ms must be finite and non-negative")

    @property
    def deadline_miss(self) -> bool:
        return self.compute_time_ms > DEADLINE_BUDGET_MS


class PlannerTimer:
    """Measure only planner computation using ``perf_counter_ns``."""

    def __init__(self, clock_ns: Callable[[], int] = time.perf_counter_ns) -> None:
        self._clock_ns = clock_ns

    def start(self) -> int:
        return int(self._clock_ns())

    def stop_ms(self, started_ns: int) -> float:
        stopped_ns = int(self._clock_ns())
        if stopped_ns < started_ns:
            raise RuntimeError("monotonic timing clock moved backwards")
        return (stopped_ns - started_ns) / 1_000_000.0

    def measure(self, operation: Callable[[], T]) -> tuple[T, float]:
        started_ns = self.start()
        result = operation()
        return result, self.stop_ms(started_ns)


def encode_trial_event(event: TrialEvent) -> str:
    event.validate()
    return json.dumps(asdict(event), sort_keys=True, separators=(",", ":"))


def decode_trial_event(payload: str) -> TrialEvent:
    try:
        data = json.loads(payload)
        event = TrialEvent(
            trial_id=int(data["trial_id"]),
            scenario_id=str(data["scenario_id"]),
            controller_name=str(data["controller_name"]).lower(),
            seed=int(data["seed"]),
            start_time=float(data["start_time"]),
            event_type=str(data["event_type"]).upper(),
            timestamp=float(data["timestamp"]),
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError("invalid trial-event payload") from error
    event.validate()
    return event


def encode_timing_record(record: PlannerTimingRecord) -> str:
    record.validate()
    return json.dumps(asdict(record), sort_keys=True, separators=(",", ":"))


def decode_timing_record(payload: str) -> PlannerTimingRecord:
    try:
        data = json.loads(payload)
        record = PlannerTimingRecord(
            controller_name=str(data["controller_name"]).lower(),
            scenario_id=str(data["scenario_id"]),
            trial_id=int(data["trial_id"]),
            cycle_id=int(data["cycle_id"]),
            compute_time_ms=float(data["compute_time_ms"]),
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError("invalid planner-timing payload") from error
    record.validate()
    return record


class PlannerTimingPublisher:
    """Shared controller hook for trial-linked timing samples."""

    def __init__(
        self,
        node: Node,
        controller_name: str,
        *,
        trial_event_topic: str = "/qbot2e/trial_event",
        timing_topic: str = "/qbot2e/planner_timing",
    ) -> None:
        controller = str(controller_name).lower()
        if controller not in ALLOWED_CONTROLLERS:
            raise ValueError(f"unsupported controller={controller!r}")
        self._controller_name = controller
        self._timer = PlannerTimer()
        self._active_event: Optional[TrialEvent] = None
        self._cycle_id = 0
        self._publisher = node.create_publisher(String, timing_topic, 100)
        lifecycle_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._subscription = node.create_subscription(
            String, trial_event_topic, self._on_trial_event, lifecycle_qos
        )

    def _on_trial_event(self, message: String) -> None:
        event = decode_trial_event(message.data)
        if event.controller_name != self._controller_name:
            return
        if event.event_type == TRIAL_START:
            self._active_event = event
            self._cycle_id = 0
            return
        if (
            self._active_event is not None
            and event.trial_id == self._active_event.trial_id
            and event.scenario_id == self._active_event.scenario_id
        ):
            self._active_event = None

    def measure(self, operation: Callable[[], T]) -> tuple[T, float]:
        return self._timer.measure(operation)

    def publish_sample(self, compute_time_ms: float) -> Optional[PlannerTimingRecord]:
        event = self._active_event
        if event is None:
            return None
        self._cycle_id += 1
        record = PlannerTimingRecord(
            controller_name=self._controller_name,
            scenario_id=event.scenario_id,
            trial_id=event.trial_id,
            cycle_id=self._cycle_id,
            compute_time_ms=float(compute_time_ms),
        )
        message = String()
        message.data = encode_timing_record(record)
        self._publisher.publish(message)
        return record
