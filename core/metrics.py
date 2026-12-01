#!/usr/bin/env python3
"""Shared metrics, timing, actor recording and read-only telemetry."""
from __future__ import annotations

if __name__ == "__main__" and __file__.endswith("/metric_collector.py"):
    import sys
    from core.metrics import metric_collector_main
    metric_collector_main(sys.argv)
    raise SystemExit

import csv
import json
import math
import statistics
import time
from collections import Counter
from functools import lru_cache
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, TypeVar


class CsvSink:
    """Append rows to one CSV file with a stable header.

    The file is line buffered so a long ROS training run keeps almost all
    recently recorded metrics even if the process is interrupted.
    """

    def __init__(
        self,
        path: str | Path,
        fieldnames: Iterable[str],
        *,
        preserve_unknown_fields: bool = False,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames)
        self._preserve_unknown_fields = bool(preserve_unknown_fields)
        exists = self.path.exists() and self.path.stat().st_size > 0
        if exists:
            self._upgrade_header_if_needed()
        self._handle = self.path.open("a", encoding="utf-8", newline="", buffering=1)
        self._writer = csv.DictWriter(self._handle, fieldnames=self.fieldnames)
        if not exists:
            self._writer.writeheader()

    def _upgrade_header_if_needed(self) -> None:
        """Upgrade a metric schema atomically without discarding old rows.

        Normal sinks only permit appended fields. Long-lived diagnostic files
        may opt into preserving retired columns as well; new fields are then
        appended after the complete existing schema. This is useful when a
        reward definition changes and old column values no longer have the
        same meaning as their replacements.
        """
        with self.path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            existing = list(reader.fieldnames or ())
            if existing == self.fieldnames:
                return
            unknown = [name for name in existing if name not in self.fieldnames]
            if not existing or (unknown and not self._preserve_unknown_fields):
                raise ValueError(
                    f"CSV header mismatch for {self.path}: existing={existing}, "
                    f"requested={self.fieldnames}"
                )

        if self._preserve_unknown_fields:
            upgraded_fieldnames = existing + [
                name for name in self.fieldnames if name not in existing
            ]
        else:
            upgraded_fieldnames = self.fieldnames

        temporary = self.path.with_name(f".{self.path.name}.upgrade")
        try:
            with self.path.open("r", encoding="utf-8", newline="") as source, \
                    temporary.open("w", encoding="utf-8", newline="") as target:
                reader = csv.DictReader(source)
                writer = csv.DictWriter(target, fieldnames=upgraded_fieldnames)
                writer.writeheader()
                for row in reader:
                    writer.writerow(
                        {name: row.get(name, "") for name in upgraded_fieldnames}
                    )
            temporary.replace(self.path)
            self.fieldnames = upgraded_fieldnames
        finally:
            if temporary.exists():
                temporary.unlink()

    def write(self, row: Mapping[str, Any]) -> None:
        payload = {name: row.get(name, "") for name in self.fieldnames}
        self._writer.writerow(payload)

    def close(self) -> None:
        try:
            self._handle.flush()
        finally:
            self._handle.close()

def safe_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))

ALLOWED_CONTROLLERS = frozenset({"tld3", "apf", "dwa"})

TRIAL_START = "TRIAL_START"

FINAL_EVENT_TYPES = frozenset({"SUCCESS", "COLLISION", "TIMEOUT", "DEADLOCK"})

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
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String

        self._message_type = String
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
        message = self._message_type()
        message.data = encode_timing_record(record)
        self._publisher.publish(message)
        return record

class ActorMatRecorder:
    """Collect exact actor inputs/outputs and write MATLAB v5 MAT files."""
    def __init__(self, output_directory: str | Path, history_length: int = 9) -> None:
        self.output_directory = Path(output_directory).expanduser().resolve()
        self.history_length = int(history_length)
        if self.history_length <= 0:
            raise ValueError("history_length must be positive")
        self._inputs: list[np.ndarray] = []
        self._outputs: list[np.ndarray] = []
        self._scenario_ids: list[int] = []
        self._cycle_ids: list[int] = []
        self._timestamps: list[float] = []
        self._pending: Optional[tuple[int, int, float, np.ndarray]] = None
        self._next_cycle_by_scenario: dict[int, int] = {}

    @property
    def sample_count(self) -> int:
        return len(self._inputs)

    def record_input(self, actor_input: np.ndarray, scenario_id: int, timestamp: float) -> None:
        """Copy the exact history immediately before actor inference."""
        if self._pending is not None:
            raise RuntimeError("actor input has no paired actor output")
        import numpy as np

        value = np.asarray(actor_input)
        expected = (self.history_length, 22)
        if value.shape != expected:
            raise ValueError(f"actor input shape must be {expected}, got {value.shape}")
        if value.dtype != np.float32:
            raise ValueError(f"actor input dtype must be float32, got {value.dtype}")
        if not np.isfinite(value).all():
            raise ValueError("actor input contains non-finite values")
        scenario_id = int(scenario_id)
        cycle_id = self._next_cycle_by_scenario.get(scenario_id, 1)
        self._pending = (scenario_id, cycle_id, float(timestamp), value.copy())

    def record_output(self, actor_output: np.ndarray) -> None:
        """Copy the normalized actor output before physical action scaling."""
        if self._pending is None:
            raise RuntimeError("actor output has no paired actor input")
        import numpy as np

        value = np.asarray(actor_output)
        if value.shape != (2,):
            raise ValueError(f"actor output shape must be (2,), got {value.shape}")
        if not np.issubdtype(value.dtype, np.floating) or not np.isfinite(value).all():
            raise ValueError("actor output must contain two finite floating-point values")
        scenario_id, cycle_id, timestamp, actor_input = self._pending
        self._inputs.append(actor_input)
        self._outputs.append(value.astype(np.float32, copy=True))
        self._scenario_ids.append(scenario_id)
        self._cycle_ids.append(cycle_id)
        self._timestamps.append(timestamp)
        self._next_cycle_by_scenario[scenario_id] = cycle_id + 1
        self._pending = None

    def save(self) -> tuple[Path, Path]:
        """Validate all pairs and atomically replace both MAT files."""
        import numpy as np
        from scipy.io import savemat

        if self._pending is not None:
            raise RuntimeError("cannot save with an unpaired actor input")
        if not self._inputs:
            raise RuntimeError("cannot save an empty actor recording")
        actor_input = np.stack(self._inputs).astype(np.float32, copy=False)
        actor_output = np.stack(self._outputs).astype(np.float32, copy=False)
        scenario_id = np.asarray(self._scenario_ids, dtype=np.int32).reshape(-1, 1)
        cycle_id = np.asarray(self._cycle_ids, dtype=np.int64).reshape(-1, 1)
        timestamp = np.asarray(self._timestamps, dtype=np.float64).reshape(-1, 1)
        count = actor_input.shape[0]
        if actor_input.shape != (count, self.history_length, 22):
            raise RuntimeError(f"invalid actor_input shape {actor_input.shape}")
        if actor_output.shape != (count, 2):
            raise RuntimeError(f"invalid actor_output shape {actor_output.shape}")
        if not all(a.shape == (count, 1) for a in (scenario_id, cycle_id, timestamp)):
            raise RuntimeError("record metadata does not match sample count")
        self.output_directory.mkdir(parents=True, exist_ok=True)
        input_path = self.output_directory / "actor_input.mat"
        output_path = self.output_directory / "actor_output.mat"
        input_tmp = self.output_directory / ".actor_input.mat.tmp"
        output_tmp = self.output_directory / ".actor_output.mat.tmp"
        common = {"scenario_id": scenario_id, "cycle_id": cycle_id, "timestamp": timestamp}
        savemat(input_tmp, {"actor_input": actor_input, **common}, appendmat=False, do_compression=True)
        savemat(output_tmp, {"actor_output": actor_output, **common}, appendmat=False, do_compression=True)
        input_tmp.replace(input_path)
        output_tmp.replace(output_path)
        return input_path, output_path

def _append(path: Path, fields: tuple[str, ...], row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8", buffering=1) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        if not exists:
            writer.writeheader()
        writer.writerow(row)

def append_actual_sample_counts(path: str | Path, *, critic_update: int, sampled_sources: list[str]) -> None:
    """Log one completed real minibatch; duplicate draws count separately."""
    allowed = {"EXPERT", "FREE_EXPLORE", "ONLINE_TRAINING"}
    if critic_update < 0 or not sampled_sources or set(sampled_sources) - allowed:
        raise ValueError("require a nonempty actual source label for every sampled element")
    counts = Counter(sampled_sources)
    _append(Path(path), ("critic_update", "batch_size", "expert_draws", "free_explore_draws", "online_training_draws"), {
        "critic_update": critic_update, "batch_size": len(sampled_sources),
        "expert_draws": counts["EXPERT"], "free_explore_draws": counts["FREE_EXPLORE"],
        "online_training_draws": counts["ONLINE_TRAINING"],
    })

def append_fixed_probe_summary(path: str | Path, *, critic_update: int, probe_bank_hash: str,
                               raw_actor_actions: np.ndarray, saturation_epsilon: float) -> None:
    """Log pre-noise normalized N×2 actor outputs from one immutable H9 bank."""
    import numpy as np

    values = np.asarray(raw_actor_actions, dtype=np.float64)
    if critic_update < 0 or not probe_bank_hash or values.ndim != 2 or values.shape[1] != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("require critic update, immutable probe hash, and finite N×2 outputs")
    if not 0 < saturation_epsilon < 0.5 or np.any(values[:, 0] < 0) or np.any(values[:, 0] > 1) or np.any(values[:, 1] < -1) or np.any(values[:, 1] > 1):
        raise ValueError("invalid actor range or saturation epsilon")
    epsilon = saturation_epsilon
    linear = np.mean((values[:, 0] <= epsilon) | (values[:, 0] >= 1 - epsilon))
    angular = np.mean((values[:, 1] <= -1 + epsilon) | (values[:, 1] >= 1 - epsilon))
    _append(Path(path), ("critic_update", "probe_bank_hash", "saturation_epsilon", "num_probes", "linear_saturation_fraction", "angular_saturation_fraction"), {
        "critic_update": critic_update, "probe_bank_hash": probe_bank_hash, "saturation_epsilon": epsilon,
        "num_probes": len(values), "linear_saturation_fraction": f"{linear:.10f}",
        "angular_saturation_fraction": f"{angular:.10f}",
    })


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

PRIMARY_OUTCOMES = frozenset({"success", "collision", "deadlock", "timeout"})

def _read_csv(path: Path, required_fields: tuple[str, ...]) -> list[dict[str, str]]:
    with path.expanduser().open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != required_fields:
            raise ValueError(
                f"CSV schema mismatch for {path}: "
                f"{tuple(reader.fieldnames or ())} != {required_fields}"
            )
        return list(reader)

def _finite_number(text: str, field: str) -> float:
    if text == "":
        raise ValueError(f"missing numeric field {field}")
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite numeric field {field}")
    return value

def _integer(text: str, field: str, *, minimum: int = 0) -> int:
    value = int(text)
    if str(value) != text.strip() and not text.strip().startswith("+"):
        # Accept normal CSV integer text, reject values such as 1.5.
        if float(text) != value:
            raise ValueError(f"field {field} is not an integer")
    if value < minimum:
        raise ValueError(f"field {field} must be >= {minimum}")
    return value

def _optional_finite(text: str, field: str) -> Optional[float]:
    return None if text == "" else _finite_number(text, field)

def validate_trial_rows(rows: Iterable[dict[str, str]]) -> list[dict[str, Any]]:
    validated: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for source in rows:
        controller = source["controller"].lower()
        scenario = source["scenario"]
        trial_id = _integer(source["trial_id"], "trial_id", minimum=1)
        seed = _integer(source["seed"], "seed")
        outcome = source["outcome"].lower()
        if controller not in ALLOWED_CONTROLLERS or not scenario:
            raise ValueError("invalid controller or empty scenario")
        if outcome not in PRIMARY_OUTCOMES:
            raise ValueError(f"invalid outcome={outcome!r}")
        key = (controller, scenario, trial_id)
        if key in seen:
            raise ValueError(f"duplicate final trial row: {key}")
        seen.add(key)

        flags = {
            name: _integer(source[name], name)
            for name in ("success", "collision", "deadlock", "timeout")
        }
        if any(value not in (0, 1) for value in flags.values()):
            raise ValueError("outcome flags must be 0 or 1")
        expected = {name: int(name == outcome) for name in flags}
        if flags != expected:
            raise ValueError(
                f"contradictory outcome flags for {key}: {flags}, expected={expected}"
            )

        path_length = _optional_finite(source["path_length_m"], "path_length_m")
        time_to_goal = _optional_finite(source["time_to_goal_s"], "time_to_goal_s")
        if path_length is not None and path_length < 0.0:
            raise ValueError("path_length_m must be non-negative")
        if time_to_goal is not None and time_to_goal < 0.0:
            raise ValueError("time_to_goal_s must be non-negative")
        if outcome == "success" and (path_length is None or time_to_goal is None):
            raise ValueError("successful trial is missing path length or time-to-goal")
        if outcome != "success" and time_to_goal is not None:
            raise ValueError("failed trial must not contain time_to_goal_s")

        validated.append(
            {
                "controller": controller,
                "scenario": scenario,
                "trial_id": trial_id,
                "seed": seed,
                "outcome": outcome,
                **flags,
                "path_length_m": path_length,
                "time_to_goal_s": time_to_goal,
                "planner_cycles": _integer(
                    source["planner_cycles"], "planner_cycles"
                ),
            }
        )
    return validated

def validate_timing_rows(
    rows: Iterable[dict[str, str]],
    trials: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    trial_keys = {
        (row["controller"], row["scenario"], row["trial_id"]) for row in trials
    }
    seen: set[tuple[str, str, int, int]] = set()
    counts: dict[tuple[str, str, int], int] = {}
    validated: list[dict[str, Any]] = []
    for source in rows:
        controller = source["controller"].lower()
        scenario = source["scenario"]
        trial_id = _integer(source["trial_id"], "trial_id", minimum=1)
        cycle_id = _integer(source["cycle_id"], "cycle_id", minimum=1)
        trial_key = (controller, scenario, trial_id)
        if trial_key not in trial_keys:
            raise ValueError(f"orphan timing record: {trial_key}")
        cycle_key = (*trial_key, cycle_id)
        if cycle_key in seen:
            raise ValueError(f"duplicate timing cycle: {cycle_key}")
        seen.add(cycle_key)
        compute_time = _finite_number(source["compute_time_ms"], "compute_time_ms")
        if compute_time < 0.0:
            raise ValueError("compute_time_ms must be non-negative")
        deadline_miss = _integer(source["deadline_miss"], "deadline_miss")
        expected_miss = int(compute_time > DEADLINE_BUDGET_MS)
        if deadline_miss != expected_miss:
            raise ValueError(
                f"incorrect deadline_miss for {cycle_key}: "
                f"{deadline_miss} != {expected_miss}"
            )
        counts[trial_key] = counts.get(trial_key, 0) + 1
        validated.append(
            {
                "controller": controller,
                "scenario": scenario,
                "trial_id": trial_id,
                "cycle_id": cycle_id,
                "compute_time_ms": compute_time,
                "deadline_miss": deadline_miss,
            }
        )

    for trial in trials:
        key = (trial["controller"], trial["scenario"], trial["trial_id"])
        actual = counts.get(key, 0)
        if trial["planner_cycles"] != actual:
            raise ValueError(
                f"planner cycle mismatch for {key}: "
                f"trial={trial['planner_cycles']}, timing={actual}"
            )
    return validated

def validate_comparative_metadata(trials: list[dict[str, Any]]) -> None:
    """Require matching scenario/trial pairs to retain the same seed."""
    seeds: dict[tuple[str, int], int] = {}
    for trial in trials:
        key = (trial["scenario"], trial["trial_id"])
        previous = seeds.setdefault(key, trial["seed"])
        if previous != trial["seed"]:
            raise ValueError(
                f"comparative trial seed mismatch for {key}: "
                f"{previous} != {trial['seed']}"
            )

def _successful_statistics(values: list[float]) -> dict[str, Optional[float]]:
    if not values:
        return {"mean": None, "median": None, "stddev_population": None}
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "stddev_population": statistics.pstdev(values),
    }

def percentile(values: list[float], probability: float) -> Optional[float]:
    """Deterministic linearly interpolated percentile."""
    if not values:
        return None
    if not 0.0 <= probability <= 1.0:
        raise ValueError("percentile probability must lie in [0, 1]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])

def aggregate_metrics(
    trials: list[dict[str, Any]],
    timings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    groups = sorted({(row["controller"], row["scenario"]) for row in trials})
    output: list[dict[str, Any]] = []
    for controller, scenario in groups:
        group_trials = [
            row
            for row in trials
            if row["controller"] == controller and row["scenario"] == scenario
        ]
        group_timings = [
            row
            for row in timings
            if row["controller"] == controller and row["scenario"] == scenario
        ]
        total = len(group_trials)
        success_count = sum(row["success"] for row in group_trials)
        collision_count = sum(row["collision"] for row in group_trials)
        deadlock_timeout_count = sum(
            row["deadlock"] + row["timeout"] for row in group_trials
        )
        if success_count + collision_count + deadlock_timeout_count != total:
            raise ValueError("primary outcome categories do not close")
        successful_paths = [
            row["path_length_m"]
            for row in group_trials
            if row["success"] and row["path_length_m"] is not None
        ]
        successful_times = [
            row["time_to_goal_s"]
            for row in group_trials
            if row["success"] and row["time_to_goal_s"] is not None
        ]
        compute_times = [row["compute_time_ms"] for row in group_timings]
        timing_stats = {
            "mean": statistics.fmean(compute_times) if compute_times else None,
            "minimum": min(compute_times) if compute_times else None,
            "maximum": max(compute_times) if compute_times else None,
            "p95": percentile(compute_times, 0.95),
            "p99": percentile(compute_times, 0.99),
            "deadline_miss_rate": (
                sum(row["deadline_miss"] for row in group_timings)
                / len(group_timings)
                if group_timings
                else None
            ),
        }
        output.append(
            {
                "controller": controller,
                "scenario": scenario,
                "trial_count": total,
                "success_rate": success_count / total,
                "collision_rate": collision_count / total,
                "deadlock_timeout_rate": deadlock_timeout_count / total,
                "successful_path_length_m": _successful_statistics(successful_paths),
                "successful_time_to_goal_s": _successful_statistics(successful_times),
                "planner_compute_time_ms": timing_stats,
            }
        )
    return output

def aggregate_csv_files(
    trial_csv: Path,
    timing_csv: Path,
) -> list[dict[str, Any]]:
    trials = validate_trial_rows(_read_csv(trial_csv, TRIAL_FIELDS))
    validate_comparative_metadata(trials)
    timings = validate_timing_rows(
        _read_csv(timing_csv, TIMING_FIELDS), trials
    )
    return aggregate_metrics(trials, timings)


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


def _arguments():
    import argparse

    parser = argparse.ArgumentParser(description="Validate and aggregate shared QBot trial and planner metrics.")
    parser.add_argument("trial_csv", type=Path)
    parser.add_argument("planner_timing_csv", type=Path)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def main() -> None:
    arguments = _arguments()
    summary = aggregate_csv_files(arguments.trial_csv, arguments.planner_timing_csv)
    text = json.dumps(summary, indent=2, sort_keys=True)
    if arguments.output_json is not None:
        output = arguments.output_json.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)



@lru_cache(maxsize=1)
def _metric_collector_class():
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from std_msgs.msg import String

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

    MetricCollector.__qualname__ = "MetricCollector"
    return MetricCollector


def __getattr__(name: str):
    if name == "MetricCollector":
        return _metric_collector_class()
    raise AttributeError(name)


def metric_collector_main(args: Optional[list[str]] = None) -> None:
    import rclpy
    from rclpy.executors import ExternalShutdownException
    MetricCollector = _metric_collector_class()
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
    main()

elif __name__ == "metric_collector":
    from core.metrics import (
        TRIAL_FIELDS, TIMING_FIELDS, MetricCollectorCore, FINAL_EVENT_TYPES, TRIAL_START,
        PlannerTimingRecord, TrialEvent, decode_timing_record, decode_trial_event,
        metric_collector_main as main, _metric_collector_class,
    )
