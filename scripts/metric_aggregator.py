#!/usr/bin/env python3
"""Validate and aggregate shared QBot trial and planner metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
from typing import Any, Iterable, Optional

from metric_collector import TIMING_FIELDS, TRIAL_FIELDS
from planner_timing import ALLOWED_CONTROLLERS, DEADLINE_BUDGET_MS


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


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial_csv", type=Path)
    parser.add_argument("planner_timing_csv", type=Path)
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def main() -> None:
    arguments = _arguments()
    summary = aggregate_csv_files(
        arguments.trial_csv, arguments.planner_timing_csv
    )
    text = json.dumps(summary, indent=2, sort_keys=True)
    if arguments.output_json is not None:
        output = arguments.output_json.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
