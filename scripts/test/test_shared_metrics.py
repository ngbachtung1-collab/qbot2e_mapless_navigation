#!/usr/bin/env python3
"""Offline surface tests for shared TLD3/APF/DWA metrics."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

from core.metrics import (  # noqa: E402
    aggregate_csv_files,
    aggregate_metrics,
    validate_comparative_metadata,
    validate_timing_rows,
    validate_trial_rows,
)
from core.metrics import (  # noqa: E402
    TIMING_FIELDS,
    TRIAL_FIELDS,
    MetricCollectorCore,
)
from core.metrics import PlannerTimingRecord, TrialEvent  # noqa: E402


def event(
    event_type: str,
    *,
    trial_id: int = 1,
    controller: str = "apf",
    scenario: str = "symmetric",
    start: float = 100.0,
    timestamp: float | None = None,
    seed: int = 20260807,
) -> TrialEvent:
    return TrialEvent(
        trial_id,
        scenario,
        controller,
        seed,
        start,
        event_type,
        start if timestamp is None else timestamp,
    )


def valid_trial_row(**changes: str) -> dict[str, str]:
    row = {
        "controller": "apf",
        "scenario": "symmetric",
        "trial_id": "1",
        "seed": "17",
        "outcome": "success",
        "success": "1",
        "collision": "0",
        "deadlock": "0",
        "timeout": "0",
        "path_length_m": "2.5",
        "time_to_goal_s": "4.0",
        "planner_cycles": "1",
    }
    row.update(changes)
    return row


class CollectorSurfaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        root = Path(self.temp.name)
        self.trial_path = root / "trial_metrics.csv"
        self.timing_path = root / "planner_timing.csv"
        self.core = MetricCollectorCore(self.trial_path, self.timing_path)

    def tearDown(self) -> None:
        self.core.close()
        self.temp.cleanup()

    def test_path_time_outcome_and_cycle_linkage(self) -> None:
        self.core.update_pose(0.0, 0.0)
        self.core.handle_trial_event(event("TRIAL_START"))
        self.core.update_pose(3.0, 4.0)
        self.core.update_pose(6.0, 8.0)
        timing = self.core.handle_timing(
            PlannerTimingRecord("apf", "symmetric", 1, 1, 40.0)
        )
        row = self.core.handle_trial_event(event("SUCCESS", timestamp=112.5))
        self.assertEqual(float(row["path_length_m"]), 10.0)
        self.assertEqual(float(row["time_to_goal_s"]), 12.5)
        self.assertEqual(row["planner_cycles"], 1)
        self.assertEqual(timing["deadline_miss"], 1)
        self.assertEqual(sum(row[name] for name in ("success", "collision", "deadlock", "timeout")), 1)

    def test_start_resets_path_origin(self) -> None:
        self.core.update_pose(100.0, -50.0)
        self.core.handle_trial_event(event("TRIAL_START"))
        self.core.update_pose(100.6, -49.2)
        row = self.core.handle_trial_event(event("SUCCESS", timestamp=101.0))
        self.assertAlmostEqual(float(row["path_length_m"]), 1.0)

    def test_failed_trials_have_no_time_to_goal(self) -> None:
        for index, terminal in enumerate(("COLLISION", "DEADLOCK", "TIMEOUT"), 1):
            if index > 1:
                self.core.handle_trial_event(
                    event("TRIAL_START", trial_id=index, start=100.0 + index)
                )
            else:
                self.core.handle_trial_event(event("TRIAL_START"))
            row = self.core.handle_trial_event(
                event(terminal, trial_id=index, start=100.0 if index == 1 else 100.0 + index,
                      timestamp=110.0 + index)
            )
            self.assertEqual(row["time_to_goal_s"], "")

    def test_success_requires_odometry(self) -> None:
        self.core.handle_trial_event(event("TRIAL_START"))
        with self.assertRaisesRegex(ValueError, "no odometry"):
            self.core.handle_trial_event(event("SUCCESS", timestamp=101.0))

    def test_duplicate_or_orphan_records_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "without an active trial"):
            self.core.handle_timing(PlannerTimingRecord("apf", "symmetric", 1, 1, 1.0))
        self.core.handle_trial_event(event("TRIAL_START"))
        record = PlannerTimingRecord("apf", "symmetric", 1, 1, 1.0)
        self.core.handle_timing(record)
        with self.assertRaisesRegex(ValueError, "duplicate planner cycle"):
            self.core.handle_timing(record)
        with self.assertRaisesRegex(ValueError, "identity"):
            self.core.handle_trial_event(event("TIMEOUT", trial_id=2, timestamp=101.0))

    def test_exact_csv_schemas(self) -> None:
        self.core.close()
        with self.trial_path.open(newline="", encoding="utf-8") as stream:
            self.assertEqual(tuple(next(csv.reader(stream))), TRIAL_FIELDS)
        with self.timing_path.open(newline="", encoding="utf-8") as stream:
            self.assertEqual(tuple(next(csv.reader(stream))), TIMING_FIELDS)
        self.core = MetricCollectorCore(self.trial_path, self.timing_path)


class AggregatorSurfaceTests(unittest.TestCase):
    def test_rate_closure_success_only_statistics_and_timing(self) -> None:
        trials = []
        outcomes = ["success"] * 7 + ["collision"] * 2 + ["timeout"]
        for index, outcome in enumerate(outcomes, 1):
            trials.append(
                {
                    "controller": "dwa", "scenario": "maze", "trial_id": index,
                    "seed": 9, "outcome": outcome, "success": int(outcome == "success"),
                    "collision": int(outcome == "collision"), "deadlock": 0,
                    "timeout": int(outcome == "timeout"),
                    "path_length_m": float(index) if outcome == "success" else 999.0,
                    "time_to_goal_s": float(index + 10) if outcome == "success" else None,
                    "planner_cycles": 1,
                }
            )
        timings = [
            {"controller": "dwa", "scenario": "maze", "trial_id": index,
             "cycle_id": 1, "compute_time_ms": float(index), "deadline_miss": 0}
            for index in range(1, 11)
        ]
        summary = aggregate_metrics(trials, timings)[0]
        self.assertEqual(summary["success_rate"], 0.7)
        self.assertEqual(summary["collision_rate"], 0.2)
        self.assertEqual(summary["deadlock_timeout_rate"], 0.1)
        self.assertAlmostEqual(
            summary["success_rate"] + summary["collision_rate"]
            + summary["deadlock_timeout_rate"], 1.0
        )
        self.assertEqual(summary["successful_path_length_m"]["mean"], 4.0)
        self.assertEqual(summary["successful_path_length_m"]["median"], 4.0)
        self.assertAlmostEqual(
            summary["successful_path_length_m"]["stddev_population"], 2.0
        )
        self.assertEqual(summary["successful_time_to_goal_s"]["median"], 14.0)
        self.assertEqual(summary["planner_compute_time_ms"]["minimum"], 1.0)
        self.assertEqual(summary["planner_compute_time_ms"]["maximum"], 10.0)
        self.assertAlmostEqual(summary["planner_compute_time_ms"]["p95"], 9.55)
        self.assertAlmostEqual(summary["planner_compute_time_ms"]["p99"], 9.91)
        self.assertEqual(summary["planner_compute_time_ms"]["deadline_miss_rate"], 0.0)

    def test_deadline_miss_rate_uses_all_cycles(self) -> None:
        trial = {
            "controller": "tld3", "scenario": "deadline", "trial_id": 1,
            "seed": 8, "outcome": "timeout", "success": 0, "collision": 0,
            "deadlock": 0, "timeout": 1, "path_length_m": 0.0,
            "time_to_goal_s": None, "planner_cycles": 100,
        }
        timings = [
            {
                "controller": "tld3", "scenario": "deadline", "trial_id": 1,
                "cycle_id": cycle, "compute_time_ms": 40.0 if cycle <= 5 else 10.0,
                "deadline_miss": int(cycle <= 5),
            }
            for cycle in range(1, 101)
        ]
        summary = aggregate_metrics([trial], timings)[0]
        self.assertEqual(summary["planner_compute_time_ms"]["deadline_miss_rate"], 0.05)

    def test_controller_and_scenario_groups_remain_separate(self) -> None:
        rows = []
        for index, (controller, scenario) in enumerate(
            (("apf", "a"), ("dwa", "a"), ("apf", "b")), 1
        ):
            rows.append({
                "controller": controller, "scenario": scenario, "trial_id": index,
                "seed": 1, "outcome": "success", "success": 1, "collision": 0,
                "deadlock": 0, "timeout": 0, "path_length_m": 1.0,
                "time_to_goal_s": 2.0, "planner_cycles": 0,
            })
        groups = aggregate_metrics(rows, [])
        self.assertEqual(
            {(row["controller"], row["scenario"]) for row in groups},
            {("apf", "a"), ("dwa", "a"), ("apf", "b")},
        )

    def test_corresponding_controller_trials_require_the_same_seed(self) -> None:
        rows = [
            {
                "controller": controller, "scenario": "same-scene", "trial_id": 4,
                "seed": seed, "outcome": "timeout", "success": 0, "collision": 0,
                "deadlock": 0, "timeout": 1, "path_length_m": 1.0,
                "time_to_goal_s": None, "planner_cycles": 0,
            }
            for controller, seed in (("apf", 10), ("dwa", 11))
        ]
        with self.assertRaisesRegex(ValueError, "seed mismatch"):
            validate_comparative_metadata(rows)

    def test_validation_rejects_duplicate_contradictory_missing_nonfinite(self) -> None:
        row = valid_trial_row()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_trial_rows([row, dict(row)])
        with self.assertRaisesRegex(ValueError, "contradictory"):
            validate_trial_rows([valid_trial_row(success="0", collision="1")])
        with self.assertRaisesRegex(ValueError, "missing"):
            validate_trial_rows([valid_trial_row(path_length_m="")])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_trial_rows([valid_trial_row(path_length_m="nan")])

    def test_timing_validation_rejects_orphan_duplicate_and_wrong_deadline(self) -> None:
        trials = validate_trial_rows([valid_trial_row()])
        good = {
            "controller": "apf", "scenario": "symmetric", "trial_id": "1",
            "cycle_id": "1", "compute_time_ms": "40", "deadline_miss": "1",
        }
        with self.assertRaisesRegex(ValueError, "orphan"):
            validate_timing_rows([dict(good, trial_id="2")], trials)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_timing_rows([good, dict(good)], trials)
        with self.assertRaisesRegex(ValueError, "incorrect deadline"):
            validate_timing_rows([dict(good, deadline_miss="0")], trials)

    def test_csv_aggregation_is_deterministic(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            trial_path = root / "trials.csv"
            timing_path = root / "timing.csv"
            with trial_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=TRIAL_FIELDS)
                writer.writeheader()
                writer.writerow(valid_trial_row())
            with timing_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=TIMING_FIELDS)
                writer.writeheader()
                writer.writerow({
                    "controller": "apf", "scenario": "symmetric", "trial_id": 1,
                    "cycle_id": 1, "compute_time_ms": 5, "deadline_miss": 0,
                })
            first = aggregate_csv_files(trial_path, timing_path)
            second = aggregate_csv_files(trial_path, timing_path)
            self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

            output = root / "summary.json"
            command = [sys.executable, str(SCRIPTS.parent / "core" / "metrics.py"),
                       str(trial_path), str(timing_path), "--output-json", str(output)]
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout), first)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), first)

    def test_shared_implementation_has_no_controller_specific_metrics(self) -> None:
        metric_files = sorted(SCRIPTS.glob("*metric*.py"))
        self.assertEqual([path.name for path in metric_files], [])
        collector_source = (SCRIPTS.parent / "core" / "metrics.py").read_text(encoding="utf-8")
        self.assertNotIn("compute_apf_command", collector_source)
        self.assertNotIn("compute_dwa_command", collector_source)
        self.assertNotIn("TLD3Actor", collector_source)

    def test_offline_metrics_import_does_not_require_ros(self) -> None:
        code = (
            "import builtins; original=builtins.__import__; "
            "exec('def guarded(name, *args, **kwargs):\\n"
            " if name == \\\"rclpy\\\" or name.startswith(\\\"rclpy.\\\"):\\n"
            "  raise ModuleNotFoundError(name)\\n"
            " return original(name, *args, **kwargs)'); "
            "builtins.__import__=guarded; import core.metrics; "
            "assert callable(core.metrics.aggregate_csv_files)"
        )
        subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
