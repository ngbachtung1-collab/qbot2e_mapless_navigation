#!/usr/bin/env python3
"""Run frozen scenario-instance pairs through the real-test launch entry point."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess
import sys
from typing import Iterable

import yaml


REAL_TEST_ROOT = Path(__file__).resolve().parents[1]
SCENARIOS_PATH = REAL_TEST_ROOT / "scenarios" / "scenarios.yaml"
DEFAULT_JOURNAL = REAL_TEST_ROOT / "results" / "batch_runs" / "journal.csv"
DEFAULT_OFFICIAL_RESULTS = REAL_TEST_ROOT / "results" / "trial_results.csv"
VALID_INSTANCES = ("baseline", "large_1p5")
RESULT_PATTERN = re.compile(r"\[real_test\]\[result\]\s+(\S+)")
JOURNAL_FIELDS = (
    "started_at_utc", "instance", "scenario_id", "launch_returncode",
    "status", "outcome", "production_result_file", "detail",
)


@dataclass(frozen=True)
class BatchTrial:
    instance: str
    scenario_id: str


def _load_scenarios(path: Path = SCENARIOS_PATH) -> tuple[str, ...]:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    records = document.get("scenarios") if isinstance(document, dict) else None
    if not isinstance(records, list):
        raise ValueError(f"{path} has no scenarios list")
    ids = tuple(record.get("scenario_id") for record in records if isinstance(record, dict))
    if not ids or any(not isinstance(value, str) or not re.fullmatch(r"S\d{3}", value) for value in ids):
        raise ValueError("frozen scenarios require unique SNNN IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("frozen scenario IDs must be unique")
    return ids


def parse_range(value: str, scenarios: tuple[str, ...]) -> tuple[str, ...]:
    try:
        first, last = value.split(":", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("scenario range must be S001:S100") from error
    if first not in scenarios or last not in scenarios:
        raise argparse.ArgumentTypeError("scenario range endpoints must be frozen IDs")
    start, end = scenarios.index(first), scenarios.index(last)
    if start > end:
        raise argparse.ArgumentTypeError("scenario range must be ascending")
    return scenarios[start : end + 1]


def make_plan(instances: Iterable[str], scenarios: tuple[str, ...], resume_from: str | None) -> tuple[BatchTrial, ...]:
    if resume_from is not None:
        if resume_from not in scenarios:
            raise ValueError("--resume-from must be inside --scenario-range")
        scenarios = scenarios[scenarios.index(resume_from) :]
    return tuple(BatchTrial(instance, scenario) for scenario in scenarios for instance in instances)


def recorded_pairs(path: Path) -> set[tuple[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return set()
    with path.open(newline="", encoding="utf-8") as stream:
        return {(row["instance"], row["scenario_id"]) for row in csv.DictReader(stream)}


def _append_journal(path: Path, row: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=JOURNAL_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _capture_outcome(output: str) -> tuple[str, str]:
    match = RESULT_PATTERN.search(output)
    if match is None:
        return "", ""
    result_path = Path(match.group(1))
    try:
        with result_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    except OSError as error:
        return "", f"result capture unreadable: {error}"
    if len(rows) != 1 or not rows[0].get("outcome"):
        return "", "result capture was incomplete"
    return rows[0]["outcome"], ""


def run_plan(
    plan: Iterable[BatchTrial],
    journal: Path,
    *,
    launch_command: tuple[str, ...] = ("ros2", "launch", "qbot2e_sim", "real_test.launch.py"),
    dry_run: bool = False,
    stop_on_failure: bool = False,
) -> int:
    failures = 0
    for trial in plan:
        command = [*launch_command, f"instance:={trial.instance}", f"scenario:={trial.scenario_id}", "mode:=run", "gui:=false"]
        now = datetime.now(timezone.utc).isoformat()
        if dry_run:
            print(" ".join(command))
            continue
        completed = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
        outcome, detail = _capture_outcome(completed.stdout)
        status = "completed" if completed.returncode == 0 and outcome else "failed"
        if status == "failed":
            failures += 1
            if not detail:
                detail = completed.stdout[-2000:].strip() or f"launch exited {completed.returncode} without a captured result"
        _append_journal(journal, {
            "started_at_utc": now,
            "instance": trial.instance,
            "scenario_id": trial.scenario_id,
            "launch_returncode": str(completed.returncode),
            "status": status,
            "outcome": outcome,
            "production_result_file": RESULT_PATTERN.search(completed.stdout).group(1) if RESULT_PATTERN.search(completed.stdout) else "",
            "detail": detail,
        })
        print(f"{trial.instance}/{trial.scenario_id}: {status}" + (f" ({outcome})" if outcome else ""))
        if status == "failed" and stop_on_failure:
            break
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", choices=VALID_INSTANCES, action="append", dest="instances")
    parser.add_argument("--scenario-range", default="S001:S100")
    parser.add_argument("--resume-from")
    parser.add_argument("--journal", type=Path, default=DEFAULT_JOURNAL)
    parser.add_argument("--skip-recorded", action="store_true", help="skip pairs already in official trial_results.csv")
    parser.add_argument("--official-results", type=Path, default=DEFAULT_OFFICIAL_RESULTS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stop-on-failure", action="store_true")
    args = parser.parse_args(argv)
    all_scenarios = _load_scenarios()
    scenarios = parse_range(args.scenario_range, all_scenarios)
    instances = tuple(args.instances) if args.instances else VALID_INSTANCES
    plan = make_plan(instances, scenarios, args.resume_from)
    if args.skip_recorded:
        complete = recorded_pairs(args.official_results)
        plan = tuple(trial for trial in plan if (trial.instance, trial.scenario_id) not in complete)
    return run_plan(plan, args.journal, dry_run=args.dry_run, stop_on_failure=args.stop_on_failure)


if __name__ == "__main__":
    raise SystemExit(main())
