#!/usr/bin/env python3
"""Summarize complete, official real-test trial rows without inventing outcomes."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


REAL_TEST_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REAL_TEST_ROOT / "results" / "trial_results.csv"
DEFAULT_OUTPUT = REAL_TEST_ROOT / "results" / "summary.csv"
INSTANCES = ("baseline", "large_1p5")
SCENARIOS = tuple(f"S{number:03d}" for number in range(1, 101))
FIELDS = (
    "row_type", "instance", "scenario_id", "total_count", "success_count",
    "collision_count", "timeout_count", "deadlock_count", "error_count",
    "success_rate", "baseline_terminal_reason", "large_1p5_terminal_reason",
    "baseline_success", "large_1p5_success",
)


def _read_official_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("trial_results.csv has no official rows")
    expected = {"instance", "scenario_id", "success", "collision", "timeout", "deadlock", "terminal_reason"}
    if not rows[0] or not expected.issubset(rows[0]):
        raise ValueError("trial_results.csv lacks official terminal fields")
    seen: set[tuple[str, str]] = set()
    for row in rows:
        pair = row["instance"], row["scenario_id"]
        if pair in seen:
            raise ValueError(f"multiple official rows for {pair[0]}/{pair[1]}")
        seen.add(pair)
        if pair[0] not in INSTANCES or pair[1] not in SCENARIOS:
            raise ValueError(f"unknown official pair {pair}")
        flags = tuple(int(row[name]) for name in ("success", "collision", "timeout", "deadlock"))
        if any(flag not in (0, 1) for flag in flags) or sum(flags) != 1:
            raise ValueError(f"{pair[0]}/{pair[1]} lacks exactly one terminal flag")
    missing = [(instance, scenario) for scenario in SCENARIOS for instance in INSTANCES if (instance, scenario) not in seen]
    if missing:
        raise ValueError(f"official trial coverage incomplete: missing {len(missing)} pairs; first {missing[0][0]}/{missing[0][1]}")
    return rows


def summarize(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    by_pair = {(row["instance"], row["scenario_id"]): row for row in rows}
    output: list[dict[str, str]] = []
    for instance in INSTANCES:
        relevant = [by_pair[(instance, scenario)] for scenario in SCENARIOS]
        success = sum(int(row["success"]) for row in relevant)
        collision = sum(int(row["collision"]) for row in relevant)
        timeout = sum(int(row["timeout"]) for row in relevant)
        deadlock = sum(int(row["deadlock"]) for row in relevant)
        error = collision + timeout + deadlock
        total = success + error
        output.append({
            "row_type": "instance", "instance": instance, "scenario_id": "",
            "total_count": str(total), "success_count": str(success),
            "collision_count": str(collision), "timeout_count": str(timeout),
            "deadlock_count": str(deadlock), "error_count": str(error),
            "success_rate": f"{success / total:.9f}",
            "baseline_terminal_reason": "", "large_1p5_terminal_reason": "",
            "baseline_success": "", "large_1p5_success": "",
        })
    for scenario in SCENARIOS:
        baseline, large = by_pair[("baseline", scenario)], by_pair[("large_1p5", scenario)]
        output.append({
            "row_type": "scenario_pair", "instance": "", "scenario_id": scenario,
            "total_count": "", "success_count": "", "collision_count": "",
            "timeout_count": "", "deadlock_count": "", "error_count": "", "success_rate": "",
            "baseline_terminal_reason": baseline["terminal_reason"],
            "large_1p5_terminal_reason": large["terminal_reason"],
            "baseline_success": baseline["success"], "large_1p5_success": large["success"],
        })
    return output


def write_summary(rows: list[dict[str, str]], output: Path) -> None:
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    write_summary(summarize(_read_official_rows(args.input)), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
