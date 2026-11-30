#!/usr/bin/env python3
"""Render audit plots directly from the official summary CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


REAL_TEST_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = REAL_TEST_ROOT / "results" / "summary.csv"
DEFAULT_OUTPUT = REAL_TEST_ROOT / "results" / "plots"
INSTANCES = ("baseline", "large_1p5")
ERRORS = ("collision", "timeout", "deadlock")


def read_summary(summary_path: Path) -> tuple[dict[str, dict[str, int]], list[dict[str, str]]]:
    with summary_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    aggregates = {row["instance"]: row for row in rows if row.get("row_type") == "instance"}
    if set(aggregates) != set(INSTANCES):
        raise ValueError("summary must contain exactly the baseline and large_1p5 aggregate rows")
    output: dict[str, dict[str, int]] = {}
    for instance, row in aggregates.items():
        values = {field: int(row[field]) for field in ("total_count", "success_count", "error_count", "collision_count", "timeout_count", "deadlock_count")}
        if values["total_count"] != values["success_count"] + values["error_count"]:
            raise ValueError(f"invalid aggregate arithmetic for {instance}")
        if values["error_count"] != sum(values[f"{kind}_count"] for kind in ERRORS):
            raise ValueError(f"invalid error arithmetic for {instance}")
        output[instance] = values
    scenarios = [row for row in rows if row.get("row_type") == "scenario_pair"]
    expected = [f"S{number:03d}" for number in range(1, 101)]
    if [row.get("scenario_id") for row in scenarios] != expected:
        raise ValueError("summary must preserve every S001-S100 scenario pair")
    return output, scenarios


def plot(aggregates: dict[str, dict[str, int]], scenarios: list[dict[str, str]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = list(INSTANCES)
    x = range(len(labels))
    success = [aggregates[label]["success_count"] for label in labels]
    errors = [aggregates[label]["error_count"] for label in labels]

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar([item - 0.2 for item in x], success, width=0.4, label="success")
    axis.bar([item + 0.2 for item in x], errors, width=0.4, label="error")
    axis.set_xticks(list(x), labels)
    axis.set_ylabel("Official run count")
    axis.set_title("Official success and error counts")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "baseline_vs_large.png", dpi=150)
    plt.close(figure)

    scenario_labels = [row["scenario_id"] for row in scenarios]
    scenario_x = list(range(len(scenario_labels)))
    baseline_success = [int(row["baseline_success"]) for row in scenarios]
    large_success = [int(row["large_1p5_success"]) for row in scenarios]
    figure, axis = plt.subplots(figsize=(16, 5))
    axis.bar([value - 0.22 for value in scenario_x], baseline_success, width=0.44, label="baseline success")
    axis.bar([value + 0.22 for value in scenario_x], large_success, width=0.44, label="large_1p5 success")
    axis.set_xticks(scenario_x, scenario_labels, rotation=90, fontsize=6)
    axis.set_ylabel("Success flag")
    axis.set_title("Official success by frozen scenario")
    axis.legend(ncol=2)
    figure.tight_layout()
    figure.savefig(output_dir / "success_error_count.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4))
    bottom = [0, 0]
    for kind in ERRORS:
        counts = [aggregates[label][f"{kind}_count"] for label in labels]
        axis.bar(labels, counts, bottom=bottom, label=kind)
        bottom = [prior + count for prior, count in zip(bottom, counts)]
    axis.set_ylabel("Official error count")
    axis.set_title("Official terminal error breakdown")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "error_breakdown.png", dpi=150)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    aggregates, scenarios = read_summary(args.summary)
    plot(aggregates, scenarios, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
