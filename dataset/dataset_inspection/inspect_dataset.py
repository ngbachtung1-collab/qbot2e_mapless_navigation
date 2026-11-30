#!/usr/bin/env python3
"""Read-only inventory for available QBot2e dataset sources."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


REQUIRED_COLUMNS = {"run_id", "instance", "scenario_id", "terminal_reason", "checkpoint_id", "scenario_manifest_checksum"}


def inventory(trials_path: Path) -> dict[str, Any]:
    with trials_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not REQUIRED_COLUMNS.issubset(rows[0]):
        missing = REQUIRED_COLUMNS - (set(rows[0]) if rows else set())
        raise ValueError(f"trial source is missing required columns: {sorted(missing)}")
    outcomes = Counter(row["terminal_reason"] for row in rows)
    instances = Counter(row["instance"] for row in rows)
    checksums = sorted({row["scenario_manifest_checksum"] for row in rows})
    checkpoints = sorted({row["checkpoint_id"] for row in rows})
    return {
        "status": "PASS_SYNTHETIC",
        "source_kind": "structured_evaluation_results",
        "source_path": str(trials_path),
        "run_count": len(rows),
        "unique_run_id_count": len({row["run_id"] for row in rows}),
        "scenario_source_id_count": len({row["scenario_id"] for row in rows}),
        "instances": dict(sorted(instances.items())),
        "terminal_outcomes": dict(sorted(outcomes.items())),
        "scenario_manifest_checksums": checksums,
        "checkpoint_ids": checkpoints,
        "available_fields": sorted(rows[0]),
        "not_recorded": [
            "scenario_instance_id", "approved_family_id", "raw_depth_frame_refs",
            "actor_history_refs", "transition_ledger", "replay_insertions",
            "minibatch_membership", "actor_pre_noise_proposals", "training_episode_counter",
        ],
        "interpretation_limits": [
            "No family is derived from terminal outcome.",
            "These evaluation rows do not satisfy collection quotas.",
            "No depth, replay, or actor-output analysis can be constructed from this source alone.",
        ],
    }


def classify_runs(trials_path: Path, catalog_path: Path) -> list[dict[str, str]]:
    """Join source scenario IDs to an S candidate catalog without outcome-based labels."""
    catalog: dict[str, dict[str, Any]] = {}
    for line in catalog_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        source_id = record["source_scenario_id"]
        if source_id in catalog:
            raise ValueError(f"duplicate source_scenario_id in catalog: {source_id}")
        catalog[source_id] = record
    with trials_path.open(newline="", encoding="utf-8") as handle:
        trials = list(csv.DictReader(handle))
    joined = []
    for trial in trials:
        candidate = catalog.get(trial["scenario_id"])
        joined.append({
            "run_id": trial["run_id"],
            "source_scenario_id": trial["scenario_id"],
            "scenario_instance_id": candidate["scenario_instance_id"] if candidate else "UNKNOWN",
            "configuration_hash": candidate["configuration_hash"] if candidate else "UNKNOWN",
            "family_id": candidate["primary_family"] if candidate else "UNKNOWN",
            "join_status": "CANDIDATE_MATCH_REQUIRES_APPROVAL" if candidate else "UNMATCHED",
            "classification_reason": candidate["family_reason"] if candidate else "NO_CATALOG_MATCH",
        })
    return joined


def outcome_estimands(trials_path: Path) -> dict[str, Any]:
    """Compute only O1 when source records contain episode terminal outcomes."""
    with trials_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_instance: dict[str, Counter[str]] = {}
    for row in rows:
        by_instance.setdefault(row["instance"], Counter())[row["terminal_reason"]] += 1
    o1 = []
    for instance, counts in sorted(by_instance.items()):
        denominator = sum(counts.values())
        for outcome, count in sorted(counts.items()):
            o1.append({"scope": instance, "outcome": outcome, "count": count, "denominator": denominator, "fraction": count / denominator})
    return {
        "O1_episode_outcomes": {"status": "PASS_SYNTHETIC", "rows": o1, "source": str(trials_path)},
        "O2_transition_outcomes": {"status": "NOT_OBSERVABLE", "reason": "no transition ledger or terminal linkage"},
        "O3_stored_replay": {"status": "NOT_OBSERVABLE", "reason": "no immutable replay snapshot"},
        "O4_sampled_minibatches": {"status": "NOT_OBSERVABLE", "reason": "no sampled-update membership log"},
        "O5_behavior_stages": {"status": "NOT_OBSERVABLE", "reason": "no reviewed behavior segments"},
        "interpretation_limit": "O1 is an evaluation-episode composition, not a training/replay or family distribution.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("inventory", "classify-runs", "outcomes"))
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "inventory":
        args.out.write_text(json.dumps(inventory(args.trials), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    elif args.command == "classify-runs":
        if args.catalog is None:
            raise SystemExit("classify-runs requires --catalog")
        rows = classify_runs(args.trials, args.catalog)
        with args.out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["run_id"])
            writer.writeheader()
            writer.writerows(rows)
    else:
        args.out.write_text(json.dumps(outcome_estimands(args.trials), indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
