#!/usr/bin/env python3
"""Derive SIMPLE_STATIC_V1 labels from immutable frozen C6 Level-A rows."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

from sim09_step_evaluator import evaluate_sim09_step
from tld3_training_core import RewardConfig


MAX_GOAL_DISTANCE_M = math.sqrt(50.0)
GOAL_DISTANCE_VECTOR_INDEX = 18


def rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number}: expected JSON object")
                yield value


def goal_distance(row: dict[str, Any], field: str) -> float:
    vector = row.get(field)
    if not isinstance(vector, list) or len(vector) != 22:
        raise ValueError(f"{row.get('ledger_row_id')}: invalid {field}")
    value = float(vector[GOAL_DISTANCE_VECTOR_INDEX])
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{row.get('ledger_row_id')}: invalid normalized goal distance")
    return value * MAX_GOAL_DISTANCE_M


def derive(*, project_root: Path, inclusion: Path, output: Path) -> dict[str, Any]:
    root = project_root.resolve()
    source_cache: dict[Path, dict[str, dict[str, Any]]] = {}
    reward = RewardConfig()
    reward.validate()
    counts: Counter[str] = Counter()
    rejected: list[dict[str, str]] = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as target:
        for ref in rows(inclusion):
            counts["references"] += 1
            try:
                source_path = (root / str(ref["source_level_a_path"])).resolve()
                if root not in source_path.parents:
                    raise ValueError("source path escapes project root")
                if source_path not in source_cache:
                    source_cache[source_path] = {
                        str(item.get("ledger_row_id")): item for item in rows(source_path)
                    }
                source = source_cache[source_path][str(ref["source_ledger_row_id"])]
                if source.get("ledger_row_sha256") != ref.get("level_a_row_sha256"):
                    raise ValueError("Level-A hash mismatch")
                previous = goal_distance(source, "observation_t")
                current = goal_distance(source, "observation_tp1")
                reason = str(source.get("terminal_reason", "NONE"))
                success, collision = reason == "GOAL", reason == "COLLISION"
                timeout = bool(source.get("truncated")) or reason == "TIMEOUT"
                if bool(source.get("terminated")) != (success or collision):
                    raise ValueError("terminated flag disagrees with terminal reason")
                result = evaluate_sim09_step(
                    previous_goal_distance_m=previous,
                    current_goal_distance_m=current,
                    collision=collision,
                    goal_threshold_m=0.15,
                    episode_step_limit=timeout,
                    environment_step_limit=False,
                    reward_config=reward,
                    previous_dynamic_distance_m=None,
                    current_dynamic_distance_m=None,
                    step_penalty=0.0,
                    reward_scale=1.0,
                    nearest_depth_normalized=1.0,
                    depth_near_range_m=0.15,
                    depth_far_range_m=6.0,
                    static_collision_distance_m=0.15,
                    static_safe_distance_m=0.85,
                    static_proximity_max_penalty=0.0,
                )
                item = {
                    "schema_version": "c6-simple-static-reward-derived-1.0",
                    "reward_version": "SIMPLE_STATIC_V1",
                    "source_level_a_path": ref["source_level_a_path"],
                    "source_ledger_row_id": ref["source_ledger_row_id"],
                    "source_level_a_sha256": ref["level_a_row_sha256"],
                    "origin": ref["origin"],
                    "run_id": ref["run_id"],
                    "scenario_instance_id": source.get("scenario_instance_id"),
                    "configuration_hash": source.get("configuration_hash"),
                    "episode_id": source.get("episode_id"),
                    "step_id": source.get("step_id"),
                    "history_source_ref": source.get("history_source_ref"),
                    "terminated": bool(source.get("terminated")),
                    "truncated": bool(source.get("truncated")),
                    "terminal_reason": reason,
                    "td3_bootstrap_terminal": result.bootstrap_terminal,
                    "previous_goal_distance_m": previous,
                    "current_goal_distance_m": current,
                    "old_reward_total": source.get("reward_total"),
                    "new_environment_reward": result.environment_reward,
                    "new_training_reward": result.training_reward,
                    "new_real_reward": result.real_reward,
                    "new_reward_components": {
                        "progress": result.progress_reward,
                        "dynamic_clearance": 0.0,
                        "time_penalty": 0.0,
                        "static_proximity": 0.0,
                        "terminal": result.terminal_reward,
                    },
                }
                target.write(json.dumps(item, sort_keys=True, separators=(",", ":")) + "\n")
                counts["derived"] += 1
                counts[f"origin:{ref['origin']}"] += 1
            except (KeyError, TypeError, ValueError, OSError) as exc:
                rejected.append({
                    "source_level_a_path": str(ref.get("source_level_a_path")),
                    "source_ledger_row_id": str(ref.get("source_ledger_row_id")),
                    "reason": str(exc),
                })
    summary = {
        "schema_version": "c6-simple-static-reward-summary-1.0",
        "reward_version": "SIMPLE_STATIC_V1",
        "input_exact_inclusion": str(inclusion),
        "output": str(output),
        "counts": dict(counts),
        "rejected": rejected,
        "status": "PASS" if not rejected and counts["derived"] == counts["references"] else "FAILED",
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--exact-inclusion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    report = derive(
        project_root=args.project_root,
        inclusion=args.exact_inclusion,
        output=args.output,
    )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["status"] == "PASS" else 2)


if __name__ == "__main__":
    main()
