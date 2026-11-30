#!/usr/bin/env python3
"""Derive certified-candidate start/goal variants without changing obstacle geometry.

This tool deliberately makes a *new* scenario identity for every placement.
It never rewrites an approved parent scenario or its certified world.  The
caller must run the normal materialization and Gazebo certification steps
before using the resulting catalog for collection.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

from geometry_feasibility import geometric_path_check, static_preflight


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
                    encoding="utf-8")


def base_record(manifest: Path, scenario_id: str) -> dict[str, Any]:
    records = [record for record in read_jsonl(manifest)
               if record.get("scenario_instance_id") == scenario_id]
    if len(records) != 1:
        raise ValueError(f"expected exactly one parent scenario {scenario_id!r}")
    record = records[0]
    if record.get("partition") != "TRAIN_POOL":
        raise ValueError("parent scenario must be in TRAIN_POOL")
    if record.get("approval_state") != "APPROVED" or record.get("reviewer_status") != "APPROVED":
        raise ValueError("parent scenario must be approved")
    if record.get("live_feasibility_status") != "GAZEBO_CERTIFIED":
        raise ValueError("parent scenario must have a Gazebo certificate")
    return record


def build_variant(parent: dict[str, Any], *, ordinal: int, seed: int,
                  start: tuple[float, float], goal: tuple[float, float]) -> dict[str, Any]:
    record = deepcopy(parent)
    start_yaw = math.atan2(goal[1] - start[1], goal[0] - start[0])
    placement = {
        "parent_scenario_instance_id": parent["scenario_instance_id"],
        "parent_configuration_hash": parent["configuration_hash"],
        "scramble_seed": seed,
        "ordinal": ordinal,
        "start": {"x": round(start[0], 9), "y": round(start[1], 9), "yaw": round(start_yaw, 9)},
        "goal": {"x": round(goal[0], 9), "y": round(goal[1], 9)},
    }
    config = {
        "schema_version": "start-goal-scramble-1.0",
        "placement": placement,
        "obstacles": record["obstacles"],
        "primary_family": record["primary_family"],
        "partition": "TRAIN_POOL",
    }
    configuration_hash = canonical_hash(config)
    record.update({
        "schema_version": "candidate-1.0",
        "scenario_instance_id": f"CAND_{configuration_hash[:16]}",
        "configuration_hash": configuration_hash,
        "source_scenario_id": f"{parent['source_scenario_id']}__SG{ordinal:03d}",
        "start": placement["start"],
        "goal": placement["goal"],
        "live_feasibility_status": "NOT_EVALUATED",
        "live_feasibility_evidence_id": None,
        "scramble_provenance": placement,
    })
    return record


def build_catalog(*, parent: dict[str, Any], count: int, seed: int,
                  world_half_extent_m: float, robot_radius_m: float,
                  clearance_m: float, min_start_goal_distance_m: float,
                  resolutions_m: tuple[float, ...], ordinal_offset: int = 0,
                  forbidden_placements: set[tuple[float, float, float, float]] | None = None,
                  forbidden_ids: set[str] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if count < 1 or min_start_goal_distance_m <= 0.0:
        raise ValueError("count and min_start_goal_distance_m must be positive")
    limit = world_half_extent_m - robot_radius_m - clearance_m
    if limit <= 0.0:
        raise ValueError("no safe world interior after robot and clearance inflation")
    rng = random.Random(seed)
    variants: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    used_placements = set() if forbidden_placements is None else set(forbidden_placements)
    used_ids = set() if forbidden_ids is None else set(forbidden_ids)
    attempts = 0
    max_attempts = count * 20_000
    while len(variants) < count and attempts < max_attempts:
        attempts += 1
        start = (rng.uniform(-limit, limit), rng.uniform(-limit, limit))
        goal = (rng.uniform(-limit, limit), rng.uniform(-limit, limit))
        if math.dist(start, goal) < min_start_goal_distance_m:
            continue
        key = tuple(round(value, 6) for value in (*start, *goal))
        if key in used_placements:
            continue
        candidate = build_variant(parent, ordinal=ordinal_offset + len(variants) + 1, seed=seed,
                                  start=start, goal=goal)
        if candidate["scenario_instance_id"] in used_ids:
            continue
        preflight = static_preflight(candidate, world_half_extent_m, robot_radius_m, clearance_m)
        paths = [geometric_path_check(candidate, world_half_extent_m, robot_radius_m,
                                      resolution, clearance_m)
                 for resolution in resolutions_m]
        if preflight["status"] != "STATIC_PREFLIGHT_PASS" or not all(
                item["GEOMETRIC_PATH_EXISTS"] for item in paths):
            continue
        used_placements.add(key)
        used_ids.add(candidate["scenario_instance_id"])
        variants.append(candidate)
        evidence.append({
            "schema_version": "scrambled-start-goal-static-evidence-1.0",
            "scenario_instance_id": candidate["scenario_instance_id"],
            "configuration_hash": candidate["configuration_hash"],
            "parent_scenario_instance_id": parent["scenario_instance_id"],
            "static_preflight": preflight,
            "geometric_paths": paths,
            "status": "PASS_SYNTHETIC",
        })
    if len(variants) != count:
        raise RuntimeError(f"only generated {len(variants)} valid variants after {attempts} attempts")
    return variants, evidence


def main() -> None:
    parser = argparse.ArgumentParser(description="Create new immutable start/goal variants")
    parser.add_argument("--parent-manifest", type=Path, required=True)
    parser.add_argument("--parent-scenario-id", required=True)
    parser.add_argument("--out-catalog", type=Path, required=True)
    parser.add_argument("--out-evidence", type=Path, required=True)
    parser.add_argument("--out-summary", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--ordinal-offset", type=int, default=0)
    parser.add_argument("--append-catalog", type=Path,
                        help="Preserve prior variants and append distinct new placements.")
    parser.add_argument("--append-evidence", type=Path,
                        help="Preserve prior static evidence when appending placements.")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--world-half-extent-m", type=float, required=True)
    parser.add_argument("--robot-radius-m", type=float, required=True)
    parser.add_argument("--clearance-m", type=float, required=True)
    parser.add_argument("--min-start-goal-distance-m", type=float, required=True)
    parser.add_argument("--resolutions-m", type=float, nargs="+", required=True)
    args = parser.parse_args()
    parent = base_record(args.parent_manifest.resolve(), args.parent_scenario_id)
    existing = [] if args.append_catalog is None else read_jsonl(args.append_catalog.resolve())
    existing_evidence = ([] if args.append_evidence is None
                         else read_jsonl(args.append_evidence.resolve()))
    if existing_evidence and len(existing_evidence) != len(existing):
        raise RuntimeError("existing catalog and static evidence counts differ")
    placements = {
        tuple(round(float(record[key][axis]), 6) for key, axis in
              (("start", "x"), ("start", "y"), ("goal", "x"), ("goal", "y")))
        for record in existing
    }
    existing_ids = {str(record["scenario_instance_id"]) for record in existing}
    variants, evidence = build_catalog(
        parent=parent, count=args.count, seed=args.seed,
        world_half_extent_m=args.world_half_extent_m, robot_radius_m=args.robot_radius_m,
        clearance_m=args.clearance_m, min_start_goal_distance_m=args.min_start_goal_distance_m,
        resolutions_m=tuple(args.resolutions_m), ordinal_offset=args.ordinal_offset,
        forbidden_placements=placements, forbidden_ids=existing_ids,
    )
    if len({record["scenario_instance_id"] for record in existing + variants}) != len(existing) + len(variants):
        raise RuntimeError("duplicate scenario identity while appending")
    write_jsonl(args.out_catalog.resolve(), existing + variants)
    write_jsonl(args.out_evidence.resolve(), existing_evidence + evidence)
    summary = {
        "schema_version": "scrambled-start-goal-catalog-1.0",
        "status": "PASS_SYNTHETIC_PENDING_GAZEBO_CERTIFICATION",
        "parent_scenario_instance_id": parent["scenario_instance_id"],
        "parent_configuration_hash": parent["configuration_hash"],
        "count": len(existing) + len(variants), "new_count": len(variants), "seed": args.seed,
        "constraints": {
            "world_half_extent_m": args.world_half_extent_m,
            "robot_radius_m": args.robot_radius_m,
            "minimum_navigation_clearance_m": args.clearance_m,
            "min_start_goal_distance_m": args.min_start_goal_distance_m,
            "resolutions_m": args.resolutions_m,
        },
        "catalog_sha256": hashlib.sha256(args.out_catalog.resolve().read_bytes()).hexdigest(),
        "static_evidence_sha256": hashlib.sha256(args.out_evidence.resolve().read_bytes()).hexdigest(),
    }
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
