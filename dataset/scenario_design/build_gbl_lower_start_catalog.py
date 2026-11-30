#!/usr/bin/env python3
"""Stage GBL training variants with one start coordinate lowered."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

from geometry_classifier import classify_provisional, obstacle_boxes, segment_box_distance, segment_hits_box
from geometry_feasibility import geometric_path_check, static_preflight
from route_evidence_catalog import audit_detailed_route


def canonical_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def nearest_obstacle(record: dict, point: tuple[float, float]) -> float:
    return min(segment_box_distance(point, point, box)
               for obstacle in record["obstacles"] for box in obstacle_boxes(obstacle, 0.0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lower-y-m", type=float, default=0.3)
    parser.add_argument("--axis", choices=("x", "y"), default="y")
    args = parser.parse_args()
    if not math.isfinite(args.lower_y_m) or args.lower_y_m <= 0:
        raise ValueError("lower-y-m must be a positive finite distance")
    parents = [json.loads(line) for line in args.parent_manifest.read_text().splitlines() if line.strip()]
    parents = [r for r in parents if str(r.get("source_scenario_id", "")).startswith("GBL_")
               and r.get("partition") == "TRAIN_POOL" and r.get("approval_state") == "APPROVED"
               and r.get("reviewer_status") == "APPROVED"
               and r.get("live_feasibility_status") == "GAZEBO_CERTIFIED"]
    if len(parents) != 16:
        raise ValueError(f"expected 16 approved certified GBL training parents, found {len(parents)}")
    args.output.mkdir(parents=True, exist_ok=False)
    candidates, evidence = [], []
    for parent in parents:
        row = deepcopy(parent)
        original_start = deepcopy(parent["start"])
        row["start"][args.axis] = round(float(original_start[args.axis]) - args.lower_y_m, 9)
        identity = {"schema_version": "gbl-lower-start-coordinate-1.0", "axis": args.axis,
                    "parent_scenario_instance_id": parent["scenario_instance_id"],
                    "parent_configuration_hash": parent["configuration_hash"],
                    "start": row["start"], "goal": row["goal"], "obstacles": row["obstacles"]}
        config_hash = canonical_hash(identity)
        row.update({"scenario_instance_id": "CAND_" + config_hash[:16],
                    "configuration_hash": config_hash,
                    "source_scenario_id": parent["source_scenario_id"] + "__LOW" + args.axis.upper(),
                    "parent_scenario_instance_id": parent["scenario_instance_id"],
                    "start_variation": {"kind": "LOWER_WORLD_" + args.axis.upper(),
                                        "axis": args.axis, "delta_m": -args.lower_y_m,
                                        "original_start": original_start},
                    "approval_state": "REQUIRES_APPROVAL", "reviewer_status": "PENDING_REVIEW",
                    "reviewer_decision_id": None, "candidate_status": "DRAFT_NOT_GAZEBO_CERTIFIED",
                    "live_feasibility_status": "NOT_EVALUATED", "live_feasibility_evidence_id": None,
                    "feasibility": {"status": "NOT_EVALUATED", "method": "NONE", "evidence": None}})
        start = (float(row["start"]["x"]), float(row["start"]["y"]))
        old_start = (float(original_start["x"]), float(original_start["y"]))
        goal = (float(row["goal"]["x"]), float(row["goal"]["y"]))
        static = static_preflight(row, 2.5, .175, .20)
        route = audit_detailed_route(row, world_half_extent_m=2.5, robot_radius_m=.175,
                                     clearance_m=.20, resolution_m=.05)
        row["route_evidence"] = route["route_evidence"]
        classification = classify_provisional(row)
        coarse = geometric_path_check(row, 2.5, .175, .10, .20)
        blocked = any(segment_hits_box(start, goal, box) for obstacle in row["obstacles"]
                      for box in obstacle_boxes(obstacle, 0.0))
        passed = (static["status"] == "STATIC_PREFLIGHT_PASS" and blocked
                  and route["status"] == "COMPLETE_DETAILED_ROUTE_AUDIT"
                  and coarse["GEOMETRIC_PATH_EXISTS"]
                  and classification["primary_family"] == "FRONTAL_BLOCKAGE")
        row["primary_family"] = classification["primary_family"]
        row["family_reason"] = "DERIVED_FROM_NEW_STATIC_ROUTE_AUDIT_PENDING_REVIEW"
        row["feasibility_status"] = static["status"] if passed else "EXCLUDED_PENDING_RESOLUTION"
        evidence.append({"scenario_instance_id": row["scenario_instance_id"],
                         "source_scenario_id": row["source_scenario_id"],
                         "parent_scenario_instance_id": parent["scenario_instance_id"],
                         "configuration_hash": config_hash, "passed": passed,
                         "static_preflight": static, "blocked_direct_segment": blocked,
                         "route_audit": route, "classification": classification,
                         "coarse_grid_check": coarse,
                         "old_obstacle_distance_m": nearest_obstacle(parent, old_start),
                         "new_obstacle_distance_m": nearest_obstacle(row, start),
                         "old_goal_distance_m": math.dist(old_start, goal),
                         "new_goal_distance_m": math.dist(start, goal),
                         "spawn_visibility": "NOT_OBSERVED", "gazebo_status": "NOT_CERTIFIED"})
        candidates.append(row)
        print(f"{row['source_scenario_id']}: {'PASS' if passed else 'NEEDS_REVIEW'}", flush=True)
    for name, values in (("candidates.jsonl", candidates), ("geometry_evidence.jsonl", evidence)):
        with (args.output / name).open("x", encoding="utf-8") as stream:
            for value in values:
                stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    summary = {"status": "DRAFT_NOT_GAZEBO_CERTIFIED", "count": len(candidates),
               "static_pass_count": sum(item["passed"] for item in evidence),
               "start_axis": args.axis, "start_offset_m": -args.lower_y_m,
               "parent_manifest": str(args.parent_manifest.resolve()),
               "unchanged_axis_and_yaw_preserved": True, "original_goal_and_obstacles_preserved": True}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
