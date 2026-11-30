#!/usr/bin/env python3
"""Evaluate proposed corrections to the nine mixed-family GBL drafts.

Results are provisional; this does not approve, certify or activate scenarios.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from geometry_classifier import classify_provisional, obstacle_boxes, segment_hits_box
from geometry_feasibility import geometric_path_check, static_preflight
from partition_contract import propose_partitions
from route_evidence_catalog import audit_detailed_route
from scenario_design import candidate_record, load_yaml


ADJUSTMENTS = {
    "GBL_B_01": (-.2, 0), "GBL_B_02": (-.2, 0),
    "GBL_B_03": (-.1, 0), "GBL_B_04": (-.2, 0),
    "GBL_C_04": (.1, 0), "GBL_E_01": (0, .4),
    "GBL_E_02": (.1, .4), "GBL_E_03": (0, .4),
    "GBL_E_04": (.1, .2),
}


def build(drafts: Path, library_path: Path, output: Path) -> None:
    library = load_yaml(library_path)["obstacles"]
    records = [json.loads(line) for line in drafts.read_text().splitlines() if line.strip()]
    if len(records) != 20:
        raise ValueError("expected exactly 20 task-table drafts")
    rows, evidence = [], []
    for old in records:
        source = old["source_scenario_id"]
        dx, dy = ADJUSTMENTS.get(source, (0, 0))
        obstacle = old["obstacles"][0]
        scenario = {"scenario_id": source, "seed": 0, "start": old["start"],
                    "goal": {"x": old["goal"]["x"], "y": round(old["goal"]["y"] + dy, 6)},
                    "obstacles": [{"obstacle_id": "O01", "library_key": obstacle["source_library_key"],
                                   "x": round(obstacle["pose"]["x_m"] + dx, 6),
                                   "y": obstacle["pose"]["y_m"], "yaw": obstacle["pose"]["yaw_rad"]}]}
        row = candidate_record(scenario, library, old["source_hashes"])
        row.update({"geometry_template_group": old["geometry_template_group"],
                    "geometry_template_group_method": "TASK_SPECIFIED_ATOMIC_GROUP",
                    "intended_primary_family": "FRONTAL_BLOCKAGE",
                    "candidate_status": "DRAFT_NOT_GAZEBO_CERTIFIED",
                    "parent_scenario_instance_id": old["scenario_instance_id"],
                    "adjustment": {"obstacle_x_delta_m": dx, "goal_y_delta_m": dy},
                    "geometry_provenance": "PROVISIONAL_TABLE_RECONSTRUCTION_AND_EXPLICIT_ADJUSTMENT"})
        static = static_preflight(row, 2.5, .175, .20)
        paths = [geometric_path_check(row, 2.5, .175, res, .20) for res in (.05, .10)]
        route = audit_detailed_route(row, world_half_extent_m=2.5, robot_radius_m=.175, clearance_m=.20)
        row["route_evidence"] = route["route_evidence"]
        classification = classify_provisional(row)
        start = (row["start"]["x"], row["start"]["y"])
        goal = (row["goal"]["x"], row["goal"]["y"])
        blocked = any(segment_hits_box(start, goal, box) for item in row["obstacles"] for box in obstacle_boxes(item, 0))
        path = paths[0]["path_xy"]
        length = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        passed = (static["status"] == "STATIC_PREFLIGHT_PASS" and all(x["GEOMETRIC_PATH_EXISTS"] for x in paths)
                  and blocked and classification["primary_family"] == "FRONTAL_BLOCKAGE")
        row["primary_family"] = classification["primary_family"]
        row["feasibility_status"] = static["status"] if passed else "EXCLUDED_PENDING_RESOLUTION"
        rows.append(row)
        evidence.append({"scenario_instance_id": row["scenario_instance_id"], "source_scenario_id": source,
                         "configuration_hash": row["configuration_hash"], "passed": passed,
                         "static_preflight": static, "blocked_direct_segment": blocked,
                         "route_audit": route, "classification": classification,
                         "grid_checks": paths, "grid_path_length_m": length,
                         "straight_distance_m": math.dist(start, goal),
                         "spawn_camera_visibility": "NOT_OBSERVED_IN_GAZEBO",
                         "kinematic_execution": "NOT_VERIFIED"})
    partitions = propose_partitions(rows)
    output.mkdir(parents=True, exist_ok=True)
    for name, values in (("candidates.jsonl", rows), ("geometry_evidence.jsonl", evidence),
                         ("proposed_partitions.jsonl", partitions)):
        path = output / name
        with path.open("x", encoding="utf-8") as stream:
            for value in values:
                stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"candidate_count": len(rows), "geometric_pass": sum(x["passed"] for x in evidence),
                      "partition_counts": {name: sum(p["partition"] == name for p in partitions)
                                           for name in sorted({p["partition"] for p in partitions})},
                      "status": "PROVISIONAL_NOT_CERTIFIED"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drafts", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.drafts, args.library, args.output)
