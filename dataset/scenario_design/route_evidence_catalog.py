#!/usr/bin/env python3
"""Derive only provable clear-direct-route evidence for S2 classification."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from math import ceil, hypot
from pathlib import Path
from typing import Any

from geometry_classifier import (box_corners, obstacle_boxes, segment_box_distance,
                                 _segment_distance)
from geometry_feasibility import geometric_path_check


WORLD_BOUNDARIES = ("WORLD_LEFT", "WORLD_RIGHT", "WORLD_BOTTOM", "WORLD_TOP")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_direct_route(record: dict[str, Any], *, world_half_extent_m: float,
                       robot_radius_m: float, clearance_m: float) -> dict[str, Any]:
    required = robot_radius_m + clearance_m
    start = (float(record["start"]["x"]), float(record["start"]["y"]))
    goal = (float(record["goal"]["x"]), float(record["goal"]["y"]))
    usable_limit = world_half_extent_m - required
    boundary_clear = all(abs(value) <= usable_limit for point in (start, goal) for value in point)
    distances = {
        obstacle["object_id"]: min(
            segment_box_distance(start, goal, box) for box in obstacle_boxes(obstacle, 0.0)
        )
        for obstacle in record["obstacles"]
    }
    blocking = sorted(identifier for identifier, distance in distances.items() if distance < required)
    complete = boundary_clear and not blocking
    return {
        "schema_version": "scenario-route-evidence-1.0",
        "scenario_instance_id": record["scenario_instance_id"],
        "configuration_hash": record["configuration_hash"],
        "method": "CLEAR_DIRECT_SEGMENT_CONFIGURATION_SPACE_PROOF",
        "required_center_clearance_m": required,
        "world_usable_center_limit_m": usable_limit,
        "boundary_clear": boundary_clear,
        "minimum_raw_distance_to_direct_segment_by_object_m": distances,
        "blocking_or_close_object_ids": blocking,
        "route_evidence": {
            "complete": complete,
            "corridors": [],
            "interactions": [],
            "reference_route": "DIRECT_START_TO_GOAL_SEGMENT" if complete else "UNRESOLVED",
        },
        "status": "COMPLETE_CLEAR_DIRECT_ROUTE" if complete else "REQUIRES_DETAILED_ROUTE_AUDIT",
        "claims_withheld": ["kinematic executability", "policy solvability"],
    }


def _box_distance(left: dict[str, float], right: dict[str, float]) -> float:
    a = box_corners(left["x"], left["y"], left["length"], left["width"], left["yaw"])
    b = box_corners(right["x"], right["y"], right["length"], right["width"], right["yaw"])
    return min(_segment_distance(a[i], a[(i + 1) % 4], b[j], b[(j + 1) % 4])
               for i in range(4) for j in range(4))


def _point_object_distance(point: tuple[float, float], boxes: list[dict[str, float]]) -> float:
    return min(segment_box_distance(point, point, box) for box in boxes)


def _point_wall_distance(point: tuple[float, float], wall: str, extent: float) -> float:
    return {"WORLD_LEFT": point[0] + extent, "WORLD_RIGHT": extent - point[0],
            "WORLD_BOTTOM": point[1] + extent, "WORLD_TOP": extent - point[1]}[wall]


def _object_wall_gap(boxes: list[dict[str, float]], wall: str, extent: float) -> float:
    corners = [point for box in boxes for point in
               box_corners(box["x"], box["y"], box["length"], box["width"], box["yaw"])]
    return min(_point_wall_distance(point, wall, extent) for point in corners)


def audit_detailed_route(record: dict[str, Any], *, world_half_extent_m: float,
                         robot_radius_m: float, clearance_m: float,
                         resolution_m: float = .05, narrow_minimum_m: float = .75,
                         narrow_maximum_m: float = 1.15) -> dict[str, Any]:
    """Audit a clearance-qualified reference route and every possible narrow gate."""
    required = robot_radius_m + clearance_m
    path_result = geometric_path_check(record, world_half_extent_m, robot_radius_m,
                                       resolution_m, clearance_m)
    if not path_result["GEOMETRIC_PATH_EXISTS"]:
        return {"schema_version": "scenario-route-evidence-2.0",
                "scenario_instance_id": record["scenario_instance_id"],
                "configuration_hash": record["configuration_hash"],
                "status": "DETAILED_ROUTE_AUDIT_FAILED", "route_evidence": {"complete": False},
                "issues": [path_result["reason"]]}
    path = [(float(point[0]), float(point[1])) for point in path_result["path_xy"]]
    boxes_by_id = {item["object_id"]: obstacle_boxes(item, 0.0) for item in record["obstacles"]}
    start = (float(record["start"]["x"]), float(record["start"]["y"]))
    goal = (float(record["goal"]["x"]), float(record["goal"]["y"]))
    direct_distances = {identifier: min(segment_box_distance(start, goal, box) for box in boxes)
                        for identifier, boxes in boxes_by_id.items()}
    route_affecting = sorted(identifier for identifier, value in direct_distances.items()
                             if value < required)
    interactions = []
    for identifier in route_affecting:
        direct_length = hypot(goal[0] - start[0], goal[1] - start[1])
        sample_count = max(2, ceil(direct_length / (resolution_m / 2.0)))
        near = []
        for index in range(sample_count + 1):
            fraction = index / sample_count
            point = (start[0] + fraction * (goal[0] - start[0]),
                     start[1] + fraction * (goal[1] - start[1]))
            if _point_object_distance(point, boxes_by_id[identifier]) < required:
                near.append(index)
        if not near:
            return {"schema_version": "scenario-route-evidence-2.0",
                    "scenario_instance_id": record["scenario_instance_id"],
                    "configuration_hash": record["configuration_hash"],
                    "status": "DETAILED_ROUTE_AUDIT_FAILED", "route_evidence": {"complete": False},
                    "issues": [f"ROUTE_AFFECTING_OBJECT_NOT_BOUND_TO_REFERENCE_ROUTE:{identifier}"]}
        interactions.append({"obstacle_id": identifier,
                             "route_interval": [near[0] / sample_count,
                                                min(1.0, (near[-1] + 1) / sample_count)],
                             "reference_route": "DIRECT_START_TO_GOAL_SEGMENT",
                             "interval_sampling_step_max_m": resolution_m / 2.0})

    entities: dict[str, Any] = {**boxes_by_id, **{wall: wall for wall in WORLD_BOUNDARIES}}
    pair_audit = []
    corridors = []
    names = sorted(entities)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            if left in WORLD_BOUNDARIES and right in WORLD_BOUNDARIES:
                continue
            if left in WORLD_BOUNDARIES:
                gap = _object_wall_gap(entities[right], left, world_half_extent_m)
            elif right in WORLD_BOUNDARIES:
                gap = _object_wall_gap(entities[left], right, world_half_extent_m)
            else:
                gap = min(_box_distance(a, b) for a in entities[left] for b in entities[right])
            associated = False
            for point in path:
                left_distance = (_point_wall_distance(point, left, world_half_extent_m)
                                 if left in WORLD_BOUNDARIES else _point_object_distance(point, entities[left]))
                right_distance = (_point_wall_distance(point, right, world_half_extent_m)
                                  if right in WORLD_BOUNDARIES else _point_object_distance(point, entities[right]))
                if left_distance >= required and right_distance >= required and \
                        left_distance + right_distance <= gap + 2 * resolution_m:
                    associated = True
                    break
            in_narrow_band = narrow_minimum_m <= gap <= narrow_maximum_m
            audit = {"boundary_ids": [left, right], "minimum_free_width_m": gap,
                     "route_associated": associated, "in_approved_narrow_band": in_narrow_band}
            pair_audit.append(audit)
            if associated and in_narrow_band:
                corridors.append({"corridor_id": f"CORRIDOR_{left}_{right}",
                                  "route_segment_id": "REFERENCE_GRID_ROUTE",
                                  "boundary_obstacle_ids": [left, right],
                                  "minimum_free_width_m": gap, "traversable": gap >= 2 * required})
    intervals = sorted((item["route_interval"][0], item["route_interval"][1], item["obstacle_id"])
                       for item in interactions)
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        interactions = []
        complete = False
        issues = ["OVERLAPPING_ROUTE_INTERACTIONS_REQUIRE_REVIEW"]
    else:
        complete = True
        issues = []
    return {
        "schema_version": "scenario-route-evidence-2.0",
        "scenario_instance_id": record["scenario_instance_id"],
        "configuration_hash": record["configuration_hash"],
        "method": "CLEARANCE_GRID_ROUTE_WITH_COMPLETE_BOUNDARY_PAIR_AUDIT",
        "required_center_clearance_m": required,
        "resolution_m": resolution_m,
        "reference_route_xy": path,
        "interaction_reference_route": "DIRECT_START_TO_GOAL_SEGMENT",
        "corridor_pair_audit": pair_audit,
        "route_evidence": {"complete": complete, "corridors": corridors,
                           "interactions": interactions, "reference_route": "REFERENCE_GRID_ROUTE"},
        "status": "COMPLETE_DETAILED_ROUTE_AUDIT" if complete else "REQUIRES_DETAILED_ROUTE_AUDIT",
        "issues": issues,
        "claims_withheld": ["kinematic executability", "policy solvability"],
    }
def build_route_catalog(catalog_path: Path, output_path: Path, summary_path: Path, *,
                        world_half_extent_m: float, robot_radius_m: float,
                        clearance_m: float) -> dict[str, Any]:
    records = [json.loads(line) for line in catalog_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for record in records:
        row = audit_direct_route(record, world_half_extent_m=world_half_extent_m,
                                 robot_radius_m=robot_radius_m, clearance_m=clearance_m)
        if row["status"] == "REQUIRES_DETAILED_ROUTE_AUDIT":
            row = audit_detailed_route(record, world_half_extent_m=world_half_extent_m,
                                       robot_radius_m=robot_radius_m, clearance_m=clearance_m)
        rows.append(row)
    if len({row["scenario_instance_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate scenario_instance_id in candidate catalog")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    counts = Counter(row["status"] for row in rows)
    summary = {
        "schema_version": "scenario-route-evidence-summary-1.0",
        "source_catalog_path": str(catalog_path.resolve()),
        "source_catalog_sha256": _sha256(catalog_path),
        "route_evidence_path": str(output_path.resolve()),
        "route_evidence_sha256": _sha256(output_path),
        "scenario_count": len(rows),
        "status_counts": dict(sorted(counts.items())),
        "parameters": {"world_half_extent_m": world_half_extent_m,
                       "robot_radius_m": robot_radius_m,
                       "minimum_navigation_clearance_m": clearance_m},
        "status": "PASS_SYNTHETIC",
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prove clear direct routes; leave all other routes unresolved")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--world-half-extent-m", type=float, required=True)
    parser.add_argument("--robot-radius-m", type=float, required=True)
    parser.add_argument("--clearance-m", type=float, required=True)
    args = parser.parse_args()
    result = build_route_catalog(args.catalog, args.out, args.summary,
                                 world_half_extent_m=args.world_half_extent_m,
                                 robot_radius_m=args.robot_radius_m,
                                 clearance_m=args.clearance_m)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
