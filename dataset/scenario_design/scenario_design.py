#!/usr/bin/env python3
"""Create an approval-pending S-v4 candidate catalog from frozen real_test assets."""

from __future__ import annotations

import argparse
import hashlib
import json
from math import atan2, cos, sin
from pathlib import Path
from typing import Any

import yaml


VARIANT_BY_LIBRARY_KEY = {
    "medium_box": ("BASELINE_BOX", "RECTANGLE", "BASELINE"),
    "long_bar": ("LONG_BOX", "RECTANGLE", "LONG"),
    "small_box": ("SMALL_BOX", "RECTANGLE", "SMALL"),
    "large_box": ("BIG_BOX", "RECTANGLE", "BIG"),
    "l_shape": ("L_SHAPE", "COMPOUND_L", "UNRESOLVED"),
    "v_shape": ("V_SHAPE", "COMPOUND_V", "UNRESOLVED"),
}


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def geometry_template_signature(start: dict[str, Any], goal: dict[str, Any], obstacles: list[dict[str, Any]]) -> str:
    """Hash exact geometry after removing global translation and rotation.

    The canonical x-axis points from start to goal. Object IDs and source seeds
    are excluded so exact rigid-transform aliases share a template group.
    No approximate tolerance is applied.
    """
    sx, sy = float(start["x"]), float(start["y"])
    gx, gy = float(goal["x"]), float(goal["y"])
    heading = atan2(gy - sy, gx - sx)
    c, s = cos(heading), sin(heading)

    def relative(x: float, y: float) -> list[float]:
        dx, dy = x - sx, y - sy
        return [round(dx * c + dy * s, 12), round(-dx * s + dy * c, 12)]

    normalized_obstacles = []
    for obstacle in obstacles:
        pose = obstacle["pose"]
        normalized_obstacles.append({
            "geometry_variant": obstacle["geometry_variant_candidate"],
            "shape": obstacle["shape"],
            "size_class": obstacle["size_class_candidate"],
            "position_goal_frame_m": relative(float(pose["x_m"]), float(pose["y_m"])),
            "yaw_goal_frame_rad": round(atan2(sin(float(pose["yaw_rad"]) - heading),
                                               cos(float(pose["yaw_rad"]) - heading)), 12),
            "dimensions_m": obstacle["dimensions_m"],
            "components": obstacle["components"],
            "geometry_spec_version": obstacle["geometry_spec_version"],
        })
    normalized_obstacles.sort(key=lambda value: json.dumps(value, sort_keys=True, separators=(",", ":")))
    normalized = {
        "goal_distance_m": round(((gx - sx) ** 2 + (gy - sy) ** 2) ** .5, 12),
        "obstacles": normalized_obstacles,
    }
    return f"GTG_{canonical_hash(normalized)[:20]}"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"expected a mapping in {path}")
    return loaded


def components_for(library_key: str, definition: dict[str, Any]) -> list[dict[str, Any]]:
    if definition.get("primitive") == "box":
        size = definition["size_xyz"]
        return [] if len(size) == 3 else (_ for _ in ()).throw(ValueError("invalid box size"))
    components = definition.get("members")
    if not isinstance(components, list) or len(components) != 2:
        raise ValueError(f"compound {library_key} must have exactly two members")
    for member in components:
        if member.get("type") != "box" or any(float(v) <= 0.0 for v in member["size_xyz"]):
            raise ValueError(f"invalid compound component in {library_key}")
    return components


def select_source_records(records: list[dict[str, Any]], source_id_min: str | None,
                          source_id_max: str | None) -> list[dict[str, Any]]:
    """Select an additive source-ID range without rewriting earlier records.

    The optional real-test extension is generated as a deterministic prefix of
    the original catalog plus new records.  Range selection lets an extension
    catalog contain only those new records, so the already frozen S001-S100
    identities and source hash remain untouched.
    """
    if source_id_min is not None and source_id_max is not None and source_id_min > source_id_max:
        raise ValueError("source_id_min must not exceed source_id_max")
    selected = [
        record for record in records
        if (source_id_min is None or str(record.get("scenario_id", "")) >= source_id_min)
        and (source_id_max is None or str(record.get("scenario_id", "")) <= source_id_max)
    ]
    if not selected:
        raise ValueError("source scenario range selected no records")
    return selected


def candidate_record(scenario: dict[str, Any], library: dict[str, Any], source_hashes: dict[str, str]) -> dict[str, Any]:
    obstacles = []
    for source_obstacle in scenario["obstacles"]:
        key = source_obstacle["library_key"]
        if key not in VARIANT_BY_LIBRARY_KEY or key not in library:
            raise ValueError(f"unsupported library key {key}")
        variant, shape, size_class = VARIANT_BY_LIBRARY_KEY[key]
        definition = library[key]
        components = components_for(key, definition)
        dimensions = definition.get("size_xyz")
        obstacles.append({
            "object_id": source_obstacle["obstacle_id"],
            "source_library_key": key,
            "geometry_variant_candidate": variant,
            "shape": shape,
            "size_class_candidate": size_class,
            "pose": {"x_m": source_obstacle["x"], "y_m": source_obstacle["y"], "yaw_rad": source_obstacle["yaw"]},
            "dimensions_m": dimensions,
            "components": components,
            "geometry_spec_version": "real_test_schema_v1",
            "approval_state": "REQUIRES_APPROVAL",
        })
    canonical_geometry = {
        "source_scenario_id": scenario["scenario_id"],
        "seed": scenario["seed"],
        "start": scenario["start"],
        "goal": scenario["goal"],
        "obstacles": obstacles,
        "source_hashes": source_hashes,
    }
    configuration_hash = canonical_hash(canonical_geometry)
    template_group = geometry_template_signature(scenario["start"], scenario["goal"], obstacles)
    return {
        "schema_version": "candidate-1.0",
        "scenario_instance_id": f"CAND_{configuration_hash[:16]}",
        "configuration_hash": configuration_hash,
        "source_scenario_id": scenario["scenario_id"],
        "primary_family": "UNKNOWN",
        "candidate_primary_family": [],
        "family_reason": "REQUIRES_APPROVED_TAXONOMY_AND_THRESHOLDS",
        "subtype_path": [],
        "challenge_tags": [],
        "partition": "UNASSIGNED_REQUIRES_APPROVAL",
        "partition_reason": "REQUIRES_APPROVED_HOLDOUT_PLAN",
        "geometry_template_group": template_group,
        "geometry_template_group_method": "EXACT_GOAL_FRAME_RIGID_TRANSFORM_V1",
        "near_duplicate_status": "NOT_EVALUATED_UNAPPROVED_TOLERANCE",
        "start": scenario["start"],
        "goal": scenario["goal"],
        "obstacles": obstacles,
        "feasibility": {"status": "NOT_EVALUATED", "method": "NONE", "evidence": None},
        "source_hashes": source_hashes,
        "approval_state": "REQUIRES_APPROVAL",
    }


def build(args: argparse.Namespace) -> None:
    scenarios_path = Path(args.scenarios)
    obstacles_path = Path(args.obstacles)
    scenarios = load_yaml(scenarios_path)
    obstacles_document = load_yaml(obstacles_path)
    library = obstacles_document.get("obstacles")
    records = scenarios.get("scenarios")
    if not isinstance(library, dict) or not isinstance(records, list):
        raise ValueError("missing scenarios or obstacle library")
    source_hashes = {"scenarios": hashlib.sha256(scenarios_path.read_bytes()).hexdigest(), "obstacles": hashlib.sha256(obstacles_path.read_bytes()).hexdigest()}
    records = select_source_records(records, args.source_id_min, args.source_id_max)
    built = [candidate_record(record, library, source_hashes) for record in records]
    if len({record["scenario_instance_id"] for record in built}) != len(built):
        raise ValueError("candidate ID collision")
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in built), encoding="utf-8")
    summary = {
        "status": "PASS_SYNTHETIC",
        "candidate_count": len(built),
        "catalog_hash": hashlib.sha256(output.read_bytes()).hexdigest(),
        "source_hashes": source_hashes,
        "approval_state": "REQUIRES_APPROVAL",
        "not_produced": ["approved primary families", "partitions", "coverage obligations", "observed coverage", "Gazebo materialization"],
    }
    Path(args.summary).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("build-candidates", nargs="?")
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--obstacles", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--source-id-min")
    parser.add_argument("--source-id-max")
    args = parser.parse_args()
    build(args)


if __name__ == "__main__":
    main()
