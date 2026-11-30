#!/usr/bin/env python3
"""Build hash-bound S5 static feasibility evidence without mutating candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from geometry_feasibility import resolution_sensitivity, static_preflight


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_record(record: dict[str, Any], *, world_half_extent_m: float,
                    robot_radius_m: float, clearance_m: float,
                    resolutions_m: tuple[float, ...]) -> dict[str, Any]:
    preflight = static_preflight(record, world_half_extent_m, robot_radius_m, clearance_m)
    sensitivity = resolution_sensitivity(
        record, world_half_extent_m, robot_radius_m, resolutions_m, clearance_m
    )
    return {
        "schema_version": "scenario-feasibility-evidence-1.0",
        "scenario_instance_id": record["scenario_instance_id"],
        "configuration_hash": record["configuration_hash"],
        "evidence_kind": "OFFLINE_STATIC_CONFIGURATION_SPACE_ONLY",
        "static_preflight": preflight,
        "resolution_sensitivity": sensitivity,
        "live_gazebo_feasibility": "NOT_EVALUATED",
        "kinematically_executable": "UNKNOWN_KINEMATIC",
        "observation_local_policy_solvable": "UNKNOWN_POLICY_SOLVABILITY",
        "status": "PASS_SYNTHETIC" if preflight["status"] == "STATIC_PREFLIGHT_PASS" else "STATIC_PREFLIGHT_REJECTED",
    }


def build_catalog(catalog_path: Path, output_path: Path, summary_path: Path, *,
                  world_half_extent_m: float, robot_radius_m: float,
                  clearance_m: float, resolutions_m: tuple[float, ...]) -> dict[str, Any]:
    records = [json.loads(line) for line in catalog_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    evidence = [evaluate_record(record, world_half_extent_m=world_half_extent_m,
                                robot_radius_m=robot_radius_m, clearance_m=clearance_m,
                                resolutions_m=resolutions_m) for record in records]
    if len({row["scenario_instance_id"] for row in evidence}) != len(evidence):
        raise ValueError("duplicate scenario_instance_id in candidate catalog")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in evidence), encoding="utf-8")
    statuses = Counter(row["status"] for row in evidence)
    path_outcomes = Counter(
        result["GEOMETRIC_PATH_EXISTS"]
        for row in evidence
        for result in row["resolution_sensitivity"]["results"]
    )
    summary = {
        "schema_version": "scenario-feasibility-summary-1.0",
        "source_catalog_path": str(catalog_path.resolve()),
        "source_catalog_sha256": _sha256(catalog_path),
        "evidence_path": str(output_path.resolve()),
        "evidence_sha256": _sha256(output_path),
        "scenario_count": len(evidence),
        "status_counts": dict(sorted(statuses.items())),
        "path_outcome_counts_across_resolutions": {str(key).lower(): value for key, value in sorted(path_outcomes.items())},
        "resolution_sensitive_count": sum(row["resolution_sensitivity"]["resolution_sensitive"] for row in evidence),
        "parameters": {
            "world_half_extent_m": world_half_extent_m,
            "robot_radius_m": robot_radius_m,
            "minimum_navigation_clearance_m": clearance_m,
            "resolutions_m": list(resolutions_m),
        },
        "claims_withheld": ["live Gazebo feasibility", "kinematic executability", "local-policy solvability"],
        "status": "PASS_SYNTHETIC",
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate non-live S5 feasibility evidence")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--world-half-extent-m", type=float, required=True)
    parser.add_argument("--robot-radius-m", type=float, required=True)
    parser.add_argument("--clearance-m", type=float, required=True)
    parser.add_argument("--resolutions-m", type=float, nargs="+", required=True)
    args = parser.parse_args()
    result = build_catalog(args.catalog, args.out, args.summary,
                           world_half_extent_m=args.world_half_extent_m,
                           robot_radius_m=args.robot_radius_m,
                           clearance_m=args.clearance_m,
                           resolutions_m=tuple(args.resolutions_m))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
