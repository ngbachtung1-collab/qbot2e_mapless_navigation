#!/usr/bin/env python3
"""Activate the explicitly approved OPEN_GOAL_COVERAGE_V1 proposal.

This is an S7/S8 metadata operation only.  It neither runs Gazebo nor changes
the immutable geometry, partition, or reviewer decision in the frozen catalog.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from coverage_obligations import build_coverage_obligations, write_coverage_obligations
from coverage_proposal import DIRECT_OBSTACLE_DISTANCE_BINS, GOAL_DISTANCE_BINS, factors
from scenario_handoff import REQUIRED_VARIANTS, assess_handoff, write_handoff


VERSION = "OPEN_GOAL_COVERAGE_V1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def approved_rules() -> list[dict[str, Any]]:
    rules = []
    for goal_index, goal_interval in enumerate(GOAL_DISTANCE_BINS, 1):
        for obstacle_index, obstacle_interval in enumerate(DIRECT_OBSTACLE_DISTANCE_BINS, 1):
            rules.append({
                "family_id": "OPEN_GOAL_APPROACH",
                "subtype_path": [f"GOAL_DISTANCE_G{goal_index}", f"DIRECT_OBSTACLE_DISTANCE_O{obstacle_index}"],
                "bin_definitions": {
                    "goal_distance_m": {"lower": goal_interval[0], "upper": goal_interval[1]},
                    "nearest_obstacle_distance_to_direct_goal_segment_m": {
                        "lower": obstacle_interval[0], "upper": obstacle_interval[1],
                    },
                },
                "feasibility_status": "STATIC_PREFLIGHT_PASS",
                "approval_state": "APPROVED",
                "source_rule_ids": [VERSION],
            })
    return rules


def activate(catalog_path: Path, proposal_path: Path, live_path: Path, materialization_index_path: Path,
             variants_path: Path, output_directory: Path) -> dict[str, Any]:
    proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    if proposal.get("status") != "PROPOSED_NOT_APPROVED":
        raise ValueError("coverage proposal must be the reviewed, unmodified proposal")
    if proposal.get("source_catalog_sha256") != sha256(catalog_path):
        raise ValueError("coverage proposal does not bind the supplied frozen catalog")
    if proposal.get("proposed_cross_product_cell_count") != 9:
        raise ValueError("unexpected coverage proposal cell count")
    records = read_jsonl(catalog_path)
    if len(records) != proposal.get("scenario_count"):
        raise ValueError("coverage proposal and frozen catalog counts differ")
    if {row.get("primary_family") for row in records} != {"OPEN_GOAL_APPROACH"}:
        raise ValueError("OPEN_GOAL_COVERAGE_V1 only applies to the approved open-goal catalog")
    for record in records:
        record["factor_values"] = factors(record)
        record["coverage_version"] = VERSION
        record["coverage_approval_state"] = "APPROVED_USER_2026_10_16"

    coverage = build_coverage_obligations(records, approved_rules(), VERSION, denominator_approved=True)
    if coverage["manifest"]["denominator_status"] != "APPROVED_FINITE":
        raise ValueError("approved coverage rules did not resolve every frozen scenario")
    if len(coverage["cells"]) != 9 or any(row["membership_status"] != "DECLARED_MEMBER" for row in coverage["memberships"]):
        raise ValueError("coverage activation requires nine cells and complete membership")

    live_by_id = {row["scenario_instance_id"]: row for row in read_jsonl(live_path)}
    for record in records:
        live = live_by_id.get(record["scenario_instance_id"])
        if live is None or live.get("configuration_hash") != record.get("configuration_hash"):
            raise ValueError(f"live feasibility evidence mismatch for {record['scenario_instance_id']}")
        record["live_feasibility_status"] = live["live_feasibility_status"]
        record["live_feasibility_evidence_id"] = live["live_feasibility_evidence_id"]

    index = json.loads(materialization_index_path.read_text(encoding="utf-8"))
    materialization_by_id = {row["scenario_instance_id"]: row for row in index.get("entries", [])}
    variants = set(yaml.safe_load(variants_path.read_text(encoding="utf-8"))["variants"])
    if variants != REQUIRED_VARIANTS:
        raise ValueError("six-variant registry mismatch")
    status = assess_handoff(records, coverage, materialization_by_id, variants)
    if status["status"] != "S8_HANDOFF_READY":
        raise ValueError(f"S8 handoff remains blocked: {status['blockers']}")

    output_directory.mkdir(parents=True, exist_ok=True)
    enriched_path = output_directory / "approved_coverage_scenario_catalog.jsonl"
    enriched_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in records), encoding="utf-8")
    coverage_paths = write_coverage_obligations(coverage, output_directory)
    handoff_paths = write_handoff(output_directory, status, records, coverage, [
        catalog_path, proposal_path, live_path, materialization_index_path, variants_path,
    ])
    summary = {
        "schema_version": "scenario-coverage-activation-summary-1.0",
        "status": "S7_S8_READY",
        "coverage_version": VERSION,
        "scenario_count": len(records),
        "declared_feasible_cell_count": len(coverage["cells"]),
        "membership_count": len(coverage["memberships"]),
        "source_catalog_sha256": sha256(catalog_path),
        "proposal_sha256": sha256(proposal_path),
        "approved_catalog_path": str(enriched_path.resolve()),
        "approved_catalog_sha256": sha256(enriched_path),
        "coverage_paths": coverage_paths,
        "handoff_paths": handoff_paths,
        "claims_withheld": ["observed coverage", "collection", "training", "navigation success"],
    }
    (output_directory / "coverage_activation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Activate approved OPEN_GOAL_COVERAGE_V1")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--live-feasibility", type=Path, required=True)
    parser.add_argument("--materialization-index", type=Path, required=True)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(activate(args.catalog, args.proposal, args.live_feasibility,
                                args.materialization_index, args.variants, args.out), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
