#!/usr/bin/env python3
"""Approve reviewed scenario families and freeze the accepted S6 partition plan.

This command is deliberately narrower than the S8 handoff.  It consumes the
hash-bound family-review queue, static and live feasibility catalogs, and the
already accepted partition policy.  It never creates coverage bins or claims
that a scenario has been navigated successfully.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from partition_contract import propose_partitions
from scenario_freeze_contract import freeze_status


REVIEW_BASIS = "APPROVED_GEOMETRY_PREDICATES_AND_COMPLETE_ROUTE_AUDIT_2026_10_16"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_id(prefix: str, value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return f"{prefix}_{hashlib.sha256(payload).hexdigest()[:20]}"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _unique_by_id(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        identifier = str(row.get("scenario_instance_id", ""))
        if not identifier or identifier in result:
            raise ValueError(f"{label} has missing or duplicate scenario_instance_id: {identifier!r}")
        result[identifier] = row
    return result


def approve_and_freeze(catalog_path: Path, review_path: Path, static_path: Path,
                       live_path: Path, output_directory: Path,
                       within_fraction: float = 0.20) -> dict[str, Any]:
    candidates = read_jsonl(catalog_path)
    reviews = _unique_by_id(read_jsonl(review_path), "review catalog")
    static = _unique_by_id(read_jsonl(static_path), "static feasibility catalog")
    live = _unique_by_id(read_jsonl(live_path), "live feasibility catalog")
    candidate_ids = {str(row.get("scenario_instance_id", "")) for row in candidates}
    for label, mapping in (("review", reviews), ("static", static), ("live", live)):
        if set(mapping) != candidate_ids:
            raise ValueError(f"{label} IDs do not exactly match candidate catalog")

    source_hashes = {
        "candidate_catalog_sha256": file_sha256(catalog_path),
        "family_review_catalog_sha256": file_sha256(review_path),
        "static_feasibility_sha256": file_sha256(static_path),
        "live_feasibility_sha256": file_sha256(live_path),
    }
    decisions: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []
    for candidate in candidates:
        identifier = candidate["scenario_instance_id"]
        review = reviews[identifier]
        static_row = static[identifier]
        live_row = live[identifier]
        if review.get("configuration_hash") != candidate.get("configuration_hash"):
            raise ValueError(f"review hash mismatch for {identifier}")
        if static_row.get("configuration_hash") != candidate.get("configuration_hash"):
            raise ValueError(f"static feasibility hash mismatch for {identifier}")
        if live_row.get("configuration_hash") != candidate.get("configuration_hash"):
            raise ValueError(f"live feasibility hash mismatch for {identifier}")
        provisional = review.get("provisional_result", {})
        predicate_evidence = provisional.get("predicate_evidence", {})
        if (review.get("review_state") != "READY_FOR_REVIEW"
                or review.get("unresolved_predicates")
                or provisional.get("status") != "PROVISIONAL"
                or provisional.get("primary_family") in {None, "UNKNOWN"}
                or any(value == "UNRESOLVED" for value in predicate_evidence.values())):
            raise ValueError(f"scenario is not eligible for family approval: {identifier}")
        route = provisional.get("route_evidence", {})
        if route.get("status") != "COMPLETE":
            raise ValueError(f"route audit is incomplete for {identifier}")
        static_status = static_row.get("static_preflight", {}).get("status")
        if static_status != "STATIC_PREFLIGHT_PASS":
            raise ValueError(f"static feasibility did not pass for {identifier}")
        if live_row.get("live_feasibility_status") != "GAZEBO_CERTIFIED":
            raise ValueError(f"Gazebo certification is missing for {identifier}")

        family = provisional["primary_family"]
        decision_payload = {
            "scenario_instance_id": identifier,
            "configuration_hash": candidate["configuration_hash"],
            "approved_primary_family": family,
            "predicate_evidence": predicate_evidence,
            "route_evidence": route,
            "review_basis": REVIEW_BASIS,
            "source_hashes": source_hashes,
        }
        decision_id = stable_id("S2REVIEW", decision_payload)
        decisions.append({
            "schema_version": "scenario-family-decision-1.0",
            "reviewer_decision_id": decision_id,
            "reviewer_status": "APPROVED",
            "outcome_used_for_classification": False,
            **decision_payload,
        })
        obstacle_variants = sorted({
            obstacle["geometry_variant_candidate"]
            for obstacle in candidate.get("obstacles", [])
            if obstacle.get("geometry_variant_candidate")
        })
        eligible.append({
            **candidate,
            "primary_family": family,
            "candidate_primary_family": [family],
            "family_reason": REVIEW_BASIS,
            "approval_state": "APPROVED",
            "geometry_variants": obstacle_variants,
            "feasibility_status": "STATIC_PREFLIGHT_PASS",
            "live_feasibility_status": "GAZEBO_CERTIFIED",
            "live_feasibility_evidence_id": live_row["live_feasibility_evidence_id"],
            "reviewer_decision_id": decision_id,
            "reviewer_status": "APPROVED",
        })

    partition_by_id = {row["scenario_instance_id"]: row for row in
                       propose_partitions(eligible, within_fraction=within_fraction)}
    frozen: list[dict[str, Any]] = []
    for record in eligible:
        assignment = partition_by_id[record["scenario_instance_id"]]
        if assignment["partition"] not in {"TRAIN_POOL", "WITHIN_FAMILY_HOLDOUT", "STRUCTURAL_HOLDOUT"}:
            raise ValueError(f"non-production partition for {record['scenario_instance_id']}: {assignment}")
        frozen.append({
            **record,
            "partition": assignment["partition"],
            "partition_reason": assignment["reason"],
        })

    gate = freeze_status(frozen)
    if gate["status"] != "FROZEN_MANIFEST_ELIGIBLE":
        raise ValueError(f"freeze contract failed: {gate['violations']}")

    output_directory.mkdir(parents=True, exist_ok=True)
    decisions_path = output_directory / "family_review_decisions.jsonl"
    frozen_path = output_directory / "frozen_scenario_catalog.jsonl"
    summary_path = output_directory / "scenario_freeze_summary.json"
    decisions_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in decisions), encoding="utf-8")
    frozen_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in frozen), encoding="utf-8")
    summary = {
        "schema_version": "scenario-freeze-summary-1.0",
        "status": "S6_FROZEN",
        "scenario_count": len(frozen),
        "family_counts": dict(sorted(Counter(row["primary_family"] for row in frozen).items())),
        "partition_counts": dict(sorted(Counter(row["partition"] for row in frozen).items())),
        "review_basis": REVIEW_BASIS,
        "source_hashes": source_hashes,
        "family_review_decisions_path": str(decisions_path.resolve()),
        "family_review_decisions_sha256": file_sha256(decisions_path),
        "frozen_scenario_catalog_path": str(frozen_path.resolve()),
        "frozen_scenario_catalog_sha256": file_sha256(frozen_path),
        "coverage_status": "BLOCKED_APPROVAL_FINITE_BINS",
        "claims_withheld": [
            "coverage denominator", "observed scenario coverage", "kinematic executability",
            "policy solvability", "navigation success",
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Approve reviewed families and freeze S6 partitions")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--static-feasibility", type=Path, required=True)
    parser.add_argument("--live-feasibility", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--within-fraction", type=float, default=0.20)
    args = parser.parse_args()
    print(json.dumps(approve_and_freeze(
        args.catalog, args.review, args.static_feasibility, args.live_feasibility,
        args.out, args.within_fraction,
    ), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
