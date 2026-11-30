"""Fail-closed S8 scenario handoff builder.

Scenario Design exports immutable geometry only. Runtime phase, checkpoint,
episode and run fields remain owned by collection/inspection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


PRODUCTION_PARTITIONS = {"TRAIN_POOL", "WITHIN_FAMILY_HOLDOUT", "STRUCTURAL_HOLDOUT"}
REQUIRED_VARIANTS = {"BASELINE_BOX", "LONG_BOX", "SMALL_BOX", "BIG_BOX", "L_SHAPE", "V_SHAPE"}
RUNTIME_OWNED_FIELDS = {
    "run_id", "episode_id", "training_session_id", "completed_training_episode",
    "checkpoint_id", "collection_phase", "free_roaming",
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assess_handoff(records: list[dict[str, Any]], coverage: dict[str, Any],
                   materialization_by_id: dict[str, dict[str, Any]], variant_ids: set[str]) -> dict[str, Any]:
    blockers: list[dict[str, str]] = []
    if not records:
        blockers.append({"code": "EMPTY_SCENARIO_CATALOG", "scenario_instance_id": "*"})
    if variant_ids != REQUIRED_VARIANTS:
        blockers.append({"code": "SIX_VARIANT_REGISTRY_INCOMPLETE", "scenario_instance_id": "*"})
    seen = set()
    for record in records:
        identifier = str(record.get("scenario_instance_id", ""))
        if not identifier or identifier in seen:
            blockers.append({"code": "INVALID_OR_DUPLICATE_SCENARIO_ID", "scenario_instance_id": identifier})
        seen.add(identifier)
        if record.get("primary_family") in {None, "UNKNOWN"}:
            blockers.append({"code": "UNRESOLVED_PRIMARY_FAMILY", "scenario_instance_id": identifier})
        if record.get("partition") not in PRODUCTION_PARTITIONS:
            blockers.append({"code": "UNFROZEN_PARTITION", "scenario_instance_id": identifier})
        if record.get("live_feasibility_status") != "GAZEBO_CERTIFIED":
            blockers.append({"code": "LIVE_FEASIBILITY_MISSING", "scenario_instance_id": identifier})
        if record.get("reviewer_status") != "APPROVED":
            blockers.append({"code": "REVIEW_PENDING", "scenario_instance_id": identifier})
        if any(field in record for field in RUNTIME_OWNED_FIELDS):
            blockers.append({"code": "RUNTIME_FIELD_IN_SCENARIO", "scenario_instance_id": identifier})
        materialization = materialization_by_id.get(identifier)
        if materialization is None or materialization.get("status") != "GAZEBO_CERTIFIED":
            blockers.append({"code": "CERTIFIED_MATERIALIZATION_MISSING", "scenario_instance_id": identifier})
    if coverage.get("manifest", {}).get("denominator_status") != "APPROVED_FINITE":
        blockers.append({"code": "COVERAGE_DENOMINATOR_UNKNOWN", "scenario_instance_id": "*"})
    return {
        "status": "S8_HANDOFF_READY" if not blockers else "S8_HANDOFF_BLOCKED",
        "blockers": blockers,
        "scenario_count": len(records),
        "runtime_fields_supplied_by_s": False,
        "observed_coverage_supplied_by_s": False,
    }


def write_handoff(output_directory: Path, status: dict[str, Any], records: list[dict[str, Any]],
                  coverage: dict[str, Any], source_files: list[Path]) -> dict[str, str]:
    """Always write status; write immutable production artifacts only when ready."""
    output_directory.mkdir(parents=True, exist_ok=True)
    status_path = output_directory / "scenario_handoff_status.json"
    status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths = {"status": str(status_path)}
    if status["status"] != "S8_HANDOFF_READY":
        return paths

    manifest_path = output_directory / "scenario_manifest.jsonl"
    manifest_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in records), encoding="utf-8")
    holdout_path = output_directory / "holdout_manifest.jsonl"
    holdouts = [row for row in records if row["partition"] != "TRAIN_POOL"]
    holdout_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in holdouts), encoding="utf-8")

    membership_by_id = Counter(item["scenario_instance_id"] for item in coverage["memberships"]
                               if item["membership_status"] == "DECLARED_MEMBER")
    summary_path = output_directory / "family_summary.csv"
    grouped = Counter((row["primary_family"], tuple(row.get("subtype_path", [])), row["partition"]) for row in records)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["family_id", "subtype_path", "partition", "n_instances", "feasible_geometric",
                  "unknown_kinematic", "n_cells_declared", "n_instances_with_cell_membership", "open_decisions"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (family, subtype, partition), count in sorted(grouped.items()):
            members = [row for row in records if row["primary_family"] == family and tuple(row.get("subtype_path", [])) == subtype and row["partition"] == partition]
            writer.writerow({"family_id": family, "subtype_path": "/".join(subtype), "partition": partition,
                             "n_instances": count, "feasible_geometric": count, "unknown_kinematic": count,
                             "n_cells_declared": len(coverage["cells"]),
                             "n_instances_with_cell_membership": sum(1 for row in members if membership_by_id[row["scenario_instance_id"]]),
                             "open_decisions": "NONE"})
    index_path = output_directory / "scenario_handoff_index.json"
    index = {
        "scenario_manifest_sha256": file_sha256(manifest_path),
        "holdout_manifest_sha256": file_sha256(holdout_path),
        "family_summary_sha256": file_sha256(summary_path),
        "source_files": [{"path": str(path.resolve()), "sha256": file_sha256(path)} for path in source_files],
        "runtime_provenance_owner": "COLLECTION_AND_DATASET_INSPECTION",
        "observed_coverage_owner": "DATASET_INSPECTION_D11",
    }
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths.update({"scenario_manifest": str(manifest_path), "holdout_manifest": str(holdout_path),
                  "family_summary": str(summary_path), "index": str(index_path)})
    return paths


def refresh_blocked_handoff_status(catalog_path: Path, live_feasibility_path: Path,
                                   materialization_index_path: Path, variants_path: Path,
                                   output_directory: Path) -> dict[str, Any]:
    """Refresh current blockers without inventing approvals or coverage cells.

    A candidate catalog remains pending.  A separately reviewed/frozen catalog
    may carry its existing reviewer decision and partition through this gate;
    this function never creates either value.
    """
    records = [json.loads(line) for line in catalog_path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    live_by_id = {row["scenario_instance_id"]: row for row in
                  (json.loads(line) for line in live_feasibility_path.read_text(encoding="utf-8").splitlines()
                   if line.strip())}
    for record in records:
        live = live_by_id.get(record["scenario_instance_id"], {})
        record["live_feasibility_status"] = live.get("live_feasibility_status", "NOT_EVALUATED")
        record["live_feasibility_evidence_id"] = live.get("live_feasibility_evidence_id")
        if not record.get("reviewer_decision_id"):
            record["reviewer_status"] = "PENDING"
    index = json.loads(materialization_index_path.read_text(encoding="utf-8"))
    materialization_by_id = {entry["scenario_instance_id"]: entry for entry in index.get("entries", [])}
    variants = set(yaml.safe_load(variants_path.read_text(encoding="utf-8"))["variants"])
    coverage = {"cells": [], "memberships": [],
                "manifest": {"denominator_status": "DENOMINATOR_UNKNOWN"}}
    status = assess_handoff(records, coverage, materialization_by_id, variants)
    write_handoff(output_directory, status, records, coverage, [
        catalog_path, live_feasibility_path, materialization_index_path, variants_path,
    ])
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh fail-closed current S8 handoff status")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--live-feasibility", type=Path, required=True)
    parser.add_argument("--materialization-index", type=Path, required=True)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(refresh_blocked_handoff_status(
        args.catalog, args.live_feasibility, args.materialization_index, args.variants, args.out
    ), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
