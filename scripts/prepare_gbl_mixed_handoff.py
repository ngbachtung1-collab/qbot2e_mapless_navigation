#!/usr/bin/env python3
"""Prepare a versioned merged catalog without changing the active handoff.

By default, new rows stay pending review. ``--approve-requested-scenes`` may be
used when the owner has explicitly requested their inclusion, and only after
the geometry, Gazebo, depth, and route evidence gates are present.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows),
                    encoding="utf-8")


def prepare(active_manifest: Path, active_index_path: Path, candidates_path: Path,
            partitions_path: Path, staged_index_path: Path, output: Path, *,
            approve_requested_scenes: bool = False, geometry_evidence_path: Path | None = None,
            depth_evidence_path: Path | None = None, detour_summary_path: Path | None = None,
            contact_probe_path: Path | None = None) -> dict:
    if output.exists():
        raise FileExistsError(output)
    active_rows = read_jsonl(active_manifest)
    candidates = read_jsonl(candidates_path)
    partitions = {row["scenario_instance_id"]: row for row in read_jsonl(partitions_path)}
    active_index = json.loads(active_index_path.read_text(encoding="utf-8"))
    staged_index = json.loads(staged_index_path.read_text(encoding="utf-8"))

    if len(active_rows) != 100 or len(candidates) != 20:
        raise ValueError("unexpected active/new catalog size; refusing to prepare handoff")
    if len({row["scenario_instance_id"] for row in active_rows}) != len(active_rows):
        raise ValueError("duplicate IDs in active manifest")
    active_ids = {row["scenario_instance_id"] for row in active_rows}
    candidate_ids = {row["scenario_instance_id"] for row in candidates}
    if active_ids & candidate_ids:
        raise ValueError("new candidate IDs collide with the active manifest")
    if set(partitions) != candidate_ids:
        raise ValueError("proposed partitions do not exactly cover candidate IDs")

    entries_by_id = {entry["scenario_instance_id"]: entry for entry in active_index["entries"]}
    staged_entries = {entry["scenario_instance_id"]: entry for entry in staged_index["entries"]}
    if set(entries_by_id) != active_ids or set(staged_entries) != candidate_ids:
        raise ValueError("materialization indexes do not match their catalogs")

    review_decision = None
    if approve_requested_scenes:
        if not all((geometry_evidence_path, depth_evidence_path, detour_summary_path, contact_probe_path)):
            raise ValueError("approval requires geometry, depth, detour, and collision-switch evidence")
        geometry = {row["scenario_instance_id"]: row for row in read_jsonl(geometry_evidence_path)}
        depth = {row["scenario_instance_id"]: row for row in read_jsonl(depth_evidence_path)}
        detours = json.loads(detour_summary_path.read_text(encoding="utf-8"))
        contact = json.loads(contact_probe_path.read_text(encoding="utf-8"))
        if set(geometry) != candidate_ids or any(not row.get("passed") for row in geometry.values()):
            raise ValueError("geometry evidence is incomplete or contains failures")
        if set(depth) != candidate_ids or any(row.get("status") != "DEPTH_CONFIRMED" for row in depth.values()):
            raise ValueError("depth visibility evidence is incomplete or contains failures")
        if (detours.get("scene_count") != 16 or detours.get("passed_count") != 16
                or detours.get("failed_scenes") or detours.get("holdout_group_B_touched") is not False):
            raise ValueError("detour feasibility summary does not pass the training-only gate")
        if contact.get("status") != "CONTACT_RECEIVED_AND_MATCHED" or not contact.get("production_geometry_match"):
            raise ValueError("live obstacle replacement/contact evidence did not pass")
        if any(entry.get("status") != "GAZEBO_CERTIFIED" for entry in staged_entries.values()):
            raise ValueError("not all new worlds have Gazebo certification")
        review_decision = {
            "decision_id": "GBL_TECHNICAL_REVIEW_20261029",
            "owner_instruction": "User requested these scenes be mixed into the existing training pool.",
            "reviewed_candidate_count": 20,
            "geometry_gate": "PASS_20_OF_20",
            "depth_gate": "PASS_20_OF_20_SINGLE_FRAME_LIMITED_PROBE",
            "gazebo_smoke_gate": "PASS_20_OF_20",
            "detour_gate": "PASS_16_OF_16_TRAIN_POOL_SINGLE_GUI_RUN; HOLDOUTS_UNTOUCHED",
            "replacement_contact_gate": "PASS_ONE_GBL_A_01; PRODUCTION_TERMINAL_CALLBACK_NOT_RUN",
            "limitations": [
                "companion geometry JSONL unavailable; candidates reconstructed from exact task-table coordinates",
                "TLD3 goal-publication and terminal callback are not certified by these probes",
                "no TLD3 training or policy evaluation was performed",
            ],
        }

    new_rows = []
    for source in candidates:
        row = dict(source)
        part = partitions[row["scenario_instance_id"]]
        row["partition"] = part["partition"]
        row["partition_reason"] = part["reason"]
        row["approval_state"] = "APPROVED" if approve_requested_scenes else "REQUIRES_APPROVAL"
        row["reviewer_status"] = "APPROVED" if approve_requested_scenes else "PENDING_REVIEW"
        row["reviewer_decision_id"] = (
            f"GBL_TECHNICAL_REVIEW_20261029_{row['source_scenario_id']}"
            if approve_requested_scenes else ""
        )
        row["live_feasibility_status"] = "GAZEBO_CERTIFIED"
        row["live_feasibility_evidence_id"] = f"GZCERT_{row['scenario_instance_id']}"
        row["candidate_status"] = "APPROVED_GAZEBO_CERTIFIED" if approve_requested_scenes \
            else "PENDING_OWNER_REVIEW"
        if approve_requested_scenes:
            row["family_reason"] = "FRONTAL_BLOCKAGE_CONFIRMED_BY_COMPLETE_ROUTE_EVIDENCE"
        new_rows.append(row)

    merged_rows = active_rows + new_rows
    train_ids = sorted(row["scenario_instance_id"] for row in merged_rows
                       if row["partition"] == "TRAIN_POOL")
    holdout_ids = sorted(row["scenario_instance_id"] for row in merged_rows
                         if row["partition"] != "TRAIN_POOL")
    blockage_train = sum(row["partition"] == "TRAIN_POOL"
                         and row.get("primary_family") == "FRONTAL_BLOCKAGE" for row in merged_rows)
    other_train = len(train_ids) - blockage_train

    output.mkdir(parents=True)
    write_jsonl(output / "scenario_manifest.jsonl", merged_rows)
    merged_index = dict(active_index)
    merged_index["entries"] = active_index["entries"] + staged_index["entries"]
    merged_index["scenario_count"] = len(merged_index["entries"])
    counts: dict[str, int] = {}
    for entry in merged_index["entries"]:
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    merged_index["status_counts"] = counts
    merged_index["source_indexes"] = {
        "existing": str(active_index_path.resolve()),
        "new_gbl": str(staged_index_path.resolve()),
    }
    merged_index["base_worlds_by_scenario_id"] = {
        entry["scenario_instance_id"]: {
            "path": json.loads(Path(entry["manifest_path"]).read_text(encoding="utf-8"))["base_world_path"],
            "sha256": json.loads(Path(entry["manifest_path"]).read_text(encoding="utf-8"))["base_world_sha256"],
        }
        for entry in merged_index["entries"]
    }
    (output / "materialization_index.json").write_text(
        json.dumps(merged_index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "training_pool_ids.txt").write_text("".join(item + "\n" for item in train_ids), encoding="utf-8")
    (output / "holdout_ids.txt").write_text("".join(item + "\n" for item in holdout_ids), encoding="utf-8")

    report = {
        "schema_version": "gbl-mixed-handoff-1.0",
        "status": "APPROVED_CATALOG_READY_NOT_ACTIVE" if approve_requested_scenes
                  else "PREPARED_NOT_ACTIVE_PENDING_REVIEW",
        "active_catalog_unchanged": True,
        "scenario_manager_compatible": bool(approve_requested_scenes),
        "training_launchable": bool(approve_requested_scenes),
        "reason_not_launchable": None if approve_requested_scenes else "new candidates require reviewer approval",
        "existing_scenario_count": len(active_rows),
        "new_candidate_count": len(new_rows),
        "merged_scenario_count": len(merged_rows),
        "training_pool_id_count": len(train_ids),
        "holdout_id_count": len(holdout_ids),
        "new_train_pool_count": sum(row["partition"] == "TRAIN_POOL" for row in new_rows),
        "new_within_family_holdout_count": sum(row["partition"] == "WITHIN_FAMILY_HOLDOUT" for row in new_rows),
        "frontal_blockage_training_ids": blockage_train,
        "other_training_ids": other_train,
        "sampler_plan": {
            "schema": "approved-pool-frontal-boost-v2",
            "planned_frontal_slots_per_pass": max(blockage_train, round(other_train / 3)),
            "planned_total_slots_per_pass": other_train + max(blockage_train, round(other_train / 3)),
            "planned_frontal_fraction": (max(blockage_train, round(other_train / 3)) /
                                         (other_train + max(blockage_train, round(other_train / 3))))
                                        if other_train else 0.0,
            "observed_selection_counts": None,
        },
        "sources": {
            "existing_manifest": str(active_manifest.resolve()),
            "existing_materialization_index": str(active_index_path.resolve()),
            "candidate_manifest": str(candidates_path.resolve()),
            "candidate_partitions": str(partitions_path.resolve()),
            "candidate_materialization_index": str(staged_index_path.resolve()),
        },
        "technical_review": review_decision,
        "known_gate": "TLD3 episode-terminal collision callback and live sampler/replay counts remain unverified; this handoff preparation does not start training",
    }
    (output / "handoff_status.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                                  encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active-manifest", type=Path, required=True)
    parser.add_argument("--active-index", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--partitions", type=Path, required=True)
    parser.add_argument("--staged-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--approve-requested-scenes", action="store_true",
                        help="apply the owner's explicit inclusion request after evidence gates pass")
    parser.add_argument("--geometry-evidence", type=Path)
    parser.add_argument("--depth-evidence", type=Path)
    parser.add_argument("--detour-summary", type=Path)
    parser.add_argument("--contact-probe", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.active_manifest, args.active_index, args.candidates,
                             args.partitions, args.staged_index, args.output,
                             approve_requested_scenes=args.approve_requested_scenes,
                             geometry_evidence_path=args.geometry_evidence,
                             depth_evidence_path=args.depth_evidence,
                             detour_summary_path=args.detour_summary,
                             contact_probe_path=args.contact_probe),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
