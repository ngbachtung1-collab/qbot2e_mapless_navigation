#!/usr/bin/env python3
"""Create a versioned expert pool that adds the reviewed moving-box scenes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from dynamic_obstacle_evidence import validate_dynamic_scene  # noqa: E402

SOURCE = ROOT / "dataset/scenario_design/extensions/v13_open_and_frontal_blockage_pool"
STAGED = HERE / "collection_staged"
HANDOFF = STAGED / "integration_handoff"
OUTPUT = ROOT / "dataset/scenario_design/extensions/v14_moving_box_expert_pool"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite versioned expert pool: {OUTPUT}")
    original_manifest = read_jsonl(SOURCE / "scenario_manifest.jsonl")
    original_index = json.loads((SOURCE / "materialization_index.json").read_text())
    dynamic_rows = read_jsonl(HANDOFF / "scenario_manifest.jsonl")
    dynamic_index = json.loads((STAGED / "generated/materialization_index.json").read_text())
    old_ids = {row["scenario_instance_id"] for row in original_manifest}
    new_ids = {row["scenario_instance_id"] for row in dynamic_rows}
    if len(original_manifest) != 41 or len(dynamic_rows) != 3 or old_ids & new_ids:
        raise ValueError("expected 41 existing scenes and 3 new unique moving-box scenes")
    if any(row.get("partition") != "TRAIN_POOL" or row.get("approval_state") != "APPROVED"
           or row.get("reviewer_status") != "APPROVED"
           or row.get("live_feasibility_status") != "GAZEBO_CERTIFIED"
           for row in original_manifest + dynamic_rows):
        raise ValueError("all pool rows must be approved TRAIN_POOL Gazebo-certified scenes")
    dynamic_entries = {entry["scenario_instance_id"]: entry for entry in dynamic_index["entries"]}
    for row in dynamic_rows:
        entry = dynamic_entries[row["scenario_instance_id"]]
        world = Path(entry["manifest_path"]).parent / "world.sdf"
        validate_dynamic_scene(row, entry, world)
        row["candidate_status"] = "DYNAMIC_SCENE_AND_RECORDER_INTEGRATION_TESTED"

    combined_rows = original_manifest + dynamic_rows
    if len({row["scenario_instance_id"] for row in combined_rows}) != 44:
        raise ValueError("combined pool must contain 44 unique scenes")
    combined_entries = original_index["entries"] + dynamic_index["entries"]
    if len({row["scenario_instance_id"] for row in combined_entries}) != 44:
        raise ValueError("combined materialization index must contain 44 unique scenes")
    index = dict(original_index)
    index.update({
        "composition": {"existing_v13_certified_scenes": 41, "moving_box_scenes": 3},
        "entries": combined_entries,
        "scenario_count": 44,
        "source_catalog_path": str((OUTPUT / "scenario_manifest.jsonl").resolve()),
        "status_counts": {"GAZEBO_CERTIFIED": 44},
    })
    OUTPUT.mkdir(parents=True)
    manifest_path = OUTPUT / "scenario_manifest.jsonl"
    manifest_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in combined_rows))
    index["source_catalog_sha256"] = sha(manifest_path)
    index_path = OUTPUT / "materialization_index.json"
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    summary = {
        "status": "READY_FOR_REVIEWED_EXPERT_COLLECTION",
        "scene_count": 44,
        "existing_certified_scenes_preserved": 41,
        "moving_box_scenes_added": [
            {"scenario_instance_id": row["scenario_instance_id"],
             "source_scenario_id": row["source_scenario_id"],
             "preview_side": row["dynamic_motion"]["preview_side"],
             "motion_speed_mps": row["dynamic_motion"]["speed_mps"],
             "motion_start": row["dynamic_motion"]["trigger"]}
            for row in dynamic_rows
        ],
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha(manifest_path),
        "materialization_index": str(index_path.resolve()),
        "original_pool_files_modified": False,
        "expert_replay_bank": str((ROOT / "dataset/collection_runs/expert_extension_v2").resolve()),
        "collection_started": False,
    }
    (OUTPUT / "pool_composition.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
