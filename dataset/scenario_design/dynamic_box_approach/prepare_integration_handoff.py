#!/usr/bin/env python3
"""Create an isolated handoff after scene and motion evidence both pass.

The handoff is for recorder integration checks; it does not enable production
collection or alter the existing expert pool.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "dataset/scenario_design"))
from scenario_materializer import verify_gazebo_evidence, verify_materialization  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    staged = HERE / "collection_staged"
    catalog = staged / "candidate_catalog.jsonl"
    index_path = staged / "generated/materialization_index.json"
    rows = [json.loads(line) for line in catalog.read_text().splitlines() if line.strip()]
    index = json.loads(index_path.read_text())
    by_id = {entry["scenario_instance_id"]: entry for entry in index["entries"]}
    promoted = []
    for row in rows:
        entry = by_id[row["scenario_instance_id"]]
        manifest_path = Path(entry["manifest_path"])
        manifest = json.loads(manifest_path.read_text())
        gazebo_path = Path(manifest["gazebo_evidence_path"])
        gazebo_evidence = json.loads(gazebo_path.read_text())
        dynamic_path = manifest_path.parent / "dynamic_motion_evidence.json"
        dynamic = json.loads(dynamic_path.read_text())
        if (entry["status"] != "GAZEBO_CERTIFIED" or manifest["status"] != "GAZEBO_CERTIFIED"
                or verify_materialization(manifest)["status"] != "PASS_SYNTHETIC"
                or verify_gazebo_evidence(manifest, gazebo_evidence)["status"] != "PASS_REAL"):
            raise ValueError(f"invalid startup/reset evidence for {row['scenario_instance_id']}")
        if (dynamic.get("status") != "PASS_REAL"
                or dynamic.get("scenario_instance_id") != row["scenario_instance_id"]
                or dynamic.get("configuration_hash") != row["configuration_hash"]
                or dynamic.get("world_sha256") != entry["generated_world_sha256"]
                or dynamic.get("commanded_velocity_world_mps") != row["dynamic_motion"]["velocity_world_mps"]
                or not math.isclose(float(dynamic.get("observed_speed_mps", -1)),
                                    float(row["dynamic_motion"]["speed_mps"]), abs_tol=.01)
                or not dynamic.get("robot_base_contact_pair") or not dynamic.get("depth_frame_width_height_bytes")):
            raise ValueError(f"invalid dynamic-motion evidence for {row['scenario_instance_id']}")
        item = dict(row)
        item.update({"live_feasibility_status": "GAZEBO_CERTIFIED",
                     "live_feasibility_evidence_id": f"GZCERT_{sha(gazebo_path)[:20]}",
                     "dynamic_motion_evidence_path": str(dynamic_path.resolve()),
                     "dynamic_motion_evidence_sha256": sha(dynamic_path),
                     "candidate_status": "DYNAMIC_SCENE_VERIFIED_RECORDER_INTEGRATION_PENDING"})
        promoted.append(item)
    if len(promoted) != 3:
        raise ValueError("expected left, right, and frontal dynamic candidates")
    handoff = staged / "integration_handoff"
    handoff.mkdir(parents=True, exist_ok=True)
    output = handoff / "scenario_manifest.jsonl"
    output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in promoted))
    print(json.dumps({"status": "DYNAMIC_SCENES_VERIFIED_RECORDER_INTEGRATION_PENDING",
                      "manifest": str(output.resolve()), "manifest_sha256": sha(output),
                      "index": str(index_path.resolve()), "scene_count": len(promoted)}, indent=2))


if __name__ == "__main__":
    main()
