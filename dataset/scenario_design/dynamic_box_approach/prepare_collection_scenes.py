#!/usr/bin/env python3
"""Stage user-reviewed moving-box worlds for collection certification.

This prepares immutable candidate and world identities.  It does not mark the
new scenes Gazebo-certified, activate collection, or modify the source pool.
The moving box starts at rest and is commanded only after an expert tick.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "dataset/scenario_design"))
from scenario_materializer import materialize_candidate  # noqa: E402

PARENT_MANIFEST = ROOT / "dataset/scenario_design/goal_behind_obstacle_v1/farther_start_040_handoff_20261029/scenario_manifest.jsonl"
BASE_WORLD = ROOT / "worlds/lab_training.sdf"
STAGE = HERE / "collection_staged"
GENERATED = STAGE / "generated"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def main() -> None:
    if STAGE.exists():
        raise FileExistsError(f"Refusing to overwrite staged scene identities: {STAGE}")
    parent = next(json.loads(line) for line in PARENT_MANIFEST.read_text().splitlines()
                  if line.strip() and json.loads(line).get("scenario_instance_id") == "CAND_5e3a6861fe14f3c7")
    STAGE.mkdir(parents=True)
    GENERATED.mkdir()
    records = []
    entries = []
    for side in ("left", "right", "frontal"):
        preview = HERE / f"lateral_{side}"
        scene = json.loads((preview / "scene.json").read_text())
        record = copy.deepcopy(parent)
        obstacle = record["obstacles"][0]
        obstacle["pose"]["x_m"] = float(scene["box_start_xyz"][0])
        obstacle["pose"]["y_m"] = float(scene["box_start_xyz"][1])
        motion = {
            "schema_version": "expert-dynamic-box-motion-1.0",
            "obstacle_id": "O01",
            "velocity_world_mps": scene["velocity_world_mps"],
            "speed_mps": scene["speed_mps"],
            "trigger": "FIRST_ACCEPTED_EXPERT_TICK",
            "motion_end": "EPISODE_END",
            "box_surface_friction": scene["box_surface_friction"],
            "box_mass_kg": scene["mass_kg"],
            "preview_side": side,
            "angle_from_approach_axis_degrees": scene["angle_from_approach_axis_degrees"],
        }
        config = {"schema_version": "dynamic-box-approach-collection-1.0",
                  "parent_scenario_instance_id": parent["scenario_instance_id"],
                  "parent_configuration_hash": parent["configuration_hash"],
                  "start": record["start"], "goal": record["goal"],
                  "obstacles": record["obstacles"], "dynamic_motion": motion,
                  "partition": "TRAIN_POOL", "primary_family": record["primary_family"]}
        config_hash = canonical(config)
        record.update({
            "scenario_instance_id": f"CAND_{config_hash[:16]}",
            "configuration_hash": config_hash,
            "source_scenario_id": f"GBL_A_01__DYNAMIC_{side.upper()}",
            "dynamic_motion": motion,
            "parent_scenario_instance_id": parent["scenario_instance_id"],
            "reviewer_decision_id": "USER_ACCEPTED_MOVING_BOX_PREVIEWS_2026-11-03",
            "approval_state": "APPROVED", "reviewer_status": "APPROVED",
            "live_feasibility_status": "NOT_EVALUATED",
            "live_feasibility_evidence_id": None,
            "candidate_status": "PENDING_DYNAMIC_COLLECTION_CERTIFICATION",
        })
        manifest = materialize_candidate(record, BASE_WORLD, GENERATED)
        manifest_path = GENERATED / record["scenario_instance_id"] / "materialization_manifest.json"
        generated_world_path = Path(manifest["generated_world_path"])
        generated_tree = ET.parse(generated_world_path)
        generated_world = generated_tree.getroot().find("world")
        preview_world = ET.parse(preview / "world.sdf").getroot().find("world")
        original = next(model for model in generated_world.findall("model") if model.get("name") == "O01")
        moving = copy.deepcopy(next(model for model in preview_world.findall("model") if model.get("name") == "O01"))
        velocity_plugin = next(plugin for plugin in moving.findall("plugin")
                               if plugin.get("name") == "gz::sim::systems::VelocityControl")
        velocity_plugin.find("initial_linear").text = "0 0 0"
        generated_world.remove(original)
        generated_world.append(moving)
        ET.indent(generated_tree, space="  ")
        generated_tree.write(generated_world_path, encoding="utf-8", xml_declaration=True)
        manifest["generated_world_sha256"] = sha(generated_world_path)
        manifest["dynamic_motion"] = motion
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        entries.append({"scenario_instance_id": record["scenario_instance_id"],
                        "configuration_hash": config_hash,
                        "generated_world_sha256": manifest["generated_world_sha256"],
                        "manifest_path": str(manifest_path.resolve()),
                        "status": manifest["status"]})
        records.append(record)
    catalog = STAGE / "candidate_catalog.jsonl"
    catalog.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in records))
    index = {"schema_version": "scenario-materialization-index-1.0",
             "source_catalog_path": str(catalog.resolve()), "source_catalog_sha256": sha(catalog),
             "base_world_path": str(BASE_WORLD.resolve()), "base_world_sha256": sha(BASE_WORLD),
             "scenario_count": len(entries), "entries": entries,
             "status_counts": {"OFFLINE_MATERIALIZED_NOT_GAZEBO_VERIFIED": len(entries)},
             "gazebo_started": False}
    (GENERATED / "materialization_index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "STAGED_NOT_CERTIFIED", "catalog": str(catalog.resolve()),
                      "index": str((GENERATED / "materialization_index.json").resolve()),
                      "scenarios": [{"side": r["dynamic_motion"]["preview_side"],
                                     "scenario_instance_id": r["scenario_instance_id"]} for r in records]}, indent=2))


if __name__ == "__main__":
    main()
