from __future__ import annotations

from pathlib import Path
import json
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from core.scenario_manager import Sim09HandlerBindingError, load_binding
from core.scenario_manager import (
    S8RuntimeScenarioError,
    require_contact_system_before_sensors,
)


HANDOFF = ROOT / "dataset/scenario_design/results/handoff_approved"
MANIFEST = HANDOFF / "scenario_manifest.jsonl"
INDEX = HANDOFF / "scenario_handoff_index.json"
MATERIALIZATIONS = ROOT / "dataset/scenario_design/generated/materialization_index.json"


def _rows():
    return [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]


def test_train_binding_has_one_identity_across_handler_sim09_and_world():
    row = next(item for item in _rows() if item["partition"] == "TRAIN_POOL")
    binding = load_binding(manifest_path=MANIFEST, handoff_index_path=INDEX,
                           materialization_index_path=MATERIALIZATIONS,
                           scenario_instance_id=row["scenario_instance_id"], purpose="ONLINE_TRAINING")
    assert binding.request.catalog_hash == binding.runtime.catalog_sha256
    assert binding.request.requested_scenario_instance_id == binding.runtime.scenario_instance_id
    assert binding.runtime.spec.scenario_id == row["source_scenario_id"]
    assert binding.runtime.spec.split == "train"
    assert Path(binding.runtime.world_path).is_file()


def test_holdout_is_inference_only_and_training_fails_closed():
    row = next(item for item in _rows() if item["partition"] != "TRAIN_POOL")
    evaluation = load_binding(manifest_path=MANIFEST, handoff_index_path=INDEX,
                              materialization_index_path=MATERIALIZATIONS,
                              scenario_instance_id=row["scenario_instance_id"], purpose="EVAL")
    assert evaluation.runtime.spec.split == "eval"
    with pytest.raises(Sim09HandlerBindingError, match="TRAIN_POOL"):
        load_binding(manifest_path=MANIFEST, handoff_index_path=INDEX,
                     materialization_index_path=MATERIALIZATIONS,
                     scenario_instance_id=row["scenario_instance_id"], purpose="ONLINE_TRAINING")


def test_handoff_hash_tampering_fails_closed(tmp_path):
    bad = tmp_path / "index.json"
    value = json.loads(INDEX.read_text())
    value["scenario_manifest_sha256"] = "0" * 64
    bad.write_text(json.dumps(value))
    row = next(item for item in _rows() if item["partition"] == "TRAIN_POOL")
    with pytest.raises(Sim09HandlerBindingError, match="HASH_MISMATCH"):
        load_binding(manifest_path=MANIFEST, handoff_index_path=bad,
                     materialization_index_path=MATERIALIZATIONS,
                     scenario_instance_id=row["scenario_instance_id"], purpose="PILOT")


def test_collection_capable_binding_rejects_old_world_without_contact_system():
    row = next(item for item in _rows() if item["partition"] == "TRAIN_POOL")
    with pytest.raises(S8RuntimeScenarioError, match="CONTACT_SYSTEM_MISSING"):
        load_binding(
            manifest_path=MANIFEST,
            handoff_index_path=INDEX,
            materialization_index_path=MATERIALIZATIONS,
            scenario_instance_id=row["scenario_instance_id"],
            purpose="PILOT",
            require_contact_system=True,
        )


def test_training_base_loads_contact_before_sensors():
    require_contact_system_before_sensors(ROOT / "worlds/lab_training.sdf")
