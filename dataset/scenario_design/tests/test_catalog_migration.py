from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "dataset/scenario_design"))

from catalog_migration import audit_staged, snapshot_active, stage_catalog


def _one_record_catalog(path: Path) -> None:
    source = ROOT / "dataset/scenario_design/scenario_candidates.jsonl"
    first = next(line for line in source.read_text(encoding="utf-8").splitlines() if line.strip())
    path.write_text(first + "\n", encoding="utf-8")


def test_snapshot_is_sibling_operational_copy(tmp_path):
    active = tmp_path / "generated"
    scenario = active / "CAND_test"
    scenario.mkdir(parents=True)
    world = scenario / "world.sdf"
    world.write_text("<sdf/>", encoding="utf-8")
    world_hash = __import__("hashlib").sha256(world.read_bytes()).hexdigest()
    manifest = {
        "scenario_instance_id": "CAND_test", "generated_world_path": str(world.resolve()),
        "generated_world_sha256": world_hash, "status": "GAZEBO_CERTIFIED"
    }
    manifest_path = scenario / "materialization_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    index = {
        "scenario_count": 1, "status_counts": {"GAZEBO_CERTIFIED": 1},
        "entries": [{"scenario_instance_id": "CAND_test", "generated_world_sha256": world_hash,
                     "manifest_path": str(manifest_path.resolve()), "status": "GAZEBO_CERTIFIED"}]
    }
    (active / "materialization_index.json").write_text(json.dumps(index), encoding="utf-8")
    receipt = snapshot_active(active, tmp_path / "generated_v1_rollback")
    assert receipt["status"] == "ROLLBACK_SNAPSHOT_READY"
    copied = json.loads((tmp_path / "generated_v1_rollback/CAND_test/materialization_manifest.json").read_text())
    assert Path(copied["generated_world_path"]).parent.parent.name == "generated_v1_rollback"
    assert active.is_dir()


def test_stage_requires_rollback_snapshot(tmp_path):
    active = tmp_path / "generated"
    active.mkdir()
    (active / "materialization_index.json").write_text(json.dumps({"entries": []}), encoding="utf-8")
    catalog = tmp_path / "catalog.jsonl"
    _one_record_catalog(catalog)
    with pytest.raises(RuntimeError, match="ROLLBACK_SNAPSHOT_REQUIRED"):
        stage_catalog(
            catalog_path=catalog, base_world=ROOT / "worlds/lab_training.sdf",
            active_root=active, snapshot_root=tmp_path / "rollback",
            staged_root=tmp_path / "staged",
        )


def test_offline_stage_is_not_promotable(tmp_path):
    active = tmp_path / "generated"
    active.mkdir()
    (active / "materialization_index.json").write_text(
        json.dumps({"entries": [], "scenario_count": 0, "status_counts": {}}), encoding="utf-8"
    )
    snapshot_active(active, tmp_path / "rollback")
    catalog = tmp_path / "catalog.jsonl"
    _one_record_catalog(catalog)
    state = stage_catalog(
        catalog_path=catalog, base_world=ROOT / "worlds/lab_training.sdf",
        active_root=active, snapshot_root=tmp_path / "rollback",
        staged_root=tmp_path / "staged",
    )
    assert state["status"] == "STAGED_OFFLINE_NOT_PROMOTABLE"
    audit = audit_staged(tmp_path / "staged")
    assert audit["status"] == "NOT_PROMOTABLE"
    assert audit["certified_count"] == 0
    assert any(issue.startswith("NOT_GAZEBO_CERTIFIED:") for issue in audit["issues"])
    assert not state["production_switched"]
