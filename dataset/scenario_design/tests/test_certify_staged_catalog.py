from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "dataset/scenario_design"))

import certify_staged_catalog as module


def test_runner_is_sequential_bounded_and_resumable(tmp_path, monkeypatch):
    staged = tmp_path / "staged"
    entries = []
    for scenario_id in ("CAND_one", "CAND_two"):
        folder = staged / scenario_id
        folder.mkdir(parents=True)
        manifest = folder / "materialization_manifest.json"
        manifest.write_text(json.dumps({"scenario_instance_id": scenario_id}), encoding="utf-8")
        entries.append({"scenario_instance_id": scenario_id, "manifest_path": str(manifest),
                        "status": "OFFLINE_MATERIALIZED_NOT_GAZEBO_VERIFIED"})
    index_path = staged / "materialization_index.json"
    index_path.write_text(json.dumps({"scenario_count": 2, "entries": entries}), encoding="utf-8")
    calls = []

    monkeypatch.setattr(module, "_already_valid", lambda entry: entry["status"] == "GAZEBO_CERTIFIED")
    monkeypatch.setattr(module, "audit_staged", lambda root: {"status": "PROMOTION_READY"})

    def runner(*, manifest_path, resource_path, partition):
        calls.append((manifest_path, resource_path, partition))
        index = json.loads(index_path.read_text())
        selected = next(item for item in index["entries"] if Path(item["manifest_path"]) == manifest_path)
        selected["status"] = "GAZEBO_CERTIFIED"
        index_path.write_text(json.dumps(index), encoding="utf-8")
        return {"status": "PASS_REAL"}

    first = module.certify_staged_catalog(staged, tmp_path, max_scenes=1, runner=runner)
    assert first["status"] == "PAUSED_RESUMABLE"
    assert first["certified_after_run"] == 1
    assert len(calls) == 1
    second = module.certify_staged_catalog(staged, tmp_path, max_scenes=1, runner=runner)
    assert second["status"] == "ALL_CERTIFIED"
    assert second["certified_before_run"] == 1
    assert len(calls) == 2
