import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scenario_handler_runtime import CatalogAdapter


ROOT = Path(__file__).resolve().parents[2]


def test_v11_autonomous_pool_has_98_certified_train_rows_and_excludes_consumed_pair():
    manifest = (ROOT / "dataset/scenario_design/extensions/v11_scrambled_start_goal"
                / "autonomous_remaining_98/scenario_manifest.jsonl")
    audit = manifest.parent / "pool_audit.json"
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line]
    assert len(rows) == 98
    assert {row["scenario_instance_id"] for row in rows}.isdisjoint({
        "CAND_ffef6d0a1ab7c178", "CAND_be260a4d5903be9b"})
    assert all(row["partition"] == "TRAIN_POOL" for row in rows)
    assert all(row["live_feasibility_status"] == "GAZEBO_CERTIFIED" for row in rows)
    assert CatalogAdapter(manifest).records
    assert json.loads(audit.read_text())["selected_count"] == 98
