"""Isolated protocol for the user-requested experimental scene only."""
from pathlib import Path
import hashlib
import json
from sim09_validation_protocol import ValidationCase


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_validation_protocol(path):
    path = Path(path).expanduser().resolve()
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("schema_version") != "SIM09_EXPERIMENTAL_SCENE_V1":
        raise ValueError("experimental protocol schema mismatch")
    for key in ("catalog", "materialization_index", "handoff_index"):
        asset = Path(protocol[f"{key}_path"]).resolve()
        if not asset.is_file() or _hash(asset) != protocol[f"{key}_sha256"]:
            raise ValueError(f"experimental {key} hash mismatch")
    catalog = Path(protocol["catalog_path"]).resolve()
    rows = [json.loads(line) for line in catalog.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 1:
        raise ValueError("experimental catalog must contain exactly one scene")
    row = rows[0]
    if (row.get("partition") != "EXPERIMENTAL" or
            row.get("approval_scope") != "USER_REQUESTED_EXPERIMENT_ONLY" or
            row.get("live_feasibility_status") != "GAZEBO_CERTIFIED"):
        raise ValueError("experimental scene authorization or verification missing")
    protocol["_protocol_path"] = str(path)
    protocol["_catalog_path"] = str(catalog)
    protocol["_catalog_rows"] = {row["scenario_instance_id"]: row}
    return protocol


def select_validation_case(protocol, *, panel, scenario_instance_id, allow_final_test=False):
    del allow_final_test
    if panel != "experimental" or scenario_instance_id not in protocol["_catalog_rows"]:
        raise ValueError("scene is not in this experimental protocol")
    row = protocol["_catalog_rows"][scenario_instance_id]
    return ValidationCase(panel="experimental", scenario_instance_id=scenario_instance_id,
                          source_scenario_id=row["source_scenario_id"], partition="EXPERIMENTAL",
                          catalog_sha256=protocol["catalog_sha256"], allow_model_selection=False)
