from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from core.scenario_manager import (
    ValidationProtocolError,
    load_validation_protocol,
    select_validation_case,
)


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "params/qbot2e_sim09_validation_protocol.json"


def test_preflight_command_rejects_missing_checkpoint():
    protocol = load_validation_protocol(PROTOCOL)
    scenario = protocol["panels"]["quick"]["scenario_instance_ids"][0]
    command = [sys.executable, str(ROOT / "scripts/sim09_validation_protocol.py"),
               "--protocol", str(PROTOCOL), "--panel", "quick",
               "--scenario-instance-id", scenario, "--checkpoint", "/nonexistent/qbot-checkpoint.pt"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    assert "PYTORCH_CHECKPOINT_NOT_FOUND" in result.stderr


def test_frozen_protocol_matches_approved_catalog_and_partitions():
    protocol = load_validation_protocol(PROTOCOL)
    assert len(protocol["panels"]["quick"]["scenario_instance_ids"]) == 5
    assert len(protocol["panels"]["full_validation"]["scenario_instance_ids"]) == 16
    assert len(protocol["panels"]["final_test"]["scenario_instance_ids"]) == 18
    assert protocol["panels"]["final_test"]["allow_model_selection"] is False


def test_final_panel_is_fail_closed_but_validation_panels_are_selectable():
    protocol = load_validation_protocol(PROTOCOL)
    quick_id = protocol["panels"]["quick"]["scenario_instance_ids"][0]
    assert select_validation_case(
        protocol, panel="quick", scenario_instance_id=quick_id
    ).allow_model_selection
    final_id = protocol["panels"]["final_test"]["scenario_instance_ids"][0]
    with pytest.raises(ValidationProtocolError, match="EXPLICIT_ACCESS"):
        select_validation_case(protocol, panel="final_test", scenario_instance_id=final_id)
    case = select_validation_case(
        protocol, panel="final_test", scenario_instance_id=final_id, allow_final_test=True
    )
    assert not case.allow_model_selection


def test_catalog_mutation_is_rejected(tmp_path: Path):
    raw = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    catalog = (PROTOCOL.parent / raw["catalog_path"]).resolve()
    copied_catalog = tmp_path / "catalog.jsonl"
    copied_catalog.write_bytes(catalog.read_bytes() + b"\n")
    raw["catalog_path"] = str(copied_catalog)
    copied_protocol = tmp_path / "protocol.json"
    copied_protocol.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValidationProtocolError, match="HASH_MISMATCH"):
        load_validation_protocol(copied_protocol)
