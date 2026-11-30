from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from sim09_handler_trace_regression import TraceRegressionError, run_regression


MANIFEST = ROOT / "dataset/scenario_design/results/handoff_approved/scenario_manifest.jsonl"


def _s001_instance() -> str:
    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]
    return next(row["scenario_instance_id"] for row in rows if row["source_scenario_id"] == "S001")


def test_approved_rectangle_preserves_geometry_actions_rewards_and_terminal():
    result = run_regression(root=ROOT, scenario_instance_id=_s001_instance())
    assert result["status"] == "PASS_OFFLINE_DETERMINISTIC_REGRESSION"
    assert result["source_scenario_id"] == "S001"
    assert result["comparison"]["max_normalized_action_delta"] == 0.0
    assert result["comparison"]["max_reward_component_delta"] == 0.0
    assert result["comparison"]["reward_total_delta"] == 0.0
    assert result["legacy_trace"]["outcome"] == "success"
    assert len(result["legacy_trace"]["steps"]) == 12


def test_compound_fixture_is_rejected_from_rectangle_regression():
    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]
    compound = next(row for row in rows if row["geometry_variants"] in (["L_SHAPE"], ["V_SHAPE"]))
    with pytest.raises(TraceRegressionError, match="rectangle|primitive box"):
        run_regression(root=ROOT, scenario_instance_id=compound["scenario_instance_id"])
