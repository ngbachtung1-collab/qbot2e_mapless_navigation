from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from sim09_compound_collision_regression import run_regression


def test_l_and_v_runtime_geometry_matches_certified_materialization():
    result = run_regression(root=ROOT)
    assert result["status"] == "PASS_OFFLINE_GEOMETRIC_REGRESSION"
    assert [fixture["variant"] for fixture in result["fixtures"]] == ["L_SHAPE", "V_SHAPE"]
    for fixture in result["fixtures"]:
        assert fixture["runtime_matches_certified_materialization"] is True
        assert len(fixture["runtime_components"]) == 2
        assert all(probe["collision"] for probe in fixture["probes"]["component_center_probes"])
        counts = fixture["probes"]["classification_counts"]
        assert counts["legacy_false_negative"] + counts["legacy_false_positive"] > 0


def test_v_arm_angles_are_not_silently_flattened():
    result = run_regression(root=ROOT)
    fixture = next(item for item in result["fixtures"] if item["variant"] == "V_SHAPE")
    angles = [component["yaw_rad"] for component in fixture["runtime_components"]]
    assert math.isclose(angles[0], math.radians(-35.0), abs_tol=1.0e-12)
    assert math.isclose(angles[1], math.radians(35.0), abs_tol=1.0e-12)
    assert fixture["partition"] == "STRUCTURAL_HOLDOUT"
    assert fixture["purpose"] == "EVAL"
    assert fixture["training_eligible"] is False


def test_collision_reward_and_scale_are_unchanged():
    reward = run_regression(root=ROOT)["collision_reward_semantics"]
    assert reward["terminal_reward"] == -20.0
    assert reward["real_reward_before_nonterminal_terms"] == -20.0
    assert reward["training_reward"] == -40.0
