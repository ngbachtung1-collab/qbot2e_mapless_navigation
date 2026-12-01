import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.scenario_manager import (
    CatalogAdapter, ScenarioHandler, ScenarioHandlerError, ScenarioRequest,
)


def _row(identifier: str, partition: str = "TRAIN_POOL") -> dict:
    return {"schema_version": "candidate-1.0", "scenario_instance_id": identifier,
            "configuration_hash": identifier * 8, "primary_family": "OPEN_GOAL_APPROACH",
            "partition": partition, "start": {"x": 0, "y": 0},
            "goal": {"x": 1, "y": 1}, "obstacles": []}


class Backend:
    def __init__(self):
        self.calls = 0

    def prepare(self, record, generation, epoch, request):
        self.calls += 1
        return {"world_name": "lab", "scene_verified": True,
                "robot_pose_verified": True, "obstacle_poses_verified": True,
                "goal_observation_verified": True, "robot_start_pose_world": [0, 0, 0],
                "goal_world_xy": [1, 1], "evidence_ref": f"fixture/{generation}",
                "ready_receipt_monotonic_ns": 42}


def _catalog(tmp_path: Path) -> CatalogAdapter:
    path = tmp_path / "catalog.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in [_row("A"), _row("B"), _row("H", "STRUCTURAL_HOLDOUT")]) + "\n")
    return CatalogAdapter(path)


def test_exact_train_and_idempotent_request(tmp_path):
    catalog = _catalog(tmp_path)
    backend = Backend()
    handler = ScenarioHandler(catalog, backend)
    request = ScenarioRequest("req", catalog.catalog_hash, "EXPERT", ("TRAIN_POOL",), "A")
    first = handler.prepare(request)
    again = handler.prepare(request)
    assert first == again
    assert first.reset_generation == 1
    assert backend.calls == 1


def test_holdout_training_refuses_without_backend_call(tmp_path):
    catalog = _catalog(tmp_path)
    backend = Backend()
    handler = ScenarioHandler(catalog, backend)
    request = ScenarioRequest("req", catalog.catalog_hash, "ONLINE_TRAINING", ("STRUCTURAL_HOLDOUT",), "H")
    with pytest.raises(ScenarioHandlerError, match="SCENARIO_NOT_ELIGIBLE"):
        handler.prepare(request)
    assert backend.calls == 0


def test_selector_is_seed_repeatable(tmp_path):
    catalog = _catalog(tmp_path)
    backend = Backend()
    one = ScenarioHandler(catalog, backend).prepare(
        ScenarioRequest("one", catalog.catalog_hash, "EXPERT", ("TRAIN_POOL",), None, "uniform-v1", 7))
    two = ScenarioHandler(catalog, backend).prepare(
        ScenarioRequest("two", catalog.catalog_hash, "EXPERT", ("TRAIN_POOL",), None, "uniform-v1", 7))
    assert one.scenario_instance_id == two.scenario_instance_id


def test_recorded_comparison_family_extension_reaches_scenario_owner():
    import importlib.util
    from pathlib import Path
    from unittest.mock import patch
    import sys
    from core import scenario_manager

    source = Path(__file__).resolve().parents[2] / "core" / "scenario_manager.py"
    spec = importlib.util.spec_from_file_location("scenario_handler_runtime", source)
    legacy = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {spec.name: legacy}):
        spec.loader.exec_module(legacy)
    marker = "TEST_COMPATIBILITY_FAMILY"
    assert legacy.PRIMARY_FAMILIES is scenario_manager.PRIMARY_FAMILIES
    try:
        legacy.PRIMARY_FAMILIES.add(marker)
        assert marker in scenario_manager.PRIMARY_FAMILIES
    finally:
        legacy.PRIMARY_FAMILIES.discard(marker)


def test_legacy_sampler_keeps_seeded_scenario_and_spawn():
    import random
    from pathlib import Path
    from core.scenario_manager import ScenarioSampler, sample_randomized_spawn
    import tld3_training_core as legacy

    assert legacy.ScenarioSampler is ScenarioSampler
    assert legacy.sample_randomized_spawn is sample_randomized_spawn
    scenario_file = Path(__file__).resolve().parents[2] / "params" / "qbot2e_scenarios.yaml"
    scenario = ScenarioSampler(scenario_file, seed=90).sample_training(max_curriculum_level=4)
    assert scenario.scenario_id == "train_000001_narrow_gate_solved_narrow_gate"
    spawn = sample_randomized_spawn(scenario=scenario, rng=random.Random(91),
        position_jitter_m=.3, minimum_offset_m=.05, sample_attempts=200,
        robot_radius_m=.175, world_half_extent_m=2.5, obstacle_size_x_m=1, obstacle_size_y_m=.4)
    assert spawn == pytest.approx((0.1102869302564588, -0.2031841975349926, 0.3721135608680554))
