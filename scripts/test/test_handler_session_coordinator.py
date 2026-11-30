from pathlib import Path
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from episode_handler_runtime import EpisodeHandler, EpisodeState
from handler_session_coordinator import HandlerSessionCoordinator, HandlerSessionError
from scenario_handler_runtime import CatalogAdapter, ScenarioHandler, ScenarioRequest


class Backend:
    def __init__(self):
        self.calls = 0

    def prepare(self, record, generation, epoch, request):
        self.calls += 1
        return {"world_name": "lab", "scene_verified": True, "robot_pose_verified": True,
                "obstacle_poses_verified": True, "goal_observation_verified": True,
                "robot_start_pose_world": [0, 0, 0], "goal_world_xy": [1, 1],
                "evidence_ref": "proof", "ready_receipt_monotonic_ns": 1}


def _coordinator(tmp_path):
    manifest = tmp_path / "catalog.jsonl"
    row = {"scenario_instance_id": "S1", "configuration_hash": "cfg", "primary_family": "OPEN_GOAL_APPROACH",
           "partition": "TRAIN_POOL", "start": {}, "goal": {}, "obstacles": [], "schema_version": "1"}
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    backend = Backend()
    handler = ScenarioHandler(CatalogAdapter(manifest), backend)
    return HandlerSessionCoordinator(scenario_handler=handler, episode_handler=EpisodeHandler(tmp_path / "runs")), handler, backend


def _request(handler):
    return ScenarioRequest("req", handler.catalog.catalog_hash, "EXPERT", ("TRAIN_POOL",), "S1")


def test_start_delegates_only_to_scenario_handler_then_arms_episode(tmp_path):
    coordinator, handler, backend = _coordinator(tmp_path)
    result = coordinator.start(_request(handler), controller_source="EXPERT", run_id="run-1")
    assert result["status"] == "WAIT_FRESH_OBSERVATION"
    assert backend.calls == 1
    assert coordinator.episode_handler.state is EpisodeState.WAIT_FRESH_OBSERVATION
    assert coordinator.episode_handler.ready.configuration_hash == "cfg"
    assert coordinator.episode_handler.ready.scenario_source_id == ""
    assert coordinator.episode_handler.ready.scenario_family_id == "OPEN_GOAL_APPROACH"
    assert coordinator.start(_request(handler), controller_source="EXPERT")["status"] == "ALREADY_ARMED"
    assert backend.calls == 1


def test_read_only_request_cannot_arm_training_controller(tmp_path):
    coordinator, handler, _ = _coordinator(tmp_path)
    request = ScenarioRequest("eval", handler.catalog.catalog_hash, "EVAL", ("TRAIN_POOL",), "S1")
    with pytest.raises(HandlerSessionError, match="PURPOSE_CONTROLLER_MISMATCH"):
        coordinator.start(request, controller_source="EXPERT")


@pytest.mark.parametrize(("purpose", "controller"), [
    ("EXPERT", "FREE_EXPLORE"), ("FREE_EXPLORE", "ONLINE_TRAINING"),
    ("ONLINE_TRAINING", "EXPERT"), ("FREE_ROAMING", "INFERENCE"),
])
def test_wrong_controller_within_same_broad_mode_is_rejected(tmp_path, purpose, controller):
    coordinator, handler, backend = _coordinator(tmp_path)
    request = ScenarioRequest("request-" + purpose, handler.catalog.catalog_hash, purpose, ("TRAIN_POOL",), "S1")
    with pytest.raises(HandlerSessionError, match="PURPOSE_CONTROLLER_MISMATCH"):
        coordinator.start(request, controller_source=controller)
    assert backend.calls == 0


def test_pilot_is_explicit_noncollecting_controller_mode(tmp_path):
    coordinator, handler, backend = _coordinator(tmp_path)
    request = ScenarioRequest("pilot", handler.catalog.catalog_hash, "PILOT", ("TRAIN_POOL",), "S1")
    result = coordinator.start(request, controller_source="PILOT", run_id="pilot-run")
    assert result["status"] == "WAIT_FRESH_OBSERVATION"
    assert backend.calls == 1
