from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scenario_ready_evidence import (ScenarioReadyEvidenceError, ScenarioReadyEvidenceStore,
                                     combine_readiness_evidence)


def _expected():
    return {"request_id": "req-7", "scenario_instance_id": "S-1", "configuration_hash": "cfg", "catalog_hash": "cat",
            "reset_generation": 2, "clock_epoch_id": "reset-2", "world_name": "lab",
            "robot_start_pose_world": [0, 0, 0], "goal_world_xy": [1, 2]}


def _sensor():
    return {**{key: _expected()[key] for key in ("request_id", "scenario_instance_id", "configuration_hash", "reset_generation", "clock_epoch_id", "world_name")},
            "robot_pose_verified": True, "goal_observation_verified": True,
            "ready_receipt_monotonic_ns": 34, "observation_source_stamp_ns": 12,
            "evidence_ref": "sensor.json"}


def _scene():
    return {**{key: _expected()[key] for key in ("request_id", "scenario_instance_id", "configuration_hash", "reset_generation", "clock_epoch_id", "world_name")},
            "scene_verified": True, "robot_pose_verified": True, "obstacle_poses_verified": True,
            "evidence_ref": "scene.json", "verified_entities": ["qbot2e", "O01"]}


def test_combines_only_identity_bound_evidence():
    joined = combine_readiness_evidence(sensor_evidence=_sensor(), scene_evidence=_scene(), expected=_expected())
    assert joined["scene_verified"] is True
    assert joined["evidence_ref"] == "scene=scene.json;sensor=sensor.json"


def test_rejects_legacy_counter_without_request_identity():
    sensor = _sensor()
    del sensor["request_id"]
    with pytest.raises(ScenarioReadyEvidenceError, match="SENSOR_REQUEST_ID_MISMATCH"):
        combine_readiness_evidence(sensor_evidence=sensor, scene_evidence=_scene(), expected=_expected())


def test_rejects_unverified_scene_even_when_sensor_is_ready():
    scene = _scene()
    scene["obstacle_poses_verified"] = False
    with pytest.raises(ScenarioReadyEvidenceError, match="SCENE_OBSTACLE_POSES_VERIFIED_NOT_VERIFIED"):
        combine_readiness_evidence(sensor_evidence=_sensor(), scene_evidence=scene, expected=_expected())


def test_store_is_generation_bound_and_consumes_once():
    store = ScenarioReadyEvidenceStore()
    store.record_sensor(_sensor())
    with pytest.raises(ScenarioReadyEvidenceError, match="WAITING_BOUND"):
        store.consume(_expected())
    store.record_scene(_scene())
    assert store.consume(_expected())["request_id"] == "req-7"
    with pytest.raises(ScenarioReadyEvidenceError, match="WAITING_BOUND"):
        store.consume(_expected())
