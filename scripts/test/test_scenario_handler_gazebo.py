from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scenario_handler_gazebo import GazeboMaterializedSceneBackend
from scenario_handler_runtime import ScenarioHandlerError, ScenarioRequest


class Manager:
    catalog_hash = "hash"

    def reset_request(self, scenario_id, seed):
        return {"status": "RESET_ACKNOWLEDGED", "scenario_instance_id": scenario_id,
                "reset_evidence": {"reset_seed": seed}}


def _request():
    return ScenarioRequest("r", "hash", "EXPERT", ("TRAIN_POOL",), "SCN", reset_seed=7)


def _probe(reset, generation, epoch):
    return {"scenario_instance_id": "SCN", "reset_generation": generation, "clock_epoch_id": epoch,
            "world_name": "lab", "scene_verified": True, "robot_pose_verified": True,
            "obstacle_poses_verified": True, "goal_observation_verified": True,
            "robot_start_pose_world": [0, 0, 0], "goal_world_xy": [1, 1],
            "evidence_ref": "probe.json", "ready_receipt_monotonic_ns": 4}


def test_backend_requires_generation_bound_probe():
    backend = GazeboMaterializedSceneBackend(Manager(), _probe)
    result = backend.prepare({"scenario_instance_id": "SCN"}, 4, "epoch-4", _request())
    assert result["scene_verified"] is True


def test_backend_rejects_old_epoch_probe():
    backend = GazeboMaterializedSceneBackend(Manager(), lambda *_: {**_probe(None, 4, "old"), "clock_epoch_id": "old"})
    with pytest.raises(ScenarioHandlerError, match="CLOCK_EPOCH"):
        backend.prepare({"scenario_instance_id": "SCN"}, 4, "epoch-4", _request())
