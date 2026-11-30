"""Gazebo binding for the Scenario Handler's approved materialized worlds.

This is intentionally a thin bridge over ``training_manager_scenario``.  It
does not launch Gazebo, generate geometry, or accept a Boolean reset reply as
readiness.  The running ROS process supplies the post-reset sensor/pose probe.
"""

from __future__ import annotations

from typing import Any, Callable

from scenario_handler_runtime import ScenarioHandlerError, ScenarioRequest
from training_manager_scenario import ScenarioManager


class GazeboMaterializedSceneBackend:
    """Reset a loaded certified world, then require measured-ready evidence."""

    def __init__(self, manager: ScenarioManager,
                 readiness_probe: Callable[[dict[str, Any], int, str], dict[str, Any]]) -> None:
        self.manager = manager
        self.readiness_probe = readiness_probe

    def prepare(self, record: dict[str, Any], reset_generation: int,
                clock_epoch_id: str, request: ScenarioRequest) -> dict[str, Any]:
        scenario_id = str(record.get("scenario_instance_id", ""))
        if not scenario_id:
            raise ScenarioHandlerError("BACKEND_SCENARIO_ID_MISSING")
        if request.catalog_hash != self.manager.catalog_hash:
            raise ScenarioHandlerError("BACKEND_CATALOG_HASH_MISMATCH")
        # ``reset_request`` binds the selected immutable materialization to the
        # existing world-control route and rejects missing acknowledgement.
        try:
            reset = self.manager.reset_request(scenario_id, request.reset_seed or 0)
        except Exception as exc:
            raise ScenarioHandlerError(f"SETUP_FAILED_RESET:{type(exc).__name__}:{exc}") from exc
        if reset.get("status") != "RESET_ACKNOWLEDGED":
            raise ScenarioHandlerError("SETUP_FAILED_RESET_UNACKNOWLEDGED")
        try:
            measured = self.readiness_probe(reset, reset_generation, clock_epoch_id)
        except Exception as exc:
            raise ScenarioHandlerError(f"SETUP_FAILED_READINESS_PROBE:{type(exc).__name__}:{exc}") from exc
        if not isinstance(measured, dict):
            raise ScenarioHandlerError("SETUP_FAILED_INVALID_READINESS_PROBE")
        # A probe must bind its observation and entity measurements to this
        # exact generation.  Receipt order alone is intentionally insufficient.
        if measured.get("reset_generation") != reset_generation:
            raise ScenarioHandlerError("SETUP_FAILED_GENERATION_MISMATCH")
        if measured.get("clock_epoch_id") != clock_epoch_id:
            raise ScenarioHandlerError("SETUP_FAILED_CLOCK_EPOCH_MISMATCH")
        if measured.get("scenario_instance_id") != scenario_id:
            raise ScenarioHandlerError("SETUP_FAILED_SCENARIO_MISMATCH")
        required = {"world_name", "scene_verified", "robot_pose_verified",
                    "obstacle_poses_verified", "goal_observation_verified",
                    "robot_start_pose_world", "goal_world_xy", "evidence_ref",
                    "ready_receipt_monotonic_ns"}
        absent = required - measured.keys()
        if absent:
            raise ScenarioHandlerError(f"SETUP_FAILED_EVIDENCE_MISSING:{','.join(sorted(absent))}")
        return dict(measured)
