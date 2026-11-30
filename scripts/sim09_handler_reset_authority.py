"""Two-phase Scenario Handler authority for the single-threaded Sim09 node.

Gazebo scene preparation is synchronous, while the fresh odometry and
goal-aware observation necessarily arrive later through ROS callbacks.  This
adapter preserves the ScenarioRequest/ScenarioReady contract across that
boundary without allowing Sim09 to select or mutate scenario geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

from scenario_handler_runtime import ScenarioReady, ScenarioRequest
from sim09_handler_binding import Sim09HandlerBinding


class Sim09HandlerAuthorityError(RuntimeError):
    pass


@dataclass(frozen=True)
class PendingHandlerReset:
    request: ScenarioRequest
    reset_generation: int
    clock_epoch_id: str
    scene_evidence: dict[str, Any]


class Sim09HandlerResetAuthority:
    """Own one immutable handler-bound reset at a time."""

    def __init__(self, binding: Sim09HandlerBinding) -> None:
        self.binding = binding
        self._generation = 0
        self._pending: PendingHandlerReset | None = None
        self._completed: dict[str, ScenarioReady] = {}

    @property
    def pending(self) -> PendingHandlerReset | None:
        return self._pending

    def begin(
        self,
        *,
        episode_sequence: int,
        prepare_scene: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> PendingHandlerReset:
        if self._pending is not None:
            raise Sim09HandlerAuthorityError("HANDLER_RESET_ALREADY_PENDING")
        request_id = (
            f"SIM09:{self.binding.runtime.scenario_instance_id}:"
            f"episode-{int(episode_sequence)}"
        )
        if request_id in self._completed:
            raise Sim09HandlerAuthorityError("HANDLER_REQUEST_ALREADY_COMPLETED")
        request = replace(self.binding.request, request_id=request_id)
        request.validate()
        self._generation += 1
        generation = self._generation
        epoch = f"reset-{generation}"
        spec = self.binding.runtime.spec
        expected = {
            "request_id": request_id,
            "scenario_instance_id": self.binding.runtime.scenario_instance_id,
            "source_scenario_id": self.binding.runtime.source_scenario_id,
            "configuration_hash": self.binding.runtime.configuration_hash,
            "catalog_hash": self.binding.runtime.catalog_sha256,
            "reset_generation": generation,
            "clock_epoch_id": epoch,
            "world_name": None,
            "robot_start_pose_world": [spec.start_x, spec.start_y, spec.initial_yaw],
            "goal_world_xy": [spec.goal_x, spec.goal_y],
        }
        scene = prepare_scene(dict(expected))
        required = {
            "request_id", "scenario_instance_id", "configuration_hash", "catalog_hash",
            "reset_generation", "clock_epoch_id", "world_name", "scene_verified",
            "robot_pose_verified", "obstacle_poses_verified", "evidence_ref",
        }
        missing = required - scene.keys()
        if missing:
            raise Sim09HandlerAuthorityError(
                "HANDLER_SCENE_EVIDENCE_MISSING:" + ",".join(sorted(missing))
            )
        for key in (
            "request_id", "scenario_instance_id", "configuration_hash", "catalog_hash",
            "reset_generation", "clock_epoch_id",
        ):
            if scene.get(key) != expected[key]:
                raise Sim09HandlerAuthorityError(f"HANDLER_SCENE_{key.upper()}_MISMATCH")
        if not all(scene.get(key) is True for key in (
            "scene_verified", "robot_pose_verified", "obstacle_poses_verified"
        )):
            raise Sim09HandlerAuthorityError("HANDLER_SCENE_NOT_VERIFIED")
        self._pending = PendingHandlerReset(request, generation, epoch, dict(scene))
        return self._pending

    def complete(self, sensor_evidence: dict[str, Any]) -> ScenarioReady:
        pending = self._pending
        if pending is None:
            raise Sim09HandlerAuthorityError("NO_HANDLER_RESET_PENDING")
        scene = pending.scene_evidence
        for key, expected in (
            ("request_id", pending.request.request_id),
            ("scenario_instance_id", self.binding.runtime.scenario_instance_id),
            ("configuration_hash", self.binding.runtime.configuration_hash),
            ("catalog_hash", self.binding.runtime.catalog_sha256),
            ("reset_generation", pending.reset_generation),
            ("clock_epoch_id", pending.clock_epoch_id),
            ("world_name", scene["world_name"]),
        ):
            if sensor_evidence.get(key) != expected:
                raise Sim09HandlerAuthorityError(f"HANDLER_SENSOR_{key.upper()}_MISMATCH")
        if not all(sensor_evidence.get(key) is True for key in (
            "robot_pose_verified", "goal_observation_verified"
        )):
            raise Sim09HandlerAuthorityError("HANDLER_SENSOR_NOT_READY")
        receipt = sensor_evidence.get("ready_receipt_monotonic_ns")
        if not isinstance(receipt, int) or receipt <= 0:
            raise Sim09HandlerAuthorityError("HANDLER_READY_RECEIPT_INVALID")
        sensor_ref = sensor_evidence.get("evidence_ref")
        scene_ref = scene.get("evidence_ref")
        if not isinstance(sensor_ref, str) or not sensor_ref or not isinstance(scene_ref, str) or not scene_ref:
            raise Sim09HandlerAuthorityError("HANDLER_EVIDENCE_REF_MISSING")
        spec = self.binding.runtime.spec
        ready = ScenarioReady(
            request_id=pending.request.request_id,
            scenario_instance_id=self.binding.runtime.scenario_instance_id,
            catalog_hash=self.binding.runtime.catalog_sha256,
            reset_generation=pending.reset_generation,
            world_name=str(scene["world_name"]),
            robot_start_pose_world=(spec.start_x, spec.start_y, spec.initial_yaw),
            goal_world_xy=(spec.goal_x, spec.goal_y),
            scene_verified=True,
            robot_pose_verified=True,
            obstacle_poses_verified=True,
            goal_observation_verified=True,
            clock_epoch_id=pending.clock_epoch_id,
            ready_receipt_monotonic_ns=receipt,
            evidence_ref=f"scene={scene_ref};sensor={sensor_ref}",
            configuration_hash=self.binding.runtime.configuration_hash,
            scenario_source_id=self.binding.runtime.source_scenario_id,
            scenario_family_id=self.binding.runtime.spec.category,
        )
        self._completed[ready.request_id] = ready
        self._pending = None
        return ready

    def abort_pending(self) -> None:
        self._pending = None
