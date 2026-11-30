"""Strictly join independent Gazebo and reset-sensor readiness evidence.

This is deliberately a library rather than another ROS node.  The Scenario
Handler's caller owns subscriptions and can use this function as its readiness
probe.  A receipt is never correlated by arrival order or a legacy reset
counter: both sources must carry the Scenario Handler request identity.
"""

from __future__ import annotations

from typing import Any


class ScenarioReadyEvidenceError(RuntimeError):
    """A concrete reason that a complete ScenarioReady proof is unavailable."""


class ScenarioReadyEvidenceStore:
    """In-process, generation-keyed receipt store for a live readiness probe.

    ROS callbacks may call ``record_sensor`` and ``record_scene`` in either
    order.  ``consume`` is deliberately single-use, preventing a previous
    reset's measurements from being reused for another ScenarioReady token.
    The class performs no polling, timing inference, or request-ID generation.
    """

    def __init__(self) -> None:
        self._sensor: dict[tuple[str, int, str], dict[str, Any]] = {}
        self._scene: dict[tuple[str, int, str], dict[str, Any]] = {}

    @staticmethod
    def _key(evidence: dict[str, Any]) -> tuple[str, int, str]:
        request_id = evidence.get("request_id")
        generation = evidence.get("reset_generation")
        epoch = evidence.get("clock_epoch_id")
        if not isinstance(request_id, str) or not request_id or not isinstance(generation, int) or generation <= 0 or not isinstance(epoch, str) or not epoch:
            raise ScenarioReadyEvidenceError("EVIDENCE_BINDING_INVALID")
        return request_id, generation, epoch

    def record_sensor(self, evidence: dict[str, Any]) -> None:
        self._sensor[self._key(evidence)] = dict(evidence)

    def record_scene(self, evidence: dict[str, Any]) -> None:
        self._scene[self._key(evidence)] = dict(evidence)

    def consume(self, expected: dict[str, Any]) -> dict[str, Any]:
        key = self._key(expected)
        sensor = self._sensor.get(key)
        scene = self._scene.get(key)
        if sensor is None or scene is None:
            raise ScenarioReadyEvidenceError("WAITING_BOUND_READINESS_EVIDENCE")
        result = combine_readiness_evidence(sensor_evidence=sensor, scene_evidence=scene,
                                            expected=expected)
        del self._sensor[key]
        del self._scene[key]
        return result


def _same(source: str, evidence: dict[str, Any], expected: dict[str, Any], key: str) -> None:
    value = evidence.get(key)
    if value != expected[key]:
        raise ScenarioReadyEvidenceError(f"{source}_{key.upper()}_MISMATCH")


def combine_readiness_evidence(*, sensor_evidence: dict[str, Any],
                               scene_evidence: dict[str, Any],
                               expected: dict[str, Any]) -> dict[str, Any]:
    """Return backend-ready evidence only after a fully bound proof.

    ``expected`` is derived by the Scenario Handler from its request and
    selected immutable catalog record.  It must include ``request_id``,
    ``scenario_instance_id``, ``configuration_hash``, ``reset_generation``,
    ``clock_epoch_id``, ``world_name``, ``robot_start_pose_world`` and
    ``goal_world_xy``.  Both evidence sources must name the same request;
    legacy generated counters are insufficient by design.
    """
    if not isinstance(sensor_evidence, dict) or not isinstance(scene_evidence, dict):
        raise ScenarioReadyEvidenceError("EVIDENCE_NOT_OBJECT")
    required_expected = {
        "request_id", "scenario_instance_id", "configuration_hash", "catalog_hash",
        "reset_generation", "clock_epoch_id", "world_name",
        "robot_start_pose_world", "goal_world_xy",
    }
    missing = required_expected - expected.keys()
    if missing:
        raise ScenarioReadyEvidenceError("EXPECTED_BINDING_MISSING:" + ",".join(sorted(missing)))
    for source, evidence in (("SENSOR", sensor_evidence), ("SCENE", scene_evidence)):
        for key in ("request_id", "scenario_instance_id", "configuration_hash",
                    "reset_generation", "clock_epoch_id", "world_name"):
            _same(source, evidence, expected, key)
    for key in ("robot_pose_verified", "goal_observation_verified"):
        if sensor_evidence.get(key) is not True:
            raise ScenarioReadyEvidenceError(f"SENSOR_{key.upper()}_NOT_VERIFIED")
    for key in ("scene_verified", "robot_pose_verified", "obstacle_poses_verified"):
        if scene_evidence.get(key) is not True:
            raise ScenarioReadyEvidenceError(f"SCENE_{key.upper()}_NOT_VERIFIED")
    receipt = sensor_evidence.get("ready_receipt_monotonic_ns")
    if not isinstance(receipt, int) or receipt <= 0:
        raise ScenarioReadyEvidenceError("SENSOR_READY_RECEIPT_INVALID")
    scene_ref = scene_evidence.get("evidence_ref")
    sensor_ref = sensor_evidence.get("evidence_ref")
    if not isinstance(scene_ref, str) or not scene_ref or not isinstance(sensor_ref, str) or not sensor_ref:
        raise ScenarioReadyEvidenceError("EVIDENCE_REFERENCE_MISSING")
    return {
        "request_id": expected["request_id"],
        "scenario_instance_id": expected["scenario_instance_id"],
        "configuration_hash": expected["configuration_hash"],
        "catalog_hash": expected["catalog_hash"],
        "reset_generation": expected["reset_generation"],
        "clock_epoch_id": expected["clock_epoch_id"],
        "world_name": expected["world_name"],
        "robot_start_pose_world": list(expected["robot_start_pose_world"]),
        "goal_world_xy": list(expected["goal_world_xy"]),
        "scene_verified": True,
        "robot_pose_verified": True,
        "obstacle_poses_verified": True,
        "goal_observation_verified": True,
        "ready_receipt_monotonic_ns": receipt,
        "evidence_ref": f"scene={scene_ref};sensor={sensor_ref}",
        "sensor_source_stamp_ns": sensor_evidence.get("observation_source_stamp_ns"),
        "scene_verified_entities": scene_evidence.get("verified_entities", []),
    }
