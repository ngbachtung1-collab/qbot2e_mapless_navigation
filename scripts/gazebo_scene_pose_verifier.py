"""Verify a loaded materialized scene from Gazebo's pose-info text stream."""

from __future__ import annotations

import math
from typing import Any


class ScenePoseVerificationError(RuntimeError):
    pass


def parse_pose_info(text: str) -> dict[str, dict[str, float]]:
    """Parse the relevant fields of one ``gz topic -e pose/info`` reply."""
    lines = text.splitlines()
    result: dict[str, dict[str, float]] = {}
    index = 0
    while index < len(lines):
        if lines[index].strip().startswith('name: "'):
            name = lines[index].strip().split('"', 2)[1]
            fields: dict[str, float] = {}
            section = ""
            index += 1
            while index < len(lines) and not lines[index].strip().startswith('name: "'):
                stripped = lines[index].strip()
                if stripped in {"position {", "orientation {"}:
                    section = stripped.split()[0]
                    if section == "orientation":
                        fields["orientation_present"] = 1.0
                elif stripped == "}":
                    section = ""
                elif section and ":" in stripped:
                    key, value = stripped.split(":", 1)
                    if key in {"x", "y", "z", "w"}:
                        fields[f"{section}_{key}"] = float(value.strip())
                index += 1
            result[name] = fields
            continue
        index += 1
    return result


def _yaw(pose: dict[str, float]) -> float:
    # Gazebo's protobuf text format omits fields holding their scalar default.
    # A completely omitted orientation means the conventional identity pose;
    # inside a present orientation block, omitted z/w components are zero.
    if not pose.get("orientation_present"):
        return 0.0
    z = pose.get("orientation_z", 0.0)
    w = pose.get("orientation_w", 0.0)
    norm = math.hypot(z, w)
    if norm < 1.0e-12:
        raise ScenePoseVerificationError("POSE_ORIENTATION_INVALID")
    z /= norm
    w /= norm
    return math.atan2(2.0 * w * z, 1.0 - 2.0 * z * z)


def _angular_difference(left: float, right: float) -> float:
    return math.atan2(math.sin(left - right), math.cos(left - right))


def _require_xy_yaw(name: str, actual: dict[str, float], expected: tuple[float, float, float],
                    tolerance: float) -> None:
    # Gazebo's protobuf text format omits scalar fields whose value is the
    # default. Position coordinates therefore may be absent for an entity at
    # x=0 and/or y=0; an absent coordinate in a parsed Pose is 0.0 by contract.
    observed = (actual.get("position_x", 0.0), actual.get("position_y", 0.0), _yaw(actual))
    dx, dy = abs(observed[0] - expected[0]), abs(observed[1] - expected[1])
    dyaw = abs(_angular_difference(observed[2], expected[2]))
    if dx > tolerance or dy > tolerance or dyaw > tolerance:
        raise ScenePoseVerificationError(
            f"POSE_MISMATCH:{name}:dx={dx:.3g}:dy={dy:.3g}:dyaw={dyaw:.3g}"
        )


def verify_materialized_pose_info(*, manifest: dict[str, Any], pose_info_text: str,
                                  robot_start_pose_world: tuple[float, float, float] | None = None,
                                  goal_world_xy: tuple[float, float] | None = None,
                                  tolerance: float = 1.0e-8,
                                  robot_tolerance: float | None = None) -> dict[str, Any]:
    """Check the immutable SDF manifest against independent live poses.

    The tolerance defaults to the existing materialization live-evidence
    verifier's tolerance.  Robot Z is intentionally not checked: Gazebo
    physics settles the initial 0.01 m pose slightly after reset.
    """
    if tolerance < 0.0 or (robot_tolerance is not None and robot_tolerance < 0.0):
        raise ValueError("tolerance must be non-negative")
    poses = parse_pose_info(pose_info_text)
    signature = manifest.get("preserved_interface_signature", {})
    robot = signature.get("robot_entity_name")
    goal = signature.get("goal_entity_name")
    if not isinstance(robot, str) or not isinstance(goal, str):
        raise ScenePoseVerificationError("MANIFEST_INTERFACE_MISSING")
    for name in (robot, goal):
        if name not in poses:
            raise ScenePoseVerificationError(f"LIVE_ENTITY_MISSING:{name}")
    robot_source = robot_start_pose_world if robot_start_pose_world is not None else manifest.get("robot_start_pose_world")
    robot_expected = tuple(float(v) for v in (robot_source or ()))
    # Older materialization manifests do not duplicate these two values; their
    # SDF remains the authoritative representation, so callers may supply the
    # expected robot/goal pose explicitly through the manifest compatibility
    # fields added by the scenario backend.
    if len(robot_expected) != 3:
        raise ScenePoseVerificationError("MANIFEST_ROBOT_START_MISSING")
    goal_expected = goal_world_xy if goal_world_xy is not None else manifest.get("goal_world_xy")
    if not isinstance(goal_expected, (list, tuple)) or len(goal_expected) != 2:
        raise ScenePoseVerificationError("MANIFEST_GOAL_MISSING")
    _require_xy_yaw(robot, poses[robot], robot_expected,
                    tolerance if robot_tolerance is None else robot_tolerance)
    _require_xy_yaw(goal, poses[goal], (float(goal_expected[0]), float(goal_expected[1]), 0.0), tolerance)
    expected_names: list[str] = []
    for obstacle in manifest.get("obstacles", []):
        name = str(obstacle.get("object_id", ""))
        if not name or name not in poses:
            raise ScenePoseVerificationError(f"LIVE_ENTITY_MISSING:{name or '<empty>'}")
        model_pose = obstacle.get("model_pose")
        if not isinstance(model_pose, list) or len(model_pose) != 6:
            raise ScenePoseVerificationError(f"MANIFEST_OBSTACLE_POSE_MISSING:{name}")
        _require_xy_yaw(name, poses[name], (float(model_pose[0]), float(model_pose[1]), float(model_pose[5])), tolerance)
        expected_names.append(name)
    return {"scene_verified": True, "robot_pose_verified": True,
            "obstacle_poses_verified": True, "verified_entities": [robot, goal, *expected_names]}
