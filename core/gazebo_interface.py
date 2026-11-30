"""Gazebo scene and pose interfaces."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Callable, TYPE_CHECKING

POSE_SOURCES = frozenset({"ODOMETRY", "GAZEBO_WORLD", "LEGACY_UNSPECIFIED"})

if TYPE_CHECKING:
    from scenario_handler_runtime import ScenarioRequest
    from training_manager_scenario import ScenarioManager


class GazeboMaterializedSceneBackend:
    """Reset a loaded certified world, then require measured-ready evidence."""

    def __init__(self, manager: ScenarioManager,
                 readiness_probe: Callable[[dict[str, Any], int, str], dict[str, Any]]) -> None:
        self.manager = manager
        self.readiness_probe = readiness_probe

    def prepare(self, record: dict[str, Any], reset_generation: int,
                clock_epoch_id: str, request: ScenarioRequest) -> dict[str, Any]:
        from scenario_handler_runtime import ScenarioHandlerError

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


def resolve_pose_source_lineage(*, saved_source: Any, current_source: str,
                                allow_transfer: bool, replay_mode: str | None,
                                checkpoint_sha256: str,
                                previous_lineage: Any = None) -> dict[str, Any] | None:
    if current_source not in {"ODOMETRY", "GAZEBO_WORLD"}:
        raise ValueError("invalid live observation pose source")
    source = "LEGACY_UNSPECIFIED" if saved_source is None else saved_source
    if source not in POSE_SOURCES:
        raise ValueError("checkpoint observation pose source is invalid")
    if previous_lineage is not None and not isinstance(previous_lineage, dict):
        raise ValueError("checkpoint pose-source lineage is invalid")
    if source == current_source:
        return previous_lineage
    if not allow_transfer:
        raise ValueError(
            f"checkpoint pose source {source} differs from live source {current_source}; "
            "an explicit pose-source transfer is required")
    if replay_mode == "restore":
        raise ValueError("pose-source transfer requires fresh online replay; historical frozen data stays unchanged")
    if (not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) != 64 or
            any(c not in "0123456789abcdef" for c in checkpoint_sha256)):
        raise ValueError("checkpoint digest is required for pose-source transfer")
    return {"kind": "EXPLICIT_POSE_SOURCE_TRANSFER_V1", "saved_pose_source": source,
            "live_pose_source": current_source, "source_checkpoint_sha256": checkpoint_sha256,
            "previous_lineage": previous_lineage}


@dataclass(frozen=True)
class GazeboGoalEvidence:
    episode_id: int
    scenario_instance_id: str
    source_stamp_ns: int
    receipt_monotonic_ns: int
    robot_xy: tuple[float, float]
    goal_xy: tuple[float, float]
    center_distance_m: float
    pose_sha256: str


class GazeboGoalObserver:
    """Find a fresh Gazebo pose whose robot center is inside the goal radius.

    The caller provides the scene's approved goal, existing trainer threshold,
    and pose tolerance. This module neither publishes events nor changes the
    trainer's goal rule. A new instance must be armed for each episode.
    """

    def __init__(self, *, episode_id: int, scenario_instance_id: str,
                 robot_entity: str, goal_entity: str,
                 expected_goal_xy: tuple[float, float], goal_threshold_m: float,
                 goal_pose_tolerance_m: float, armed_at_monotonic_ns: int):
        if type(episode_id) is not int or episode_id < 1:
            raise ValueError("episode_id must be positive")
        if not all(isinstance(value, str) and value.strip() for value in
                   (scenario_instance_id, robot_entity, goal_entity)):
            raise ValueError("scenario and entity names are required")
        if robot_entity == goal_entity:
            raise ValueError("robot and goal entities must be distinct")
        if len(expected_goal_xy) != 2 or not all(math.isfinite(v) for v in expected_goal_xy):
            raise ValueError("expected goal must contain finite x and y")
        if not math.isfinite(goal_threshold_m) or goal_threshold_m <= 0:
            raise ValueError("goal threshold must be positive")
        if not math.isfinite(goal_pose_tolerance_m) or goal_pose_tolerance_m < 0:
            raise ValueError("goal pose tolerance must be non-negative")
        if type(armed_at_monotonic_ns) is not int or armed_at_monotonic_ns <= 0:
            raise ValueError("arm receipt time must be positive")
        self.episode_id = episode_id
        self.scenario_instance_id = scenario_instance_id
        self.robot_entity = robot_entity
        self.goal_entity = goal_entity
        self.expected_goal_xy = expected_goal_xy
        self.goal_threshold_m = goal_threshold_m
        self.goal_pose_tolerance_m = goal_pose_tolerance_m
        self.armed_at_monotonic_ns = armed_at_monotonic_ns
        self.last_source_stamp_ns = 0
        self.last_valid_receipt_monotonic_ns = 0
        self.evidence: GazeboGoalEvidence | None = None
        self.latest_pose: GazeboGoalEvidence | None = None

    def observe(self, pose_vector: Any, *, receipt_monotonic_ns: int) -> GazeboGoalEvidence | None:
        if type(receipt_monotonic_ns) is not int or receipt_monotonic_ns <= self.armed_at_monotonic_ns:
            raise ValueError("pose receipt is not fresh for this episode")
        stamp = pose_vector.header.stamp
        if not 0 <= int(stamp.nsec) < 1_000_000_000:
            raise ValueError("invalid Gazebo timestamp")
        source_stamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nsec)
        if source_stamp_ns <= self.last_source_stamp_ns:
            raise ValueError("Gazebo pose timestamp is stale or invalid")
        matches = {}
        for pose in pose_vector.pose:
            if pose.name in (self.robot_entity, self.goal_entity):
                if pose.name in matches:
                    raise ValueError("duplicate Gazebo entity in pose message")
                xy = (float(pose.position.x), float(pose.position.y))
                if not all(math.isfinite(v) for v in xy):
                    raise ValueError("Gazebo pose is non-finite")
                matches[pose.name] = xy
        if set(matches) != {self.robot_entity, self.goal_entity}:
            raise ValueError("Gazebo pose message lacks robot or goal entity")
        robot_xy, goal_xy = matches[self.robot_entity], matches[self.goal_entity]
        if math.dist(goal_xy, self.expected_goal_xy) > self.goal_pose_tolerance_m:
            raise ValueError("Gazebo goal does not match the active scene")
        self.last_source_stamp_ns = source_stamp_ns
        self.last_valid_receipt_monotonic_ns = receipt_monotonic_ns
        distance = math.dist(robot_xy, goal_xy)
        self.latest_pose = GazeboGoalEvidence(
            episode_id=self.episode_id, scenario_instance_id=self.scenario_instance_id,
            source_stamp_ns=source_stamp_ns, receipt_monotonic_ns=receipt_monotonic_ns,
            robot_xy=robot_xy, goal_xy=goal_xy, center_distance_m=distance,
            pose_sha256=hashlib.sha256(pose_vector.SerializeToString()).hexdigest(),
        )
        if distance <= self.goal_threshold_m:
            self.evidence = self.latest_pose
        return self.evidence
