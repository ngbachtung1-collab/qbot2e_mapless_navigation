"""Gazebo scene and pose interfaces."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import json
import threading
from collections import deque
from pathlib import Path
import xml.etree.ElementTree as ET
from typing import Any, Callable, Iterable, Optional, TYPE_CHECKING

POSE_SOURCES = frozenset({"ODOMETRY", "GAZEBO_WORLD", "LEGACY_UNSPECIFIED"})

if TYPE_CHECKING:
    from core.scenario_manager import ScenarioRequest
    from core.scenario_manager import ScenarioManager


class GazeboMaterializedSceneBackend:
    """Reset a loaded certified world, then require measured-ready evidence."""

    def __init__(self, manager: ScenarioManager,
                 readiness_probe: Callable[[dict[str, Any], int, str], dict[str, Any]]) -> None:
        self.manager = manager
        self.readiness_probe = readiness_probe

    def prepare(self, record: dict[str, Any], reset_generation: int,
                clock_epoch_id: str, request: ScenarioRequest) -> dict[str, Any]:
        from core.scenario_manager import ScenarioHandlerError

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


def publish_dynamic_velocity(publisher: Any, twist_type: Any, velocity: list | tuple) -> None:
    """Send the established Gazebo velocity command only to a connected controller."""
    if (not isinstance(velocity, (list, tuple)) or len(velocity) != 3
            or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in velocity)):
        raise ValueError("invalid moving-box velocity")
    if publisher is None or not publisher.has_connections():
        raise RuntimeError("moving-box velocity controller is not connected")
    message = twist_type()
    message.linear.x, message.linear.y, message.linear.z = (float(value) for value in velocity)
    publisher.publish(message)


def _dynamic_yaw(orientation: Any) -> float:
    x, y, z, w = (float(getattr(orientation, name)) for name in ("x", "y", "z", "w"))
    if not all(math.isfinite(value) for value in (x, y, z, w)):
        raise ValueError("non-finite obstacle orientation")
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        raise ValueError("invalid obstacle orientation")
    x, y, z, w = (value / norm for value in (x, y, z, w))
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def box_clearance(*, robot_x: float, robot_y: float, robot_radius: float,
                  box_x: float, box_y: float, box_yaw: float,
                  box_size_x: float, box_size_y: float) -> float:
    """Return the nonnegative footprint-to-box distance in metres."""
    values = (robot_x, robot_y, robot_radius, box_x, box_y, box_yaw, box_size_x, box_size_y)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("non-finite dynamic geometry")
    if robot_radius <= 0 or box_size_x <= 0 or box_size_y <= 0:
        raise ValueError("invalid dynamic footprint dimensions")
    dx, dy = robot_x - box_x, robot_y - box_y
    c, s = math.cos(box_yaw), math.sin(box_yaw)
    local_x, local_y = c * dx + s * dy, -s * dx + c * dy
    gap_x = max(abs(local_x) - box_size_x / 2, 0.0)
    gap_y = max(abs(local_y) - box_size_y / 2, 0.0)
    return max(0.0, math.hypot(gap_x, gap_y) - robot_radius)


def validate_dynamic_scene(record: dict[str, Any], entry: dict[str, Any], world_path: Path) -> dict[str, Any]:
    """Bind the requested motion to its certified world and motion evidence."""
    motion = record.get("dynamic_motion")
    if not isinstance(motion, dict) or entry.get("status") != "GAZEBO_CERTIFIED":
        raise ValueError("dynamic scene or certified materialization is missing")
    if (entry.get("scenario_instance_id") != record.get("scenario_instance_id")
            or entry.get("configuration_hash") != record.get("configuration_hash")):
        raise ValueError("dynamic scene materialization identity mismatch")
    manifest_path = Path(str(entry.get("manifest_path", "")))
    manifest = json.loads(manifest_path.read_text())
    world = world_path.expanduser().resolve()
    world_hash = hashlib.sha256(world.read_bytes()).hexdigest()
    if (world != Path(manifest["generated_world_path"]).resolve()
            or world_hash != entry.get("generated_world_sha256")
            or world_hash != manifest.get("generated_world_sha256")
            or manifest.get("status") != "GAZEBO_CERTIFIED"
            or manifest.get("dynamic_motion") != motion):
        raise ValueError("dynamic world, hash, or motion contract mismatch")
    evidence_path = Path(str(record.get("dynamic_motion_evidence_path", "")))
    if not evidence_path.is_file() or hashlib.sha256(evidence_path.read_bytes()).hexdigest() != record.get("dynamic_motion_evidence_sha256"):
        raise ValueError("dynamic motion evidence file or hash is invalid")
    evidence = json.loads(evidence_path.read_text())
    if (evidence.get("status") != "PASS_REAL"
            or evidence.get("execution_mode") != "ISOLATED_NO_COLLECTION_NO_TRAINING"
            or evidence.get("scenario_instance_id") != record.get("scenario_instance_id")
            or evidence.get("configuration_hash") != record.get("configuration_hash")
            or evidence.get("world_sha256") != world_hash
            or evidence.get("commanded_velocity_world_mps") != motion.get("velocity_world_mps")
            or not math.isclose(float(evidence.get("observed_speed_mps", -1)), float(motion.get("speed_mps", -2)), abs_tol=.01)
            or not evidence.get("robot_base_contact_pair") or not evidence.get("depth_frame_width_height_bytes")):
        raise ValueError("dynamic motion evidence does not match the scene")
    sdf_world = ET.parse(world).getroot().find("world")
    if sdf_world is None:
        raise ValueError("dynamic SDF has no world")
    model = next((item for item in sdf_world.findall("model") if item.get("name") == motion.get("obstacle_id")), None)
    if model is None or model.findtext("static", "false").strip().lower() != "false":
        raise ValueError("moving obstacle is missing or static")
    controllers = [item for item in model.findall("plugin")
                   if item.get("name") == "gz::sim::systems::VelocityControl"]
    if len(controllers) != 1 or controllers[0].findtext("link_name") != "geometry":
        raise ValueError("moving obstacle velocity controller is missing")
    try:
        initial_velocity = [float(value) for value in controllers[0].findtext("initial_linear", "").split()]
    except ValueError as exc:
        raise ValueError("moving obstacle initial velocity is invalid") from exc
    if len(initial_velocity) != 3 or any(abs(value) > 1e-12 for value in initial_velocity):
        raise ValueError("moving obstacle must remain stationary through readiness")
    return motion


class DynamicPoseBuffer:
    """Retain source-stamped poses and match only earlier, nearby samples."""

    def __init__(self, *, robot_name: str, obstacle_name: str, robot_radius_m: float,
                 box_size_x_m: float, box_size_y_m: float, tolerance_s: float = 0.15,
                 maximum_entries: int = 512) -> None:
        if not robot_name or not obstacle_name or maximum_entries < 1:
            raise ValueError("dynamic pose identities and buffer size are required")
        if not math.isfinite(tolerance_s) or tolerance_s <= 0:
            raise ValueError("dynamic pose tolerance must be positive")
        self.robot_name, self.obstacle_name = robot_name, obstacle_name
        self.robot_radius_m = float(robot_radius_m)
        self.box_size_x_m, self.box_size_y_m = float(box_size_x_m), float(box_size_y_m)
        self.tolerance_ns = int(tolerance_s * 1e9)
        self._poses: deque[dict[str, Any]] = deque(maxlen=maximum_entries)
        self._minimum_stamp_ns = 0
        self._lock = threading.Lock()

    def reset(self, minimum_stamp_ns: int = 0, *, preserve_newer: bool = False) -> None:
        with self._lock:
            self._minimum_stamp_ns = int(minimum_stamp_ns)
            retained = ([sample for sample in self._poses
                         if sample["source_stamp_ns"] > self._minimum_stamp_ns]
                        if preserve_newer else [])
            self._poses.clear()
            self._poses.extend(retained)

    def add(self, message: Any) -> dict[str, Any] | None:
        stamp = int(message.header.stamp.sec) * 1_000_000_000 + int(message.header.stamp.nsec)
        if stamp <= 0:
            return None
        robot = next((pose for pose in message.pose if pose.name == self.robot_name), None)
        obstacle = next((pose for pose in message.pose if pose.name == self.obstacle_name), None)
        if robot is None or obstacle is None:
            return None
        rx, ry = float(robot.position.x), float(robot.position.y)
        bx, by = float(obstacle.position.x), float(obstacle.position.y)
        yaw = _dynamic_yaw(obstacle.orientation)
        clearance = box_clearance(robot_x=rx, robot_y=ry, robot_radius=self.robot_radius_m,
                                  box_x=bx, box_y=by, box_yaw=yaw,
                                  box_size_x=self.box_size_x_m, box_size_y=self.box_size_y_m)
        sample = {"source_stamp_ns": stamp, "robot_xy_m": [rx, ry],
                  "obstacle_xy_m": [bx, by], "obstacle_yaw_rad": yaw,
                  "footprint_clearance_m": clearance}
        with self._lock:
            if stamp <= self._minimum_stamp_ns or (self._poses and stamp <= self._poses[-1]["source_stamp_ns"]):
                return None
            self._poses.append(sample)
        return sample

    def match(self, observation_stamp_ns: int) -> dict[str, Any] | None:
        with self._lock:
            eligible = [sample for sample in self._poses
                        if 0 <= int(observation_stamp_ns) - sample["source_stamp_ns"] <= self.tolerance_ns]
            if not eligible:
                return None
            return dict(eligible[-1])


def validate_transition_evidence(evidence: Any, observation_t_stamp_ns: int,
                                 observation_tp1_stamp_ns: int) -> None:
    """Reject missing, future, stale, or mismatched dynamic pose evidence."""
    if not isinstance(evidence, dict) or evidence.get("schema_version") != "dynamic-obstacle-transition-evidence-1.0":
        raise ValueError("missing or unsupported dynamic obstacle evidence")
    if not isinstance(evidence.get("obstacle_id"), str) or not evidence["obstacle_id"]:
        raise ValueError("dynamic obstacle identity is missing")
    stamps = (int(observation_t_stamp_ns), int(observation_tp1_stamp_ns))
    if stamps[0] <= 0 or stamps[1] <= stamps[0]:
        raise ValueError("invalid transition observation timestamps")
    if (evidence.get("observation_t_source_stamp_ns"), evidence.get("observation_tp1_source_stamp_ns")) != stamps:
        raise ValueError("dynamic evidence observation timestamps do not match the transition")
    radius = float(evidence.get("robot_radius_m", 0.0))
    dimensions = evidence.get("box_size_xy_m")
    if not isinstance(dimensions, list) or len(dimensions) != 2:
        raise ValueError("dynamic box dimensions are missing")
    for name, stamp in (("pose_t", stamps[0]), ("pose_tp1", stamps[1])):
        sample = evidence.get(name)
        if not isinstance(sample, dict):
            raise ValueError(f"{name} is missing")
        source_stamp = sample.get("source_stamp_ns")
        if not isinstance(source_stamp, int) or not 0 <= stamp - source_stamp <= 150_000_000:
            raise ValueError(f"{name} is future-dated or stale")
        robot, obstacle = sample.get("robot_xy_m"), sample.get("obstacle_xy_m")
        if not isinstance(robot, list) or len(robot) != 2 or not isinstance(obstacle, list) or len(obstacle) != 2:
            raise ValueError(f"{name} lacks source positions")
        clearance = box_clearance(robot_x=float(robot[0]), robot_y=float(robot[1]), robot_radius=radius,
                                  box_x=float(obstacle[0]), box_y=float(obstacle[1]),
                                  box_yaw=float(sample["obstacle_yaw_rad"]),
                                  box_size_x=float(dimensions[0]), box_size_y=float(dimensions[1]))
        if not math.isclose(clearance, float(sample["footprint_clearance_m"]), rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"{name} clearance does not match its source geometry")


if __name__ == "dynamic_obstacle_evidence":
    from core.gazebo_interface import (
        publish_dynamic_velocity, box_clearance, validate_dynamic_scene,
        DynamicPoseBuffer, validate_transition_evidence,
    )


def circle_intersects_oriented_box(
    *,
    circle_x: float,
    circle_y: float,
    circle_radius: float,
    box_x: float,
    box_y: float,
    box_yaw: float,
    box_size_x: float,
    box_size_y: float,
) -> bool:
    """Exact 2-D circle versus oriented rectangle intersection test."""
    dx = circle_x - box_x
    dy = circle_y - box_y
    c = math.cos(-box_yaw)
    s = math.sin(-box_yaw)
    local_x = c * dx - s * dy
    local_y = s * dx + c * dy

    half_x = box_size_x * 0.5
    half_y = box_size_y * 0.5
    closest_x = max(-half_x, min(half_x, local_x))
    closest_y = max(-half_y, min(half_y, local_y))
    err_x = local_x - closest_x
    err_y = local_y - closest_y
    return err_x * err_x + err_y * err_y <= circle_radius * circle_radius


def contact_collision_reason(
    collision_pairs: Iterable[tuple[str, str]], *, robot_base_collision: str
) -> Optional[str]:
    """Return deterministic evidence when the robot base is in a contact pair."""
    others: set[str] = set()
    for first, second in collision_pairs:
        if first == robot_base_collision and second:
            others.add(second)
        elif second == robot_base_collision and first:
            others.add(first)
    if not others:
        return None
    return "contact:" + ",".join(sorted(others))


def contact_matches_collision_geometry(
    contact_reason: str, geometry_reason: str | None
) -> bool:
    """Reject delayed Gazebo contact pairs that do not match current poses."""
    if geometry_reason is None:
        return False
    if geometry_reason.startswith("boundary:"):
        return True
    if not geometry_reason.startswith("obstacle:") or not contact_reason.startswith("contact:"):
        return False
    obstacle = geometry_reason.removeprefix("obstacle:")
    return any(
        name.startswith(obstacle + "::")
        for name in contact_reason.removeprefix("contact:").split(",")
    )
