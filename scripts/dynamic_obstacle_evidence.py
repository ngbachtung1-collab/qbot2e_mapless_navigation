"""Time-aligned Gazebo evidence for one moving box and one robot.

The clearance is geometric evidence only.  The approved laser-based reward
and Gazebo contact sensor remain the reward and terminal authorities.
"""

from __future__ import annotations

from collections import deque
import hashlib
import json
import math
from pathlib import Path
import threading
from typing import Any
import xml.etree.ElementTree as ET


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


def _yaw(orientation: Any) -> float:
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
        yaw = _yaw(obstacle.orientation)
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
