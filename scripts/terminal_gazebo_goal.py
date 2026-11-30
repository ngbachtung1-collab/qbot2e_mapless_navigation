"""Extract episode-bound goal evidence from Gazebo's world pose stream."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any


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
