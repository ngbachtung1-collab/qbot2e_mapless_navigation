#!/usr/bin/env python3
"""Publish authoritative results for accepted expert ticks.

Robot control remains with Gazebo Teleop.  An explicitly declared dynamic
scene may additionally command its own obstacle after the first accepted tick.
"""

from __future__ import annotations

import math
import json
import os
import site
import threading
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy, qos_profile_sensor_data)
from ros_gz_interfaces.msg import Contacts
from std_msgs.msg import String
from sensor_msgs.msg import LaserScan
from laser_distance import LaserBuffer

from qbot2e_sim.msg import QbotObservation
from expert_tick_contract import EXPERT_TICK_TOPIC, parse_accepted_tick
from sim09_expert_tick_authority import (
    Sim09ExpertAuthorityConfig, Sim09ExpertTickAuthority, SuccessorEvidence,
    SuccessorEvidenceBuffer,
)
from core.reward import RewardConfig
from tld3_training_core import (circle_intersects_oriented_box,
                                contact_collision_reason)
from core.scenario_manager import load_s8_runtime_scenario
from dynamic_obstacle_evidence import DynamicPoseBuffer, publish_dynamic_velocity, validate_dynamic_scene


def boundary_collision_reason(
        x: float, y: float, robot_radius_m: float,
        world_half_extent_m: float = 2.5) -> str | None:
    """Return the Sim09 boundary reason when the circular footprint reaches a wall."""
    if x + robot_radius_m >= world_half_extent_m:
        return "boundary:east"
    if x - robot_radius_m <= -world_half_extent_m:
        return "boundary:west"
    if y + robot_radius_m >= world_half_extent_m:
        return "boundary:north"
    if y - robot_radius_m <= -world_half_extent_m:
        return "boundary:south"
    return None

if os.path.isdir("/usr/lib/python3/dist-packages"):
    site.addsitedir("/usr/lib/python3/dist-packages")
try:
    from gz.transport import Node as GazeboTransportNode
except ModuleNotFoundError:
    from gz.transport13 import Node as GazeboTransportNode
try:
    from gz.msgs.pose_v_pb2 import Pose_V as GazeboPoseVector
    from gz.msgs.twist_pb2 import Twist as GazeboTwist
except ModuleNotFoundError:
    from gz.msgs10.pose_v_pb2 import Pose_V as GazeboPoseVector
    from gz.msgs10.twist_pb2 import Twist as GazeboTwist


class Sim09ExpertStepAuthorityNode(Node):
    def __init__(self) -> None:
        super().__init__("qbot2e_sim09_expert_step_authority")
        for name, default in (
            ("record_enabled", False), ("accepted_tick_topic", EXPERT_TICK_TOPIC),
            ("result_topic", "/qbot2e/expert_step_results"),
            ("safety_event_topic", "/qbot2e/expert_safety_events"),
            ("episode_event_topic", "/qbot2e/expert_episode_events"),
            ("contact_topic", "/qbot2e/contacts"), ("observation_topic", "/qbot2e/observation"),
            ("robot_entity_name", "qbot2e"), ("static_scene_verified", False),
            ("dynamic_scene_enabled", False), ("artifact_root", ""),
            ("scenario_manifest", ""), ("materialization_index", ""),
            ("scenario_instance_id", ""), ("world_path", ""),
            ("gazebo_pose_topic", "/world/lab/dynamic_pose/info"),
            ("robot_radius_m", 0.175),
            ("world_half_extent_m", 2.5),
            ("goal_threshold_m", 0.15), ("maximum_episode_steps", 300),
            ("reward_goal", 30.0), ("reward_collision", -20.0),
            ("reward_progress_gain", 15.0), ("reward_mode", "sim09_threshold_laser_v2"),
            ("reward_scan_topic", "/qbot2e/reward_scan"), ("reward_scan_tolerance_s", 0.15),
            ("laser_critical_distance_m", 0.30), ("laser_safe_distance_m", 0.80),
            ("laser_maximum_penalty", 1.0),
            ("reward_timeout", 0.0), ("dynamic_clearance_gain", 0.0),
            ("dynamic_influence_distance_m", 1.20),
            ("step_penalty", 0.0), ("reward_scale", 1.0),
            ("depth_near_range_m", 0.15), ("depth_far_range_m", 6.0),
            ("static_collision_distance_m", 0.15), ("static_safe_distance_m", 0.85),
            ("static_proximity_max_penalty", 0.0),
            # Gazebo's pose and observation transports are independent.  A
            # short deferred evaluation lets the authoritative pose callback
            # latch a boundary contact before the successor is finalized.
            ("successor_evaluation_delay_s", 0.05),
            ("successor_evidence_timeout_s", 1.0),
        ):
            self.declare_parameter(name, default)
        if not bool(self.get_parameter("record_enabled").value):
            raise RuntimeError("expert step authority is inert unless record_enabled=true")
        self._dynamic_enabled = bool(self.get_parameter("dynamic_scene_enabled").value)
        if not bool(self.get_parameter("static_scene_verified").value) and not self._dynamic_enabled:
            raise ValueError("authority requires a verified static scene or an explicitly enabled dynamic scene")
        if self._dynamic_enabled and bool(self.get_parameter("static_scene_verified").value):
            raise ValueError("a moving scene must not be declared static")
        reward = RewardConfig(
            reward_mode=str(self.get_parameter("reward_mode").value),
            goal_reward=float(self.get_parameter("reward_goal").value),
            collision_reward=float(self.get_parameter("reward_collision").value),
            progress_gain=float(self.get_parameter("reward_progress_gain").value),
            timeout_reward=float(self.get_parameter("reward_timeout").value),
            laser_critical_distance_m=float(self.get_parameter("laser_critical_distance_m").value),
            laser_safe_distance_m=float(self.get_parameter("laser_safe_distance_m").value),
            laser_maximum_penalty=float(self.get_parameter("laser_maximum_penalty").value),
            dynamic_clearance_gain=float(self.get_parameter("dynamic_clearance_gain").value),
            dynamic_influence_distance_m=float(self.get_parameter("dynamic_influence_distance_m").value),
        )
        reward.validate()
        self._authority = Sim09ExpertTickAuthority(Sim09ExpertAuthorityConfig(
            goal_threshold_m=float(self.get_parameter("goal_threshold_m").value),
            maximum_episode_steps=int(self.get_parameter("maximum_episode_steps").value),
            reward_config=reward, step_penalty=float(self.get_parameter("step_penalty").value),
            reward_scale=float(self.get_parameter("reward_scale").value),
            depth_near_range_m=float(self.get_parameter("depth_near_range_m").value),
            depth_far_range_m=float(self.get_parameter("depth_far_range_m").value),
            static_collision_distance_m=float(self.get_parameter("static_collision_distance_m").value),
            static_safe_distance_m=float(self.get_parameter("static_safe_distance_m").value),
            static_proximity_max_penalty=float(self.get_parameter("static_proximity_max_penalty").value),
        ))
        self._base_collision = f"{self.get_parameter('robot_entity_name').value}::base_link::base_collision"
        self._robot_entity_name = str(self.get_parameter("robot_entity_name").value)
        self._robot_radius_m = float(self.get_parameter("robot_radius_m").value)
        self._world_half_extent_m = float(self.get_parameter("world_half_extent_m").value)
        manifest = str(self.get_parameter("scenario_manifest").value).strip()
        index = str(self.get_parameter("materialization_index").value).strip()
        scenario_id = str(self.get_parameter("scenario_instance_id").value).strip()
        world = str(self.get_parameter("world_path").value).strip()
        if self._robot_radius_m <= 0.0 or not all((manifest, index, scenario_id, world)):
            raise ValueError("authority requires certified geometry and a positive robot radius")
        self._scenario = load_s8_runtime_scenario(
            manifest_path=Path(manifest), materialization_index_path=Path(index),
            scenario_instance_id=scenario_id, expected_world_path=Path(world),
            require_train_pool=False, require_contact_system=True).spec
        rows = [json.loads(line) for line in Path(manifest).read_text().splitlines() if line.strip()]
        matches = [row for row in rows if row.get("scenario_instance_id") == scenario_id]
        if len(matches) != 1:
            raise ValueError("authority requires one matching scenario record")
        motion = matches[0].get("dynamic_motion")
        if self._dynamic_enabled != isinstance(motion, dict):
            raise ValueError("dynamic scene flag does not match the scenario record")
        self._dynamic_pose_buffer = None
        self._dynamic_motion = None
        self._dynamic_publisher = None
        self._dynamic_started = False
        self._dynamic_trace_fault = None
        self._dynamic_trace_lock = threading.Lock()
        self._dynamic_trace_path = None
        if self._dynamic_enabled:
            index_data = json.loads(Path(index).read_text())
            entries = [entry for entry in index_data.get("entries", [])
                       if entry.get("scenario_instance_id") == scenario_id]
            if len(entries) != 1:
                raise ValueError("dynamic scene requires one materialization index entry")
            motion = validate_dynamic_scene(matches[0], entries[0], Path(world))
            if reward.reward_mode not in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"} or reward.dynamic_clearance_gain != 0.0:
                raise ValueError("dynamic preview collection requires the approved laser reward without an added term")
            if (motion.get("schema_version") != "expert-dynamic-box-motion-1.0"
                    or motion.get("trigger") != "FIRST_ACCEPTED_EXPERT_TICK"
                    or motion.get("motion_end") != "EPISODE_END"):
                raise ValueError("unsupported dynamic motion contract")
            name = str(motion.get("obstacle_id", ""))
            obstacles = [obstacle for obstacle in self._scenario.obstacles if obstacle.name == name]
            velocity = motion.get("velocity_world_mps")
            if (len(obstacles) != 1 or len(obstacles[0].footprint) != 1
                    or not isinstance(velocity, list) or len(velocity) != 3
                    or not all(isinstance(value, (int, float)) and math.isfinite(float(value)) for value in velocity)
                    or not math.isclose(math.hypot(float(velocity[0]), float(velocity[1])),
                                        float(motion.get("speed_mps", -1)), abs_tol=1e-9)
                    or abs(float(velocity[2])) > 1e-12):
                raise ValueError("invalid dynamic box geometry or velocity")
            box = obstacles[0].footprint[0]
            if abs(box.x) > 1e-12 or abs(box.y) > 1e-12 or abs(box.yaw) > 1e-12:
                raise ValueError("dynamic clearance requires a centred single box")
            self._dynamic_motion = motion
            self._dynamic_pose_buffer = DynamicPoseBuffer(
                robot_name=self._robot_entity_name, obstacle_name=name,
                robot_radius_m=self._robot_radius_m, box_size_x_m=box.size_x,
                box_size_y_m=box.size_y)
            root = str(self.get_parameter("artifact_root").value).strip()
            if not root:
                raise ValueError("dynamic scenes require an artifact root for source pose evidence")
            directory = Path(root).expanduser().resolve() / "collection"
            directory.mkdir(parents=True, exist_ok=True)
            self._dynamic_trace_path = directory / "dynamic_obstacle_trace.jsonl"
            if self._dynamic_trace_path.exists():
                raise ValueError("dynamic obstacle trace already exists")
        self._gazebo_robot_xy: tuple[float, float] | None = None
        self._collision_since_last_observation = False
        self._evaluation_timer = None
        self._evaluation_scheduled = False
        self._pending_started_ns: int | None = None
        self._integrity_failure_published = False
        # Observations are global ROS traffic.  They have no collection
        # meaning until the retained, identity-bound lifecycle event opens an
        # expert episode.  In particular, do not retain frames produced while
        # Gazebo is still resetting or by a just-terminated session.
        self._active_episode: dict[str, object] | None = None
        # Topic deliveries are only ordered within a topic. Keep enough source
        # observations to recover the true first successor if it arrives just
        # before the accepted-tick message reaches this node.
        self._successors = SuccessorEvidenceBuffer()
        self._laser_buffer = LaserBuffer(float(self.get_parameter("reward_scan_tolerance_s").value))
        self.create_subscription(LaserScan, str(self.get_parameter("reward_scan_topic").value), self._on_reward_scan, qos_profile_sensor_data)
        # A recorder must receive the one authoritative successor result that
        # closes each accepted action.  Retain it until its recorder endpoint
        # is matched; a volatile publication can otherwise be lost during
        # launch discovery and leaves the action correctly (but indefinitely)
        # pending.
        result_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._publisher = self.create_publisher(
            String, str(self.get_parameter("result_topic").value), result_qos)
        # Physical base contact is a safety fact, not something that should
        # wait for the recorder's next successor observation before stopping
        # the active controller.  The result still closes through the normal
        # source-stamped successor path below, preserving transition lineage.
        self._safety_publisher = self.create_publisher(
            String, str(self.get_parameter("safety_event_topic").value), result_qos)
        # Match the retained/reliable recorder handoff.  Without this, the
        # first accepted tick can be lost during startup endpoint discovery,
        # leaving an otherwise valid action unable to receive a terminal
        # successor result.
        accepted_tick_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            String, str(self.get_parameter("accepted_tick_topic").value),
            self._on_tick, accepted_tick_qos)
        self.create_subscription(QbotObservation, str(self.get_parameter("observation_topic").value),
                                 self._on_observation, qos_profile_sensor_data)
        self.create_subscription(Contacts, str(self.get_parameter("contact_topic").value),
                                 self._on_contacts, qos_profile_sensor_data)
        self._gazebo_transport_node = GazeboTransportNode()
        if self._dynamic_enabled:
            self._dynamic_publisher = self._gazebo_transport_node.advertise(
                f"/model/{self._dynamic_motion['obstacle_id']}/cmd_vel", GazeboTwist)
            if not self._dynamic_publisher.valid():
                raise RuntimeError("unable to advertise dynamic obstacle command")
        if self._gazebo_transport_node.subscribe(
                GazeboPoseVector, str(self.get_parameter("gazebo_pose_topic").value),
                self._on_gazebo_pose) is False:
            raise RuntimeError("unable to subscribe to authoritative Gazebo pose topic")
        episode_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(String, str(self.get_parameter("episode_event_topic").value),
                                 self._on_episode_event, episode_qos)

    def _on_episode_event(self, message: String) -> None:
        try:
            event = json.loads(message.data)
            if event.get("event") == "EPISODE_START":
                if self._active_episode is not None:
                    raise RuntimeError("received EPISODE_START while an expert episode remains active")
                if self._dynamic_enabled and event.get("scenario_instance_id") != self.get_parameter("scenario_instance_id").value:
                    raise ValueError("dynamic episode identity differs from the selected scene")
                self._authority.reset_episode()
                self._collision_since_last_observation = False
                self._contact_safety_event_published = False
                self._successors.reset()
                self._laser_buffer.reset(minimum_stamp_ns=int(event["minimum_observation_source_stamp_ns"]))
                self._pending_started_ns = None
                self._integrity_failure_published = False
                self._cancel_scheduled_evaluation()
                self._active_episode = dict(event)
                if self._dynamic_enabled:
                    self._dynamic_started = False
                    self._dynamic_pose_buffer.reset(
                        minimum_stamp_ns=int(event["minimum_observation_source_stamp_ns"]),
                        preserve_newer=True)
                    self._append_dynamic_trace({"kind": "EPISODE_START"})
                self.get_logger().info(
                    "authority armed for run_id=%s episode_id=%s" % (
                        event.get("run_id"), event.get("episode_id")))
            elif event.get("event") == "EPISODE_END":
                if self._dynamic_enabled and self._active_episode is not None:
                    if (event.get("run_id"), event.get("episode_id")) != (
                            self._active_episode.get("run_id"), self._active_episode.get("episode_id")):
                        raise ValueError("dynamic episode end identity mismatch")
                    self._command_dynamic_obstacle([0.0, 0.0, 0.0], "MOTION_STOPPED")
                # The lifecycle only emits this after a terminal closed tick.
                # Clearing here prevents global topic traffic from becoming
                # successor evidence for a later session.
                self._authority.reset_episode()
                self._collision_since_last_observation = False
                self._contact_safety_event_published = False
                self._successors.reset()
                self._laser_buffer.reset()
                self._pending_started_ns = None
                self._cancel_scheduled_evaluation()
                self._active_episode = None
        except Exception as exc:
            if self._dynamic_enabled:
                self._dynamic_failure(f"LIFECYCLE:{type(exc).__name__}:{exc}")
            self.get_logger().error(f"rejected expert lifecycle reset: {type(exc).__name__}:{exc}")

    def _append_dynamic_trace(self, payload: dict) -> None:
        if self._dynamic_trace_path is None or self._active_episode is None:
            raise RuntimeError("dynamic trace is not bound to an active episode")
        row = {"schema_version": "dynamic-obstacle-source-trace-1.0",
               "run_id": self._active_episode.get("run_id"),
               "episode_id": self._active_episode.get("episode_id"),
               "scenario_instance_id": self._active_episode.get("scenario_instance_id"),
               "source_epoch_id": self._active_episode.get("source_epoch_id"),
               "receipt_monotonic_ns": time.monotonic_ns(), **payload}
        with self._dynamic_trace_lock:
            with self._dynamic_trace_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
                handle.flush()

    def _dynamic_failure(self, reason: str) -> None:
        self._dynamic_trace_fault = reason
        if self._active_episode is None or self._integrity_failure_published:
            return
        event = String()
        event.data = json.dumps({"event": "SENSOR_SYNC_FAILURE", "terminal_reason": "ERROR",
                                 "run_id": self._active_episode.get("run_id"),
                                 "episode_id": self._active_episode.get("episode_id"),
                                 "reason": f"DYNAMIC_SCENE_FAILURE:{reason}"}, sort_keys=True)
        self._safety_publisher.publish(event)
        self._integrity_failure_published = True
        self.get_logger().error("dynamic scene integrity failure: %s" % reason)

    def _command_dynamic_obstacle(self, velocity: list, event: str, tick: dict | None = None) -> None:
        publish_dynamic_velocity(self._dynamic_publisher, GazeboTwist, velocity)
        details = {"kind": event, "velocity_world_mps": [float(value) for value in velocity]}
        if tick is not None:
            details.update({"step_id": tick["step_id"],
                            "observation_source_stamp_ns": tick["observation_source_stamp_ns"]})
        self._append_dynamic_trace(details)

    def _on_tick(self, message: String) -> None:
        try:
            if self._active_episode is None:
                self.get_logger().warning("dropping accepted tick without an active expert episode")
                return
            # ROS orders messages only within one topic.  An observation whose
            # source timestamp is later can therefore reach this node before
            # the accepted-tick message that authorizes its action.  It is not
            # a causal successor of that newly armed physical action.  More
            # importantly, evaluating it here can publish a result before the
            # recorder has registered the action's successor slot.  Start a
            # fresh successor window at accepted-tick receipt instead.
            self._successors.reset()
            tick = parse_accepted_tick(message.data)
            if self._dynamic_enabled:
                if self._dynamic_trace_fault is not None:
                    raise RuntimeError(f"dynamic trace unavailable: {self._dynamic_trace_fault}")
                if (tick.get("run_id"), tick.get("episode_id"), tick.get("scenario_instance_id")) != (
                        self._active_episode.get("run_id"), self._active_episode.get("episode_id"),
                        self._active_episode.get("scenario_instance_id")):
                    raise ValueError("dynamic accepted-tick identity mismatch")
            self._authority.accept_tick(tick)
            if self._dynamic_enabled and not self._dynamic_started:
                self._command_dynamic_obstacle(self._dynamic_motion["velocity_world_mps"], "MOTION_STARTED", tick)
                self._dynamic_started = True
            self._pending_started_ns = time.monotonic_ns()
            self._schedule_successor_evaluation()
            self.get_logger().info(
                "authority accepted tick; awaiting first successor observation")
        except Exception as exc:
            if self._dynamic_enabled:
                self._dynamic_failure(f"ACCEPTED_TICK:{type(exc).__name__}:{exc}")
            self.get_logger().error(f"rejected accepted-tick evidence: {type(exc).__name__}:{exc}")

    def _on_contacts(self, message: Contacts) -> None:
        if not message.contacts:
            return
        pairs = ((item.collision1.name, item.collision2.name) for item in message.contacts)
        reason = contact_collision_reason(pairs, robot_base_collision=self._base_collision)
        if reason is None:
            return
        self._collision_since_last_observation = True
        self._publish_safety_collision(reason, event_name="BASE_CONTACT_COLLISION")

    def _publish_safety_collision(self, reason: str, *, event_name: str) -> None:
        if self._active_episode is None or self._contact_safety_event_published:
            return
        event = String()
        event.data = json.dumps({
            "event": event_name,
            "run_id": self._active_episode.get("run_id"),
            "episode_id": self._active_episode.get("episode_id"),
            "terminal_reason": "COLLISION",
            "collision_reason": reason,
            "contact_reason": reason if event_name == "BASE_CONTACT_COLLISION" else None,
        }, sort_keys=True, separators=(",", ":"))
        self._safety_publisher.publish(event)
        self._contact_safety_event_published = True
        self.get_logger().warning("published immediate collision safety event: %s" % reason)

    def _on_gazebo_pose(self, message: GazeboPoseVector) -> None:
        if self._dynamic_enabled:
            try:
                sample = self._dynamic_pose_buffer.add(message)
                if sample is not None and self._active_episode is not None:
                    self._append_dynamic_trace({"kind": "POSE", **sample})
            except Exception as exc:
                self._dynamic_failure(f"POSE_TRACE:{type(exc).__name__}:{exc}")
        pose = next((item for item in message.pose if item.name == self._robot_entity_name), None)
        if pose is None:
            return
        xy = (float(pose.position.x), float(pose.position.y))
        if all(math.isfinite(value) for value in xy):
            self._gazebo_robot_xy = xy
            reason = boundary_collision_reason(
                xy[0], xy[1], self._robot_radius_m, self._world_half_extent_m)
            event_name = "BOUNDARY_COLLISION"
            if reason is None:
                reason = self._geometry_collision_reason()
                event_name = "GEOMETRY_COLLISION"
            if reason is not None:
                if self._authority.config.reward_config.reward_mode in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"}:
                    return  # Geometric overlap alone is not a Gazebo contact event.
                self._collision_since_last_observation = True
                # This callback remains live after a key-up.  It is therefore
                # the safety authority for a robot that coasts into a wall or
                # an obstacle after expert recording has stopped initiating
                # new actions.
                self._publish_safety_collision(reason, event_name=event_name)

    def _geometry_collision_reason(self) -> str | None:
        """Return exact certified 2-D obstacle overlap from the live robot pose."""
        if self._gazebo_robot_xy is None:
            return None
        robot_x, robot_y = self._gazebo_robot_xy
        for obstacle in self._scenario.obstacles:
            c, s = math.cos(obstacle.yaw), math.sin(obstacle.yaw)
            for box in obstacle.footprint:
                if circle_intersects_oriented_box(
                    circle_x=robot_x, circle_y=robot_y, circle_radius=self._robot_radius_m,
                    box_x=obstacle.x + c * box.x - s * box.y,
                    box_y=obstacle.y + s * box.x + c * box.y,
                    box_yaw=obstacle.yaw + box.yaw,
                    box_size_x=box.size_x, box_size_y=box.size_y):
                    return f"geometry:{obstacle.name}"
        return None

    def _geometry_collision(self) -> bool:
        """Compatibility bool used when successor evidence is buffered."""
        return self._geometry_collision_reason() is not None

    def _on_reward_scan(self, message: LaserScan) -> None:
        if self._active_episode is not None:
            self._laser_buffer.add(message)
            if self._authority.has_pending_tick:
                self._schedule_successor_evaluation()

    def _on_observation(self, message: QbotObservation) -> None:
        try:
            if self._active_episode is None:
                return
            stamp = int(message.header.stamp.sec) * 1_000_000_000 + int(message.header.stamp.nanosec)
            goal = float(message.goal_distance_m)
            nearest = float(min(message.depth_sectors))
            if not math.isfinite(goal) or not math.isfinite(nearest):
                raise ValueError("non-finite Sim09 reward input")
            accepted = self._successors.add(SuccessorEvidence(
                observation_source_stamp_ns=stamp, goal_distance_m=goal,
                nearest_depth_normalized=nearest,
                collision=(self._collision_since_last_observation or
                           (self._authority.config.reward_config.reward_mode not in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"} and self._geometry_collision())),
            ))
            self._schedule_successor_evaluation()
        except Exception as exc:
            self.get_logger().error(f"failed authoritative expert result: {type(exc).__name__}:{exc}")

    def _cancel_scheduled_evaluation(self) -> None:
        if self._evaluation_timer is not None:
            self.destroy_timer(self._evaluation_timer)
            self._evaluation_timer = None
        self._evaluation_scheduled = False

    def _schedule_successor_evaluation(self) -> None:
        if self._evaluation_scheduled:
            return
        self._evaluation_scheduled = True
        delay = max(0.0, float(self.get_parameter("successor_evaluation_delay_s").value))
        self._evaluation_timer = self.create_timer(delay, self._run_scheduled_evaluation)

    def _run_scheduled_evaluation(self) -> None:
        self._cancel_scheduled_evaluation()
        self._evaluate_buffered_successor()

    def _wait_for_successor_evidence(self) -> None:
        timeout = float(self.get_parameter("successor_evidence_timeout_s").value)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("successor evidence timeout must be positive and finite")
        if self._pending_started_ns is not None and time.monotonic_ns() - self._pending_started_ns >= int(timeout * 1e9):
            if not self._integrity_failure_published and self._active_episode is not None:
                event = String()
                event.data = json.dumps({"event": "SENSOR_SYNC_FAILURE", "terminal_reason": "ERROR",
                    "run_id": self._active_episode.get("run_id"),
                    "episode_id": self._active_episode.get("episode_id"),
                    "reason": ("MISSING_SYNCHRONIZED_SUCCESSOR_LASER_OR_DYNAMIC_POSE"
                               if self._dynamic_enabled else
                               "MISSING_SYNCHRONIZED_SUCCESSOR_OR_LASER")}, sort_keys=True)
                self._safety_publisher.publish(event)
                self._integrity_failure_published = True
                self.get_logger().error("stopping episode: missing synchronized successor or laser scan")
            return
        self._schedule_successor_evaluation()

    def _evaluate_buffered_successor(self) -> None:
        """Publish exactly the first source observation after a pending tick."""
        if not self._authority.has_pending_tick:
            return
        tick = self._authority.pending_tick
        evidence = self._successors.first_strictly_after(
            int(tick["observation_source_stamp_ns"]))
        if evidence is None:
            self._wait_for_successor_evidence()
            return
        laser = self._laser_buffer.match(evidence.observation_source_stamp_ns)
        if self._authority.config.reward_config.reward_mode in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"} and laser is None:
            self._wait_for_successor_evidence()
            return
        dynamic_t = dynamic_tp1 = None
        if self._dynamic_enabled:
            if self._dynamic_trace_fault is not None:
                self._dynamic_failure(self._dynamic_trace_fault)
                return
            dynamic_t = self._dynamic_pose_buffer.match(int(tick["observation_source_stamp_ns"]))
            dynamic_tp1 = self._dynamic_pose_buffer.match(evidence.observation_source_stamp_ns)
            if dynamic_t is None or dynamic_tp1 is None:
                self._wait_for_successor_evidence()
                return
        result = self._authority.evaluate_successor(
            observation_source_stamp_ns=evidence.observation_source_stamp_ns,
            goal_distance_m=evidence.goal_distance_m,
            nearest_depth_normalized=evidence.nearest_depth_normalized,
            nearest_laser_distance_m=laser.minimum_range_m if laser else None,
            laser_stamp_ns=laser.stamp_ns if laser else 0,
            laser_status=laser.status if laser else "invalid",
            previous_dynamic_distance_m=(dynamic_t["footprint_clearance_m"] if dynamic_t else None),
            current_dynamic_distance_m=(dynamic_tp1["footprint_clearance_m"] if dynamic_tp1 else None),
            # Pose/contact callbacks can arrive after the observation was
            # buffered but before this deferred evaluation runs.  Preserve
            # that authoritative latch instead of evaluating stale evidence.
            collision=(evidence.collision or self._collision_since_last_observation))
        if self._dynamic_enabled:
            result["dynamic_obstacle_evidence"] = {
                "schema_version": "dynamic-obstacle-transition-evidence-1.0",
                "obstacle_id": self._dynamic_motion["obstacle_id"],
                "robot_radius_m": self._dynamic_pose_buffer.robot_radius_m,
                "box_size_xy_m": [self._dynamic_pose_buffer.box_size_x_m,
                                  self._dynamic_pose_buffer.box_size_y_m],
                "observation_t_source_stamp_ns": int(tick["observation_source_stamp_ns"]),
                "observation_tp1_source_stamp_ns": evidence.observation_source_stamp_ns,
                "pose_t": dynamic_t, "pose_tp1": dynamic_tp1,
                "matching": "MOST_RECENT_NONFUTURE_GAZEBO_POSE_WITHIN_150MS",
            }
        output = String()
        output.data = json.dumps(result, sort_keys=True, separators=(",", ":"))
        self._publisher.publish(output)
        self._pending_started_ns = None
        # Consume the interval collision latch only after the result has been
        # durably published; a pose event may arrive between observation and
        # this deferred evaluation.
        self._collision_since_last_observation = False
        self.get_logger().info(
            "authority published successor result at source_stamp_ns=%s terminal_reason=%s" % (
                evidence.observation_source_stamp_ns, result["terminal_reason"]))


def main() -> None:
    rclpy.init()
    node = None
    try:
        node = Sim09ExpertStepAuthorityNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
