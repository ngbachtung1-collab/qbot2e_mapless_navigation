#!/usr/bin/env python3
"""One-request, no-motion ROS/Gazebo readiness certification.

This executable is intentionally not a collector.  It starts no controller,
publishes no velocity, and owns one reset solely to prove the ScenarioReady
inputs for a preselected certified S8 world.
"""

from __future__ import annotations

import json
import hashlib
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import rclpy
from geometry_msgs.msg import Point, Pose2D
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import String

from qbot2e_sim.msg import QbotObservation
from episode_handler_runtime import EpisodeHandler, EpisodeState, ObservationEvidence
from episode_readiness_gate import EpisodeReadinessGate, ObservationSample, OdomSample, ReadinessGateError
from gazebo_scene_pose_verifier import verify_materialized_pose_info
from s8_runtime_scenario import load_s8_runtime_scenario
from scenario_ready_evidence import combine_readiness_evidence
from scenario_handler_runtime import ScenarioReady


def _stamp_ns(message: object) -> int:
    stamp = getattr(getattr(message, "header", None), "stamp", None)
    return int(getattr(stamp, "sec", 0)) * 1_000_000_000 + int(getattr(stamp, "nanosec", 0))


def _yaw(message: Odometry) -> float:
    q = message.pose.pose.orientation
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class HandlerReadinessSmoke(Node):
    def __init__(self) -> None:
        super().__init__("qbot_handler_readiness_smoke")
        for name, default in (
            ("scenario_manifest", ""), ("materialization_index", ""),
            ("scenario_instance_id", ""), ("world_path", ""),
            ("request_id", ""), ("run_id", ""), ("output_path", ""), ("world_name", "lab"),
            ("collection_session_mode", False),
            ("collection_controller_source", "EXPERT"),
            ("scenario_ready_topic", "/qbot2e/scenario_readiness_evidence"),
            ("reset_generation", 1),
            ("clock_epoch_id", "readiness-smoke-reset-1"),
        ):
            self.declare_parameter(name, default)
        self.declare_parameter("setup_timeout_s", 20.0)
        self.declare_parameter("pose_tolerance", 1.0e-6)
        self.declare_parameter("reset_odom_tolerance_m", 0.20)
        self.declare_parameter("reset_yaw_tolerance_rad", 0.25)
        self.declare_parameter("goal_distance_tolerance_m", 0.35)

        self._manifest_path = Path(str(self.get_parameter("scenario_manifest").value)).expanduser().resolve()
        self._index_path = Path(str(self.get_parameter("materialization_index").value)).expanduser().resolve()
        self._scenario_id = str(self.get_parameter("scenario_instance_id").value).strip()
        self._world_path = Path(str(self.get_parameter("world_path").value)).expanduser().resolve()
        self._request_id = str(self.get_parameter("request_id").value).strip()
        self._configured_run_id = str(self.get_parameter("run_id").value).strip()
        self._output = Path(str(self.get_parameter("output_path").value)).expanduser().resolve()
        self._world = str(self.get_parameter("world_name").value).strip()
        self._timeout = float(self.get_parameter("setup_timeout_s").value)
        self._collection_session_mode = bool(
            self.get_parameter("collection_session_mode").value)
        self._collection_controller_source = str(
            self.get_parameter("collection_controller_source").value).strip().upper()
        if self._collection_controller_source not in {"EXPERT", "FREE_EXPLORE"}:
            raise ValueError("collection_controller_source must be EXPERT or FREE_EXPLORE")
        self._scenario_ready_topic = str(
            self.get_parameter("scenario_ready_topic").value).strip()
        if not all((self._scenario_id, self._request_id, str(self.get_parameter("output_path").value).strip(), self._world)):
            raise ValueError("scenario_instance_id, request_id, output_path, and world_name are required")
        if self._timeout <= 0.0:
            raise ValueError("setup_timeout_s must be positive")
        if self._collection_session_mode and not self._scenario_ready_topic:
            raise ValueError("collection session mode requires scenario_ready_topic")
        if self._collection_session_mode and not self._configured_run_id:
            raise ValueError("collection session mode requires run_id")

        self._runtime = load_s8_runtime_scenario(
            manifest_path=self._manifest_path, materialization_index_path=self._index_path,
            scenario_instance_id=self._scenario_id, expected_world_path=self._world_path,
            require_train_pool=False, require_contact_system=True,
        )
        rows = [json.loads(line) for line in self._manifest_path.read_text().splitlines() if line.strip()]
        self._record = next(row for row in rows if row["scenario_instance_id"] == self._scenario_id)
        index = json.loads(self._index_path.read_text())
        entry = next(row for row in index["entries"] if row["scenario_instance_id"] == self._scenario_id)
        self._materialization = json.loads(Path(entry["manifest_path"]).read_text())

        self._generation = int(self.get_parameter("reset_generation").value)
        self._epoch = str(self.get_parameter("clock_epoch_id").value).strip()
        if self._generation < 1 or not self._epoch:
            raise ValueError("reset_generation must be positive and clock_epoch_id must be nonempty")
        self._armed_at = 0
        self._deadline = 0.0
        self._launch_deadline = time.monotonic() + self._timeout
        self._last_reset_error = "Gazebo reset service not yet attempted"
        self._last_scene_query_error = "Gazebo pose stream not yet queried"
        self._goal_sent = False
        self._finished = False
        self._episode: EpisodeHandler | None = None
        self._ready_payload: dict[str, Any] | None = None
        self._ready_observation_stamp_ns = 0
        self._gate = EpisodeReadinessGate(
            odom_tolerance_m=float(self.get_parameter("reset_odom_tolerance_m").value),
            yaw_tolerance_rad=float(self.get_parameter("reset_yaw_tolerance_rad").value),
            goal_distance_tolerance_m=float(self.get_parameter("goal_distance_tolerance_m").value),
        )
        latched = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._goal_pub = self.create_publisher(Point, "/qbot2e/training_goal", latched)
        self._origin_pub = self.create_publisher(Pose2D, "/qbot2e/episode_odom_origin", latched)
        self._scenario_ready_pub = self.create_publisher(
            String, self._scenario_ready_topic, latched) if self._collection_session_mode else None
        self.create_subscription(Odometry, "/odom", self._on_odom, qos_profile_sensor_data)
        self.create_subscription(QbotObservation, "/qbot2e/observation", self._on_observation, 10)
        self._start_timer = self.create_timer(0.25, self._start_once)
        self._timeout_timer = self.create_timer(0.25, self._check_timeout)

    def _start_once(self) -> None:
        try:
            reply = subprocess.run(
                ["gz", "service", "-s", f"/world/{self._world}/control",
                 "--reqtype", "gz.msgs.WorldControl", "--reptype", "gz.msgs.Boolean",
                 # A full world reset breaks Gazebo Harmonic's contact sensor
                 # publishing. Reset model state without resetting systems or clock.
                 "--timeout", "1000", "--req", "reset: {model_only: true}"],
                text=True, capture_output=True, timeout=2.5, check=False, env=dict(os.environ),
            )
            if reply.returncode != 0 or "data: true" not in reply.stdout:
                raise RuntimeError(f"Gazebo reset failed: {reply.stderr[:300]}")
            self._start_timer.cancel()
            self._armed_at = time.monotonic_ns()
            self._deadline = time.monotonic() + self._timeout
            self._gate.arm(reset_generation=self._generation, clock_epoch_id=self._epoch,
                           armed_at_ns=self._armed_at)
        except Exception as exc:
            self._last_reset_error = f"{type(exc).__name__}:{exc}"
            if time.monotonic() > self._launch_deadline:
                self._fail(f"RESET_SERVICE_TIMEOUT:{self._last_reset_error}")

    def _on_odom(self, message: Odometry) -> None:
        if not self._armed_at or self._finished:
            return
        receipt = time.monotonic_ns()
        position = message.pose.pose.position
        try:
            self._gate.observe_odom(OdomSample(_stamp_ns(message), receipt,
                                               float(position.x), float(position.y), _yaw(message)))
            if not self._goal_sent:
                origin = Pose2D(x=float(position.x), y=float(position.y), theta=_yaw(message))
                self._origin_pub.publish(origin)
                spec = self._runtime.spec
                self._goal_pub.publish(Point(x=float(spec.goal_x), y=float(spec.goal_y), z=0.0))
                # The observation node uses Gazebo world poses when that
                # source is enabled, so its goal distance is the world-space
                # distance from the materialized start to the materialized
                # goal.  The historical zero-start scenes made ``hypot(goal)``
                # appear equivalent.  That is false for the approved
                # scrambled-start extension, where the probe must bind its
                # expected distance to the selected scenario start instead.
                start = self._record["start"]
                self._gate.publish_goal(
                    float(spec.goal_x) - float(start["x"]),
                    float(spec.goal_y) - float(start["y"]),
                    time.monotonic_ns(),
                )
                self._goal_sent = True
        except ReadinessGateError:
            return

    def _on_observation(self, message: QbotObservation) -> None:
        if not self._goal_sent or self._finished:
            return
        if self._episode is not None:
            if self._episode.state is EpisodeState.WAIT_FRESH_OBSERVATION:
                self._accept_post_ready_observation(message)
            return
        try:
            self._gate.observe_observation(ObservationSample(
                _stamp_ns(message), time.monotonic_ns(), len(message.vector),
                float(message.goal_distance_m), None,
            ))
            sensor = self._gate.evidence()
        except ReadinessGateError:
            return
        try:
            pose = subprocess.run(
                ["gz", "topic", "-e", "-t", f"/world/{self._world}/pose/info", "-n", "1"],
                text=True, capture_output=True, timeout=7.0, check=False, env=dict(os.environ),
            )
            if pose.returncode != 0 or not pose.stdout.strip():
                # ``gz topic`` is a short-lived transport client.  On a busy
                # launch it can fail before its discovery thread is fully
                # established (and some Harmonic builds have also emitted a
                # transient pthread-priority assertion).  A failed client is
                # not negative scene evidence.  Keep the gate closed and let
                # the next fresh observation retry until the setup deadline.
                self._last_scene_query_error = (
                    f"returncode={pose.returncode}:stderr={pose.stderr[:300]}"
                )
                return
        except (subprocess.TimeoutExpired, OSError) as exc:
            self._last_scene_query_error = f"{type(exc).__name__}:{exc}"
            return
        try:
            start = self._record["start"]
            goal = self._record["goal"]
            scene = verify_materialized_pose_info(
                manifest=self._materialization, pose_info_text=pose.stdout,
                robot_start_pose_world=(float(start["x"]), float(start["y"]), float(start["yaw"])),
                goal_world_xy=(float(goal["x"]), float(goal["y"])),
                tolerance=float(self.get_parameter("pose_tolerance").value),
            )
            binding = {"request_id": self._request_id, "scenario_instance_id": self._scenario_id,
                       "configuration_hash": self._runtime.configuration_hash,
                       "reset_generation": self._generation, "clock_epoch_id": self._epoch,
                       "world_name": self._world}
            sensor.update(binding)
            sensor.update({"ready_receipt_monotonic_ns": time.monotonic_ns(),
                           "evidence_ref": f"{self._output}#sensor"})
            scene.update(binding)
            scene["evidence_ref"] = f"{self._output}#scene"
            expected = {**binding, "catalog_hash": hashlib.sha256(self._manifest_path.read_bytes()).hexdigest(),
                        "robot_start_pose_world": [start["x"], start["y"], start["yaw"]],
                        "goal_world_xy": [goal["x"], goal["y"]]}
            ready = combine_readiness_evidence(sensor_evidence=sensor, scene_evidence=scene,
                                                expected=expected)
            token = ScenarioReady(
                request_id=ready["request_id"], scenario_instance_id=ready["scenario_instance_id"],
                catalog_hash=ready["catalog_hash"], reset_generation=ready["reset_generation"],
                world_name=ready["world_name"],
                robot_start_pose_world=tuple(ready["robot_start_pose_world"]),
                goal_world_xy=tuple(ready["goal_world_xy"]), scene_verified=True,
                robot_pose_verified=True, obstacle_poses_verified=True,
                goal_observation_verified=True, clock_epoch_id=ready["clock_epoch_id"],
                ready_receipt_monotonic_ns=ready["ready_receipt_monotonic_ns"],
                evidence_ref=ready["evidence_ref"],
                configuration_hash=ready["configuration_hash"],
                scenario_source_id=self._runtime.source_scenario_id,
                scenario_family_id=self._runtime.spec.category,
            )
            self._episode = EpisodeHandler(self._episode_artifact_root())
            if self._collection_session_mode:
                # The passive recorder lifecycle node consumes this exact
                # ScenarioReady proof.  This host never publishes a command.
                ready_message = String()
                ready_message.data = json.dumps({
                    "schema_version": "scenario-ready-1.0", **token.__dict__,
                    # Exclude raw frames that were queued before the verified
                    # post-reset readiness observation.
                    "minimum_observation_source_stamp_ns": int(
                        ready["sensor_source_stamp_ns"]),
                },
                                                sort_keys=True, separators=(",", ":"))
                assert self._scenario_ready_pub is not None
                self._scenario_ready_pub.publish(ready_message)
                self._episode.accept_ready(
                    token, self._collection_controller_source,
                    run_id=self._episode_run_id())
            else:
                self._episode.accept_ready(token, "PILOT", run_id=self._episode_run_id())
            if self._episode.state is not EpisodeState.WAIT_FRESH_OBSERVATION:
                raise RuntimeError(f"unexpected Episode Handler state: {self._episode.state}")
            self._ready_payload = ready
            self._ready_observation_stamp_ns = int(ready.get("sensor_source_stamp_ns") or 0)
        except Exception as exc:
            self._fail(f"VERIFICATION_FAILED:{type(exc).__name__}:{exc}")

    def _accept_post_ready_observation(self, message: QbotObservation) -> None:
        """Start EH only from an observation later than the readiness sample."""
        source_stamp = _stamp_ns(message)
        if source_stamp <= self._ready_observation_stamp_ns:
            return
        assert self._episode is not None and self._ready_payload is not None
        receipt = time.monotonic_ns()
        try:
            observation_ref = f"ros:/qbot2e/observation@{source_stamp}"
            self._episode.add_initial_observation(ObservationEvidence(
                ref=observation_ref, source_stamp_ns=source_stamp,
                receipt_monotonic_ns=receipt, source_epoch_id=self._epoch,
                vector=tuple(float(value) for value in message.vector),
                raw_depth_ref=None, goal_aware=True,
            ))
            if self._episode.state is not EpisodeState.RUNNING:
                raise RuntimeError(f"unexpected Episode Handler state: {self._episode.state}")
            self._on_episode_running(observation_ref, source_stamp)
        except Exception as exc:
            self._fail(f"EPISODE_START_FAILED:{type(exc).__name__}:{exc}")

    def _on_episode_running(self, observation_ref: str, source_stamp: int) -> None:
        """Either retain the no-motion proof or hand a verified scene to Teleop."""
        assert self._episode is not None and self._ready_payload is not None
        if self._collection_session_mode:
            # The selected controller is external to the Scenario Handler.
            # This host only proves and announces scene readiness, then
            # remains command-passive.
            self._deadline = 0.0
            status = ("READY_FOR_COMMAND_PASSIVE_EXPERT_SESSION"
                      if self._collection_controller_source == "EXPERT"
                      else "READY_FOR_COMMAND_PASSIVE_FREE_EXPLORE_SESSION")
            self._write({"status": status,
                         "scenario_ready_evidence": self._ready_payload,
                         "episode_handoff": {
                             "state": self._episode.state.value,
                             "controller_source": self._collection_controller_source,
                             "initial_observation_ref": observation_ref,
                             "initial_observation_source_stamp_ns": source_stamp,
                             "strictly_after_ready_observation": True,
                             "motion_commands_published": 0,
                         }})
            self.get_logger().info(
                "verified ScenarioReady published; command-passive "
                f"{self._collection_controller_source} session is armed")
            return
        try:
            reached_state = self._episode.state.value
            end = self._episode.abort("NO_MOTION_SMOKE_COMPLETE")
            if self._episode.state is not EpisodeState.CLOSED:
                raise RuntimeError(f"episode did not close: {self._episode.state}")
            self._write({"status": "PASS_NO_MOTION_EPISODE_LIFECYCLE",
                         "scenario_ready_evidence": self._ready_payload,
                         "episode_handoff": {
                             "reached_state": reached_state,
                             "final_state": self._episode.state.value,
                             "controller_source": "PILOT",
                             "initial_observation_ref": observation_ref,
                             "initial_observation_source_stamp_ns": source_stamp,
                             "strictly_after_ready_observation": True,
                             "action_tickets_created": 0,
                             "motion_commands_published": 0,
                             "episode_end": end,
                         }})
            self._finished = True
            self.get_logger().info(f"no-motion episode-lifecycle proof written to {self._output}")
        except Exception as exc:
            self._fail(f"EPISODE_COMPLETION_FAILED:{type(exc).__name__}:{exc}")

    def _episode_artifact_root(self) -> Path:
        return self._output.parent / "no_motion_episode_artifacts"

    def _episode_run_id(self) -> str:
        if self._collection_session_mode:
            return self._configured_run_id
        return f"{self._request_id}-NO-MOTION"

    def _check_timeout(self) -> None:
        if not self._armed_at and not self._finished and time.monotonic() > self._launch_deadline:
            self._fail(f"RESET_SERVICE_TIMEOUT:{self._last_reset_error}")
        elif self._deadline and not self._finished and time.monotonic() > self._deadline:
            self._fail(f"SETUP_TIMEOUT:{self._last_scene_query_error}")

    def _write(self, value: dict[str, Any]) -> None:
        self._output.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._output.with_suffix(self._output.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(self._output)

    def _fail(self, reason: str) -> None:
        if self._finished:
            return
        self._finished = True
        self._write({"status": "FAIL", "reason": reason, "request_id": self._request_id,
                     "scenario_instance_id": self._scenario_id})
        self.get_logger().error(reason)


def main() -> None:
    rclpy.init()
    node: HandlerReadinessSmoke | None = None
    try:
        node = HandlerReadinessSmoke()
        while rclpy.ok() and not node._finished:
            rclpy.spin_once(node, timeout_sec=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
