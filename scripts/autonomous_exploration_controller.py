#!/usr/bin/env python3
"""Collection-only reproducible random controller; contains no optimizer."""

from __future__ import annotations

import json
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from autonomous_action_contract import (AUTONOMOUS_ACTION_TOPIC,
                                        AUTONOMOUS_REQUEST_TOPIC, encode_action,
                                        parse_request)
from core.expert_collection import EXPERT_CLOSED_TICK_TOPIC, parse_closed_tick
from sim09_exploration_policy import HeldRandomExplorationPolicy


class AutonomousExplorationController(Node):
    def __init__(self) -> None:
        super().__init__("qbot2e_autonomous_exploration_controller")
        for name, default in (
            ("enabled", False), ("seed", 20261023),
            ("minimum_linear_speed_mps", 0.08), ("maximum_linear_speed_mps", 0.50),
            ("maximum_angular_speed_radps", 1.57),
            # Re-sample each closed transition.  Holding the same random
            # turn across several 15 Hz steps creates long circular arcs in
            # compact certified scenes and can strand the robot against an
            # obstacle.  This changes only collection exploration cadence;
            # Sim09's forward-only action range is unchanged.
            ("action_hold_steps", 1),
            # A GUI session needs a short stationary interval after the scene
            # is armed so its robot, obstacles, and goal can be inspected.
            # Keep the controller subscribed during that interval: delaying
            # process creation loses a live lifecycle event on some DDS
            # startup orderings.
            ("start_delay_s", 0.0),
            ("episode_event_topic", "/qbot2e/expert_episode_events"),
            ("safety_event_topic", "/qbot2e/expert_safety_events"),
            ("action_topic", AUTONOMOUS_ACTION_TOPIC),
            ("request_topic", AUTONOMOUS_REQUEST_TOPIC),
            ("closed_tick_topic", EXPERT_CLOSED_TICK_TOPIC),
        ):
            self.declare_parameter(name, default)
        if not bool(self.get_parameter("enabled").value):
            raise RuntimeError("autonomous exploration controller requires enabled=true")
        self._seed = int(self.get_parameter("seed").value)
        self._v_min = float(self.get_parameter("minimum_linear_speed_mps").value)
        self._v_max = float(self.get_parameter("maximum_linear_speed_mps").value)
        self._w_max = float(self.get_parameter("maximum_angular_speed_radps").value)
        if not 0.0 <= self._v_min <= self._v_max or self._w_max <= 0.0:
            raise ValueError("invalid Sim09 action range")
        self._policy = HeldRandomExplorationPolicy(
            seed=self._seed, minimum_linear_normalized=self._v_min / self._v_max,
            action_hold_steps=int(self.get_parameter("action_hold_steps").value))
        self._active = False
        self._waiting = False
        self._terminal = False
        self._last_request_sequence = 0
        self._pending_request: dict | None = None
        self._start_delay_ns = int(max(0.0, float(
            self.get_parameter("start_delay_s").value)) * 1_000_000_000)
        self._armed_at_monotonic_ns: int | None = None
        self._sequence = 0
        self._run_id: str | None = None
        self._episode_id: int | None = None
        self._cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self._actions = self.create_publisher(
            String, str(self.get_parameter("action_topic").value), 50)
        episode_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            String, str(self.get_parameter("episode_event_topic").value),
            self._on_episode, episode_qos)
        self.create_subscription(
            String, str(self.get_parameter("request_topic").value),
            self._on_request, episode_qos)
        self.create_subscription(
            String, str(self.get_parameter("closed_tick_topic").value),
            self._on_closed, 50)
        self.create_subscription(
            String, str(self.get_parameter("safety_event_topic").value),
            self._on_safety_event, episode_qos)
        # Release an already received request when an optional visual hold
        # expires.  This is deliberately independent of observation traffic.
        self.create_timer(0.05, self._try_publish_pending)
    def _on_episode(self, message: String) -> None:
        try:
            event = json.loads(message.data)
            if event.get("event") == "EPISODE_START":
                if not str(event.get("run_id", "")).startswith("FREE_EXPLORE:"):
                    raise ValueError("autonomous controller received non-FREE_EXPLORE episode")
                self._active, self._terminal, self._waiting = True, False, False
                self._armed_at_monotonic_ns = time.monotonic_ns()
                self._run_id = str(event["run_id"])
                self._episode_id = int(event["episode_id"])
                self._policy.reset_hold()
                self._last_request_sequence = 0
                self._try_publish_pending()
            elif event.get("event") == "EPISODE_END":
                self._active, self._terminal, self._waiting = False, True, False
                self._pending_request = None
                self._publish_stop()
        except Exception as exc:
            self.get_logger().error(f"rejected autonomous lifecycle: {type(exc).__name__}:{exc}")
            self._publish_stop()

    def _on_safety_event(self, message: String) -> None:
        """Stop immediately on authority-confirmed physical base contact.

        The lifecycle remains the sole owner of episode completion.  It closes
        the already-open action after the next source-stamped observation,
        while this controller removes motion without waiting for that frame.
        """
        try:
            event = json.loads(message.data)
            if event.get("event") not in (
                    "BASE_CONTACT_COLLISION", "BOUNDARY_COLLISION", "GEOMETRY_COLLISION", "SENSOR_SYNC_FAILURE"):
                return
            if not self._active or self._terminal:
                return
            if (event.get("run_id"), event.get("episode_id")) != (
                    self._run_id, self._episode_id):
                return
            self._terminal = True
            self._waiting = False
            self._pending_request = None
            self._publish_stop()
            self.get_logger().warning(
                "stopped immediately for %s" % event.get("collision_reason", "collision"))
        except Exception as exc:
            self.get_logger().error(f"rejected safety event: {type(exc).__name__}:{exc}")
            self._publish_stop()

    def _on_request(self, message: String) -> None:
        try:
            request = parse_request(message.data)
            sequence = int(request["sequence"])
            pending_sequence = (0 if self._pending_request is None
                                else int(self._pending_request["sequence"]))
            if sequence <= max(self._last_request_sequence, pending_sequence):
                return
            self._pending_request = request
            self._try_publish_pending()
        except Exception as exc:
            self.get_logger().error(f"rejected autonomous request: {type(exc).__name__}:{exc}")
            self._publish_stop()

    def _on_closed(self, message: String) -> None:
        try:
            closed = parse_closed_tick(message.data)
            if not self._active:
                return
            if closed["terminated"] or closed["truncated"]:
                self._terminal = True
                self._publish_stop()
                return
            self._waiting = False
            self._try_publish_pending()
        except Exception as exc:
            self.get_logger().error(f"rejected closed autonomous tick: {type(exc).__name__}:{exc}")
            self._publish_stop()

    def _try_publish_pending(self) -> None:
        if (not self._active or self._terminal or self._waiting
                or self._pending_request is None):
            return
        if (self._armed_at_monotonic_ns is not None
                and time.monotonic_ns() - self._armed_at_monotonic_ns < self._start_delay_ns):
            return
        request = self._pending_request
        self._pending_request = None
        self._last_request_sequence = int(request["sequence"])
        self._publish_action(request)

    def _publish_action(self, request: dict) -> None:
        if self._waiting:
            return
        # Forward-only Sim09 action space. Randomness is isolated in this
        # controller and identified by seed + draw index in every action.
        sampled = self._policy.choose(float(request["goal_angle_normalized"]))
        v_norm, w_norm = sampled.normalized
        v, w = v_norm * self._v_max, w_norm * self._w_max
        tick_start = time.monotonic_ns()
        self._sequence += 1
        output = String()
        output.data = encode_action(
            sequence=self._sequence, tick_start_ns=tick_start,
            request_sequence=int(request["sequence"]),
            observation_source_stamp_ns=int(request["observation_source_stamp_ns"]),
            normalized_action=[v_norm, w_norm], command_v_mps=v,
            command_omega_radps=w, seed=self._seed, draw_index=sampled.draw_index)
        command = Twist()
        command.linear.x, command.angular.z = v, w
        self._actions.publish(output)
        self._cmd.publish(command)
        self._waiting = True

    def _publish_stop(self) -> None:
        self._cmd.publish(Twist())


def main() -> None:
    rclpy.init()
    node = AutonomousExplorationController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node._publish_stop()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
