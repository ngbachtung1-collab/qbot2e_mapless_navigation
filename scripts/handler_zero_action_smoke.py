#!/usr/bin/env python3
"""One-command PILOT certification using the existing Gazebo GUI observer.

The node extends the proven readiness path.  It publishes exactly one zero
Twist on the existing ROS ``/cmd_vel`` interface, requires the passive Gazebo
Teleop observer to report that command, and binds a strictly later observation.
It creates no reward, transition, replay candidate, or collection record.
"""

from __future__ import annotations

import time

import rclpy
from geometry_msgs.msg import Twist
from std_msgs.msg import String

from episode_handler_runtime import EpisodeState, ObservationEvidence
from handler_readiness_smoke import HandlerReadinessSmoke, _stamp_ns
from observed_command_evidence import ObservedCommandTracker
from teleop_preflight_recorder import EventValidationError


class HandlerZeroActionSmoke(HandlerReadinessSmoke):
    def __init__(self) -> None:
        super().__init__()
        self._phase = "WAIT_EPISODE"
        self._command_start_ns = 0
        self._command_messages_seen = 0
        self._command_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self._command_tracker = ObservedCommandTracker()
        self.create_subscription(
            String, "/qbot2e/teleop_observed_commands", self._on_observed_command, 20)

    def _episode_artifact_root(self):
        return self._output.parent / "zero_action_episode_artifacts"

    def _episode_run_id(self) -> str:
        return f"{self._request_id}-ZERO-ACTION"

    def _on_episode_running(self, observation_ref: str, source_stamp: int) -> None:
        if self._phase != "WAIT_EPISODE":
            raise RuntimeError(f"unexpected zero-action phase: {self._phase}")
        self._phase = "WAIT_COMMAND_EVIDENCE"
        command = Twist()  # all six components are explicitly zero by message construction
        self._command_start_ns = time.monotonic_ns()
        self._command_pub.publish(command)
        self.get_logger().info("published one zero command; awaiting passive Gazebo evidence")

    def _on_observed_command(self, message: String) -> None:
        if self._finished:
            return
        try:
            observed = self._command_tracker.accept(message.data)
        except EventValidationError as exc:
            self._fail(f"INVALID_OBSERVED_COMMAND:{exc}")
            return
        self._command_messages_seen += 1
        if self._phase != "WAIT_COMMAND_EVIDENCE":
            return
        if observed.timestamp_ns < self._command_start_ns:
            return
        if observed.linear_x_mps != 0.0 or observed.angular_z_radps != 0.0:
            self._fail("UNEXPECTED_NONZERO_COMMAND_DURING_ZERO_ACTION_SMOKE")
            return
        assert self._episode is not None
        try:
            end_ns = time.monotonic_ns()
            self._episode.issue_observed_action(
                requested=(0.0, 0.0), observed=observed,
                start_stamp_ns=self._command_start_ns, end_stamp_ns=end_ns)
            self._phase = "WAIT_SUCCESSOR_OBSERVATION"
        except Exception as exc:
            self._fail(f"ACTION_BIND_FAILED:{type(exc).__name__}:{exc}")

    def _accept_post_ready_observation(self, message) -> None:
        if self._phase == "WAIT_EPISODE":
            super()._accept_post_ready_observation(message)
            return
        if self._phase != "WAIT_SUCCESSOR_OBSERVATION" or self._finished:
            return
        assert self._episode is not None and self._ready_payload is not None
        source_stamp = _stamp_ns(message)
        receipt = time.monotonic_ns()
        try:
            check = self._episode.verify_action_consequence(ObservationEvidence(
                ref=f"ros:/qbot2e/observation@{source_stamp}",
                source_stamp_ns=source_stamp, receipt_monotonic_ns=receipt,
                source_epoch_id=self._epoch,
                vector=tuple(float(value) for value in message.vector),
                raw_depth_ref=None, goal_aware=True,
            ))
            end = self._episode.abort("ZERO_ACTION_SMOKE_COMPLETE")
            if self._episode.state is not EpisodeState.CLOSED:
                raise RuntimeError(f"episode did not close: {self._episode.state}")
            self._write({
                "status": "PASS_ZERO_ACTION_CAUSALITY",
                "scenario_ready_evidence": self._ready_payload,
                "episode_handoff": {
                    "final_state": self._episode.state.value,
                    "controller_source": "PILOT",
                    "motion_commands_published": 1,
                    "published_command": {"linear_x_mps": 0.0, "angular_z_radps": 0.0},
                    "observed_command_messages_seen": self._command_messages_seen,
                    "action_check": check,
                    "episode_end": end,
                },
            })
            self._finished = True
            self._phase = "COMPLETE"
            self.get_logger().info(f"zero-action proof written to {self._output}")
        except Exception as exc:
            self._fail(f"ACTION_CONSEQUENCE_FAILED:{type(exc).__name__}:{exc}")


def main() -> None:
    rclpy.init()
    node = None
    try:
        node = HandlerZeroActionSmoke()
        while rclpy.ok() and not node._finished:
            rclpy.spin_once(node, timeout_sec=0.25)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
