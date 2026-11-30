#!/usr/bin/env python3
"""Translate verified ScenarioReady records into causal recorder lifecycle events."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                       ReliabilityPolicy, qos_profile_sensor_data)
from std_msgs.msg import String
from qbot2e_sim.msg import QbotObservation

from expert_tick_contract import (EXPERT_CLOSED_TICK_TOPIC, EXPERT_TICK_TOPIC,
                                  parse_accepted_tick, parse_closed_tick)


class GoalObservationFallback:
    """Debounce goal observations that have no expert action to close.

    Accepted ticks remain authoritative whenever one is pending.  The grace
    interval only resolves cross-topic ROS delivery order: an observation can
    arrive before the accepted-tick message that causally precedes it.
    """

    def __init__(self, threshold_m: float, grace_s: float,
                 stale_pending_grace_s: float = 1.0) -> None:
        if not math.isfinite(threshold_m) or threshold_m < 0.0:
            raise ValueError("goal threshold must be finite and non-negative")
        if not math.isfinite(grace_s) or grace_s < 0.0:
            raise ValueError("goal fallback grace must be finite and non-negative")
        if not math.isfinite(stale_pending_grace_s) or stale_pending_grace_s < 0.0:
            raise ValueError("stale pending-tick grace must be finite and non-negative")
        self.threshold_m = float(threshold_m)
        self.grace_ns = int(float(grace_s) * 1_000_000_000)
        self.stale_pending_grace_ns = int(float(stale_pending_grace_s) * 1_000_000_000)
        self.pending_step_id: int | None = None
        self.last_closed_step_id: int | None = None
        self.candidate: dict[str, object] | None = None

    def reset(self) -> None:
        self.pending_step_id = None
        self.last_closed_step_id = None
        self.candidate = None

    def accepted_tick(self, step_id: int) -> None:
        step = int(step_id)
        # Accepted and closed ticks use different ROS topics, so DDS does not
        # guarantee their cross-topic delivery order.  A late accepted tick
        # for an already closed step must never resurrect a pending action and
        # suppress observation-only goal completion forever.
        if self.last_closed_step_id is not None and step <= self.last_closed_step_id:
            return
        self.pending_step_id = step

    def closed_tick(self, step_id: int) -> None:
        step = int(step_id)
        if self.pending_step_id is not None and self.pending_step_id <= step:
            self.pending_step_id = None
        if self.last_closed_step_id is None or step > self.last_closed_step_id:
            self.last_closed_step_id = step

    def observe(self, *, stamp_ns: int, goal_distance_m: float,
                minimum_stamp_ns: int, receipt_monotonic_ns: int) -> None:
        distance = float(goal_distance_m)
        if (stamp_ns <= minimum_stamp_ns or not math.isfinite(distance)
                or distance > self.threshold_m or self.candidate is not None):
            return
        self.candidate = {
            "observation_tp1_source_stamp_ns": int(stamp_ns),
            "goal_distance_m": distance,
            "candidate_receipt_monotonic_ns": int(receipt_monotonic_ns),
        }

    def due(self, now_monotonic_ns: int) -> dict[str, object] | None:
        candidate = self.candidate
        if candidate is None:
            return None
        elapsed_ns = (int(now_monotonic_ns)
                      - int(candidate["candidate_receipt_monotonic_ns"]))
        required_grace_ns = (self.stale_pending_grace_ns
                             if self.pending_step_id is not None else self.grace_ns)
        # A closed-tick receipt normally clears pending_step_id before this
        # fallback is eligible.  If that receipt is lost, keeping a robot
        # physically inside the source-observation goal threshold must still
        # end the episode rather than leaving recording active forever.
        if elapsed_ns < required_grace_ns:
            return None
        return dict(candidate)


class ExpertEpisodeLifecycleNode(Node):
    def __init__(self) -> None:
        super().__init__("qbot2e_expert_episode_lifecycle")
        for name, default in (
            ("record_enabled", False),
            ("scenario_ready_topic", "/qbot2e/scenario_readiness_evidence"),
            ("episode_event_topic", "/qbot2e/expert_episode_events"),
            ("accepted_tick_topic", EXPERT_TICK_TOPIC),
            ("closed_tick_topic", EXPERT_CLOSED_TICK_TOPIC),
            ("observation_topic", "/qbot2e/observation"),
            ("goal_status_topic", "/qbot2e/expert_goal_status"),
            ("safety_event_topic", "/qbot2e/expert_safety_events"),
            ("goal_threshold_m", 0.15),
            ("goal_observation_grace_s", 0.25),
            ("completion_receipt_path", ""),
            # A transient-local readiness topic can briefly replay the prior
            # session's final sample while DDS participants are being torn
            # down.  The host supplies these immutable expectations for this
            # child so such a replay can never arm the new recorder chain.
            ("expected_request_id", ""),
            ("expected_scenario_instance_id", ""),
            ("expected_run_id", ""),
            ("controller_source", "EXPERT"),
        ):
            self.declare_parameter(name, default)
        if not bool(self.get_parameter("record_enabled").value):
            raise RuntimeError("expert lifecycle is inert unless record_enabled=true")
        completion_path = str(self.get_parameter("completion_receipt_path").value).strip()
        self._completion_receipt_path = (
            Path(completion_path).expanduser().resolve() if completion_path else None)
        self._expected_request_id = str(
            self.get_parameter("expected_request_id").value).strip()
        self._expected_scenario_instance_id = str(
            self.get_parameter("expected_scenario_instance_id").value).strip()
        self._expected_run_id = str(
            self.get_parameter("expected_run_id").value).strip()
        self._controller_source = str(
            self.get_parameter("controller_source").value).strip().upper()
        if self._controller_source not in {"EXPERT", "FREE_EXPLORE"}:
            raise RuntimeError("controller_source must be EXPERT or FREE_EXPLORE")
        if not self._expected_request_id or not self._expected_scenario_instance_id:
            raise RuntimeError(
                "expert lifecycle requires expected_request_id and "
                "expected_scenario_instance_id")
        if not self._expected_run_id:
            raise RuntimeError("expert lifecycle requires expected_run_id")
        self._event_seq = 0
        self._active: dict[str, object] | None = None
        self._pending_collision_event: dict[str, object] | None = None
        self._collision_wait_timer = None
        self._goal_fallback = GoalObservationFallback(
            float(self.get_parameter("goal_threshold_m").value),
            float(self.get_parameter("goal_observation_grace_s").value),
        )
        # EPISODE_START carries the identity required before any raw depth or
        # observation may be captured. Retain the current event so recorder
        # and authority nodes that finish starting after readiness do not miss
        # it and silently remain unbound.
        episode_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._publisher = self.create_publisher(
            String, str(self.get_parameter("episode_event_topic").value), episode_qos)
        self._goal_status_publisher = self.create_publisher(
            String, str(self.get_parameter("goal_status_topic").value), 10)
        self.create_subscription(String, str(self.get_parameter("scenario_ready_topic").value),
                                 self._on_ready, episode_qos)
        self.create_subscription(String, str(self.get_parameter("accepted_tick_topic").value),
                                 self._on_accepted_tick, 50)
        self.create_subscription(String, str(self.get_parameter("closed_tick_topic").value),
                                 self._on_closed_tick, 50)
        self.create_subscription(String, str(self.get_parameter("safety_event_topic").value),
                                 self._on_safety_event, episode_qos)
        self.create_subscription(QbotObservation, str(self.get_parameter("observation_topic").value),
                                 self._on_observation, qos_profile_sensor_data)
        self.create_timer(0.05, self._check_goal_fallback)

    def _publish(self, event: str, identity: dict[str, object]) -> None:
        self._event_seq += 1
        message = String()
        message.data = json.dumps({"event": event, "event_seq": self._event_seq, **identity},
                                  sort_keys=True, separators=(",", ":"))
        self._publisher.publish(message)

    def _on_ready(self, message: String) -> None:
        try:
            ready = json.loads(message.data)
            fields = ("request_id", "reset_generation", "clock_epoch_id", "scenario_instance_id",
                      "scenario_source_id", "scenario_family_id", "configuration_hash",
                      "minimum_observation_source_stamp_ns")
            if not isinstance(ready, dict) or any(ready.get(name) in (None, "") for name in fields):
                raise ValueError("ScenarioReady lacks expert recorder identity")
            if ready["request_id"] != self._expected_request_id:
                raise ValueError("ScenarioReady request_id differs from this child session")
            if ready["scenario_instance_id"] != self._expected_scenario_instance_id:
                raise ValueError("ScenarioReady scenario_instance_id differs from this child session")
            generation = ready["reset_generation"]
            if not isinstance(generation, int) or generation < 1:
                raise ValueError("ScenarioReady reset_generation must be positive")
            watermark = ready["minimum_observation_source_stamp_ns"]
            if not isinstance(watermark, int) or watermark < 0:
                raise ValueError("ScenarioReady has invalid observation timestamp watermark")
            identity: dict[str, object] = {
                "run_id": self._expected_run_id, "episode_id": generation,
                "source_epoch_id": ready["clock_epoch_id"],
                "scenario_instance_id": ready["scenario_instance_id"],
                "scenario_source_id": ready["scenario_source_id"],
                "scenario_family_id": ready["scenario_family_id"],
                "configuration_hash": ready["configuration_hash"],
                "minimum_observation_source_stamp_ns": watermark,
            }
            # A durable publisher may deliver the currently valid readiness
            # record again while this episode remains active.  It is not a
            # second reset and must not create a second EPISODE_START event.
            if self._active is not None:
                if identity == self._active:
                    return
                raise RuntimeError("received different ScenarioReady while expert episode remains active")
            self._publish("EPISODE_START", identity)
            self._active = identity
            self._goal_fallback.reset()
        except Exception as exc:
            self.get_logger().error(f"rejected ScenarioReady lifecycle event: {type(exc).__name__}:{exc}")

    def _on_accepted_tick(self, message: String) -> None:
        try:
            tick = parse_accepted_tick(message.data)
            if self._active is None:
                return
            if (tick["run_id"], tick["episode_id"]) != (
                    self._active["run_id"], self._active["episode_id"]):
                raise ValueError("accepted tick identity differs from active episode")
            self._goal_fallback.accepted_tick(int(tick["step_id"]))
        except Exception as exc:
            self.get_logger().error(
                f"rejected accepted-tick lifecycle event: {type(exc).__name__}:{exc}")

    @staticmethod
    def _stamp(message: QbotObservation) -> int:
        return int(message.header.stamp.sec) * 1_000_000_000 + int(message.header.stamp.nanosec)

    def _on_observation(self, message: QbotObservation) -> None:
        if self._active is None:
            return
        self._goal_fallback.observe(
            stamp_ns=self._stamp(message),
            goal_distance_m=float(message.goal_distance_m),
            minimum_stamp_ns=int(self._active["minimum_observation_source_stamp_ns"]),
            receipt_monotonic_ns=time.monotonic_ns(),
        )

    def _on_safety_event(self, message: String) -> None:
        """Close an active episode on an authoritative terminal collision event."""
        try:
            event = json.loads(message.data)
            if (event.get("event") == "SENSOR_SYNC_FAILURE" and self._active is not None
                    and (event.get("run_id"), event.get("episode_id")) ==
                    (self._active["run_id"], self._active["episode_id"])):
                self._finish_integrity_failure(str(event.get("reason", "SENSOR_SYNC_FAILURE")))
                return
            if event.get("event") not in (
                    "BASE_CONTACT_COLLISION", "BOUNDARY_COLLISION", "GEOMETRY_COLLISION"):
                return
            if self._active is None or event.get("terminal_reason") != "COLLISION":
                return
            if (event.get("run_id"), event.get("episode_id")) != (
                    self._active["run_id"], self._active["episode_id"]):
                return
            self._pending_collision_event = event
            if self._collision_wait_timer is None:
                self._collision_wait_timer = self.create_timer(
                    1.25, self._finish_pending_collision)
            return
        except Exception as exc:
            self.get_logger().error(f"rejected safety lifecycle event: {type(exc).__name__}:{exc}")

    def _finish_pending_collision(self) -> None:
        """Fallback only if no terminal closed tick arrives in the grace window."""
        if self._collision_wait_timer is not None:
            self.destroy_timer(self._collision_wait_timer)
            self._collision_wait_timer = None
        event = self._pending_collision_event
        self._pending_collision_event = None
        if self._active is None or event is None:
            return
        if self._goal_fallback.pending_step_id is not None:
            self._finish_integrity_failure("COLLISION_WITH_UNRESOLVED_ACTION")
            return
        receipt = {
            "schema_version": "expert-episode-completion-1.0",
            **self._active,
            "step_id": self._goal_fallback.last_closed_step_id,
            "observation_tp1_source_stamp_ns": None,
            "terminated": True,
            "truncated": False,
            "terminal_reason": "COLLISION",
            "terminal_evidence": "AUTHORITATIVE_SAFETY_COLLISION_EVENT",
            "collision_reason": event.get("collision_reason", event.get("contact_reason")),
        }
        self._finish(receipt)

    def _finish_integrity_failure(self, reason: str) -> None:
        if self._active is None:
            return
        self._finish({"schema_version": "expert-episode-completion-1.0", **self._active,
            "step_id": self._goal_fallback.last_closed_step_id,
            "observation_tp1_source_stamp_ns": None,
            "terminated": False, "truncated": False, "terminal_reason": "OTHER",
            "terminal_evidence": "DATA_INTEGRITY_FAILURE", "failure_reason": reason})
        

    def _check_goal_fallback(self) -> None:
        if self._active is None:
            return
        candidate = self._goal_fallback.due(time.monotonic_ns())
        if candidate is None:
            return
        if self._goal_fallback.pending_step_id is not None:
            self._finish_integrity_failure("GOAL_WITH_UNRESOLVED_ACTION")
            return
        receipt = {
            "schema_version": "expert-episode-completion-1.0",
            **self._active,
            "step_id": self._goal_fallback.last_closed_step_id,
            "observation_tp1_source_stamp_ns":
                candidate["observation_tp1_source_stamp_ns"],
            "terminated": True,
            "truncated": False,
            "terminal_reason": "GOAL",
            "terminal_evidence": "SOURCE_OBSERVATION_DISTANCE_THRESHOLD_NO_PENDING_ACTION",
            "goal_distance_m": candidate["goal_distance_m"],
            "goal_threshold_m": self._goal_fallback.threshold_m,
        }
        self._finish(receipt)

    def _on_closed_tick(self, message: String) -> None:
        try:
            closed = parse_closed_tick(message.data)
            if self._active is None:
                return
            if (closed["run_id"], closed["episode_id"]) != (
                self._active["run_id"], self._active["episode_id"]):
                raise ValueError("closed tick identity differs from active episode")
            self._goal_fallback.closed_tick(int(closed["step_id"]))
            if not (bool(closed["terminated"]) or bool(closed["truncated"])):
                return
            receipt = {
                "schema_version": "expert-episode-completion-1.0",
                **self._active,
                "step_id": closed["step_id"],
                "observation_tp1_source_stamp_ns": closed["observation_tp1_source_stamp_ns"],
                "terminated": bool(closed["terminated"]),
                "truncated": bool(closed["truncated"]),
                "terminal_reason": closed["terminal_reason"],
                "terminal_evidence": (
                    "AUTHORITATIVE_SAFETY_COLLISION_EVENT"
                    if self._pending_collision_event is not None
                    else "TERMINAL_CLOSED_EXPERT_TICK"),
            }
            if self._pending_collision_event is not None:
                receipt["collision_reason"] = self._pending_collision_event.get(
                    "collision_reason", self._pending_collision_event.get("contact_reason"))
                self._pending_collision_event = None
                if self._collision_wait_timer is not None:
                    self.destroy_timer(self._collision_wait_timer)
                    self._collision_wait_timer = None
            self._finish(receipt)
        except Exception as exc:
            self.get_logger().error(f"rejected closed-tick lifecycle event: {type(exc).__name__}:{exc}")

    def _finish(self, receipt: dict[str, object]) -> None:
        if self._active is None:
            return
        self._pending_collision_event = None
        if self._collision_wait_timer is not None:
            self.destroy_timer(self._collision_wait_timer)
            self._collision_wait_timer = None
        identity = self._active
        self._write_completion_receipt(receipt)
        if receipt.get("terminal_reason") in {"GOAL", "COLLISION"}:
            status = String()
            status.data = json.dumps({
                "event": ("GOAL_REACHED" if receipt.get("terminal_reason") == "GOAL"
                          else "COLLISION_TERMINATED"),
                "run_id": identity["run_id"],
                "episode_id": identity["episode_id"],
                "step_id": receipt.get("step_id"),
                "terminal_reason": receipt.get("terminal_reason"),
                "recording": "OFF",
                "terminal_evidence": receipt.get("terminal_evidence"),
                "collision_reason": receipt.get("collision_reason"),
            }, sort_keys=True, separators=(",", ":"))
            self._goal_status_publisher.publish(status)
        self._publish("EPISODE_END", identity)
        self._active = None
        self._goal_fallback.reset()

    def _write_completion_receipt(self, receipt: dict[str, object]) -> None:
        """Persist the terminal fact for an external session scheduler.

        This is deliberately optional and only mirrors an already validated,
        terminal closed-tick.  It neither decides quality nor admits replay.
        """
        path = self._completion_receipt_path
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(receipt, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)


def main() -> None:
    rclpy.init()
    node = None
    try:
        node = ExpertEpisodeLifecycleNode()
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
