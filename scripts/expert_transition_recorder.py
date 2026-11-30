#!/usr/bin/env python3
"""Passive ROS adapter for expert transitions; disabled unless explicitly armed.

It observes the existing Gazebo Teleop event/command streams and never publishes
motion. Reward and terminal results must come from the authoritative future
scenario handler on an explicit source-timestamp keyed topic.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile,
                           ReliabilityPolicy, qos_profile_sensor_data)
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from qbot2e_sim.msg import QbotObservation
except ModuleNotFoundError:  # pure parser tests do not require ROS
    rclpy = None
    Node = object
    Image = String = QbotObservation = Any
    DurabilityPolicy = HistoryPolicy = QoSProfile = ReliabilityPolicy = None
    qos_profile_sensor_data = None

from expert_recorder_runtime import ExpertRecorderRuntime, MeasuredObservation
from dynamic_obstacle_evidence import validate_transition_evidence
from expert_episode_contract import ExpertEpisodeContract
from raw_capture_core import RawDepthStore
from sim09_shadow_actor import Sim09ShadowActor
from expert_tick_contract import (EXPERT_CLOSED_TICK_TOPIC, EXPERT_TICK_TOPIC,
                                  encode_accepted_tick, encode_closed_tick)
from teleop_preflight_recorder import parse_command, parse_event
from autonomous_action_contract import (AUTONOMOUS_ACTION_TOPIC,
                                        AUTONOMOUS_REQUEST_TOPIC, encode_request,
                                        parse_action)


def parse_step_result(payload: str) -> dict[str, Any]:
    value = json.loads(payload)
    required = {"observation_source_stamp_ns", "reward_total", "reward_components",
                "terminated", "truncated", "terminal_reason"}
    if not isinstance(value, dict) or not required.issubset(value):
        raise ValueError("step result misses authoritative fields")
    if not isinstance(value["observation_source_stamp_ns"], int):
        raise ValueError("step result timestamp must be integer")
    if not isinstance(value["reward_total"], (int, float)) or not math.isfinite(float(value["reward_total"])):
        raise ValueError("step result reward must be finite")
    if value["terminal_reason"] not in {"GOAL", "COLLISION", "TIMEOUT", "OTHER", "NONE"}:
        raise ValueError("invalid terminal reason")
    return value


def normalized_command(command: dict[str, Any], linear_max: float, angular_max: float) -> list[float]:
    if linear_max <= 0.0 or angular_max <= 0.0:
        raise ValueError("command ranges must be positive")
    return [
        min(1.0, max(0.0, float(command["linear_x_mps"]) / linear_max)),
        min(1.0, max(-1.0, float(command["angular_z_radps"]) / angular_max)),
    ]


def held_command_is_current(command: dict[str, Any], current_snapshot: Any,
                            command_snapshot: Any, event_seq: int | None) -> bool:
    """Accept a latched command only while its exact source key state is current."""
    return bool(current_snapshot is not None and current_snapshot.expert_eligible
                and command_snapshot == current_snapshot
                and command.get("source_key_event_seq") == event_seq)


def command_sequence_is_unopened(command: dict[str, Any], opened_sequence: int | None) -> bool:
    """Allow one expert transition per newly observed teleop command."""
    sequence = command.get("command_seq", command.get("sequence"))
    return sequence is not None and sequence != opened_sequence


class ExpertTransitionRecorder(Node):
    def __init__(self) -> None:
        if rclpy is None:
            raise RuntimeError("source ROS 2 before starting expert recorder")
        super().__init__("qbot2e_expert_transition_recorder")
        for name, default in (
            ("record_enabled", False), ("artifact_root", ""),
            ("episode_event_topic", "/qbot2e/expert_episode_events"),
            ("accepted_tick_topic", EXPERT_TICK_TOPIC),
            ("closed_tick_topic", EXPERT_CLOSED_TICK_TOPIC),
            ("depth_topic", "/qbot2e/depth/observation_source"),
            ("maximum_linear_speed_mps", 0.5),
            ("maximum_angular_speed_radps", 1.57), ("control_rate_hz", 15.0),
            ("shadow_actor_checkpoint", ""),
            ("dynamic_scene_enabled", False),
            ("collection_phase", "EXPERT_KEYBOARD"),
            ("autonomous_action_topic", AUTONOMOUS_ACTION_TOPIC),
            ("autonomous_request_topic", AUTONOMOUS_REQUEST_TOPIC),
        ):
            self.declare_parameter(name, default)
        if not bool(self.get_parameter("record_enabled").value):
            raise RuntimeError("expert recorder is inert unless record_enabled=true")
        root_text = str(self.get_parameter("artifact_root").value).strip()
        if not root_text:
            raise ValueError("artifact_root is required")
        root = Path(root_text).expanduser().resolve()
        self._collection_phase = str(self.get_parameter("collection_phase").value).strip().upper()
        self._dynamic_scene_enabled = bool(self.get_parameter("dynamic_scene_enabled").value)
        if self._collection_phase not in {"EXPERT_KEYBOARD", "AUTONOMOUS_EXPLORATION"}:
            raise ValueError("unsupported collection_phase")
        self._runtime = ExpertRecorderRuntime(root / "collection",
                                              collection_phase=self._collection_phase)
        self._callback_error_path = root / "collection" / "recorder_callback_errors.jsonl"
        self._teleop_event_trace_path = root / "collection" / "teleop_events.jsonl"
        # Preserve every accepted command-evidence record independently of
        # whether it eventually forms a transition.  This lets a validation
        # session prove the keyboard-to-command path without admitting replay
        # data or requiring a terminal step result.
        self._teleop_command_trace_path = root / "collection" / "teleop_observed_commands.jsonl"
        self._open_attempt_trace_path = root / "collection" / "expert_action_open_attempts.jsonl"
        self._capture = RawDepthStore(root / "capture")
        self._episodes = ExpertEpisodeContract()
        self._identity: dict[str, Any] | None = None
        self._source_epoch_id: str | None = None
        self._minimum_source_timestamp_ns: int | None = None
        # Once a terminal successor is closed, no later timer iteration may
        # open another action while the lifecycle node publishes EPISODE_END.
        # This prevents a held key from creating a boundary-crossing pending
        # action in that short, asynchronous interval.
        self._terminal_closed = False
        self._linear_max = float(self.get_parameter("maximum_linear_speed_mps").value)
        self._angular_max = float(self.get_parameter("maximum_angular_speed_radps").value)
        checkpoint = str(self.get_parameter("shadow_actor_checkpoint").value).strip()
        self._shadow_actor = (
            Sim09ShadowActor(
                checkpoint,
                maximum_linear_speed_mps=self._linear_max,
                maximum_angular_speed_radps=self._angular_max,
            ) if checkpoint else None
        )
        self._step = 0
        self._event_seq = self._command_seq = None
        self._last_event_payload: dict[str, Any] | None = None
        self._event_snapshots: dict[int, Any] = {}
        self._latest_command_snapshot: Any | None = None
        self._latest_command_event_id: str | None = None
        self._opened_command_seq: int | None = None
        self._last_command_payload: dict[str, Any] | None = None
        self._latest_command: dict[str, Any] | None = None
        self._observed_command_count = 0
        self._autonomous_request_sequence = 0
        self._autonomous_request: dict[str, Any] | None = None
        self._depth_ids: dict[int, str] = {}
        # The reliable observation-source mirror may redeliver a frame while
        # its publisher and subscriber establish their connection.  Raw depth
        # is keyed by its original sensor timestamp, so only one byte-identical
        # frame may be admitted for that key.
        self._depth_fingerprints: dict[int, tuple[object, ...]] = {}
        self._pending_observations: dict[int, Any] = {}
        # A result is published asynchronously for the first successor
        # observation. Keep later source frames until that result closes the
        # action; otherwise they violate the first-successor contract.
        self._deferred_observations: dict[int, Any] = {}
        # Gazebo/ROS can mirror the same source observation more than once.
        # The transition core quite deliberately requires source timestamps to
        # increase strictly, so deduplicate an identical delivery here instead
        # of letting a transport duplicate terminate the recorder.  A distinct
        # payload at the same source timestamp is evidence corruption and is
        # never used to form a transition.
        self._observation_fingerprints: dict[int, tuple[float, ...]] = {}
        self._awaiting_result: dict[int, MeasuredObservation] = {}
        self._results: dict[int, dict[str, Any]] = {}
        self.create_subscription(String, "/qbot2e/teleop_events",
                                 lambda message: self._guard_callback("teleop_event", self._on_event, message), 50)
        self.create_subscription(String, "/qbot2e/teleop_observed_commands",
                                 lambda message: self._guard_callback("teleop_command", self._on_command, message), 50)
        self.create_subscription(String, str(self.get_parameter("autonomous_action_topic").value),
                                 lambda message: self._guard_callback("autonomous_action", self._on_autonomous_action, message), 50)
        # Match the authority's retained successor-result channel.  This is a
        # one-result causal handoff, so missing its first delivery would leave
        # a valid accepted action permanently open.
        result_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            String, "/qbot2e/expert_step_results",
            lambda message: self._guard_callback("step_result", self._on_result, message),
            result_qos)
        # Match lifecycle's retained EPISODE_START QoS. Without this, a
        # recorder that becomes ready just after ScenarioReady would receive
        # teleop evidence but have no episode identity and must drop capture.
        episode_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(String, str(self.get_parameter("episode_event_topic").value),
                                 lambda message: self._guard_callback("episode_event", self._on_episode_event, message),
                                 episode_qos)
        # This topic is the reliable mirror of the exact raw frame accepted by
        # qbot_observation.  Subscribing to the camera's best-effort source can
        # lose the one frame whose timestamp keys a transition and leave the
        # observation/depth join permanently incomplete.
        depth_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=16,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.create_subscription(
            Image, str(self.get_parameter("depth_topic").value),
            lambda message: self._guard_callback("depth", self._on_depth, message), depth_qos)
        self.create_subscription(
            QbotObservation, "/qbot2e/observation",
            lambda message: self._guard_callback("observation", self._on_observation, message),
            qos_profile_sensor_data)
        # An accepted tick is the causal handoff from recorder to authority.
        # Retain it across endpoint discovery so the first action of a newly
        # launched session cannot remain pending solely because the authority
        # subscriber had not matched at publication time.
        tick_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._accepted_tick_publisher = self.create_publisher(
            String, str(self.get_parameter("accepted_tick_topic").value), tick_qos)
        self._closed_tick_publisher = self.create_publisher(
            String, str(self.get_parameter("closed_tick_topic").value), 50)
        self._goal_status_publisher = self.create_publisher(
            String, "/qbot2e/expert_goal_status", 10)
        request_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._autonomous_request_publisher = self.create_publisher(
            String, str(self.get_parameter("autonomous_request_topic").value), request_qos)
        rate = float(self.get_parameter("control_rate_hz").value)
        self.create_timer(1.0 / rate, lambda: self._guard_callback("control_tick", self._on_tick))

    def _guard_callback(self, kind: str, callback: Any, *args: Any) -> None:
        """Keep malformed asynchronous evidence from terminating the recorder.

        A rejection is preserved as an auditable artifact.  No fallback action
        or transition is invented, so the recorder remains fail-closed while
        the rest of an expert session can shut down causally.
        """
        try:
            callback(*args)
        except Exception as exc:
            row = {
                "schema_version": "expert-recorder-callback-error-1.0",
                "callback": kind,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "receipt_monotonic_ns": time.monotonic_ns(),
            }
            with self._callback_error_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
            self.get_logger().error(
                f"rejected {kind}: {row['error_type']}:{row['error']}")

    @staticmethod
    def _stamp(message: Any) -> int:
        return int(message.header.stamp.sec) * 1_000_000_000 + int(message.header.stamp.nanosec)

    def _on_event(self, message: String) -> None:
        # The ROS↔Gazebo bridge can deliver the same event payload twice. An
        # exact duplicate is transport replay, not a second key press; drop it
        # before the strict sequence validator. Any same-sequence payload that
        # differs remains a hard integrity error.
        try:
            raw = json.loads(message.data)
        except json.JSONDecodeError:
            raw = None
        if (isinstance(raw, dict) and self._last_event_payload == raw
                and raw.get("event_seq") == self._event_seq):
            return
        # The Gazebo-to-ROS bridge may deliver an older mirrored payload after
        # a newer one.  A lower source sequence cannot be a new key boundary,
        # so ignore it without changing the current gate. A same-sequence
        # payload that differs is still rejected by the strict parser below.
        if (isinstance(raw, dict) and isinstance(raw.get("event_seq"), int)
                and self._event_seq is not None and raw["event_seq"] < self._event_seq):
            self.get_logger().warning(
                f"dropping stale teleop event seq={raw['event_seq']} after seq={self._event_seq}")
            return
        event = parse_event(message.data, self._event_seq)
        self._event_seq = event["event_seq"]
        self._last_event_payload = event
        # Preserve raw observed keyboard/focus evidence even when it opens no
        # transition.  This is required to certify KEYUP/FOCUS_LOST gates.
        with self._teleop_event_trace_path.open("a", encoding="utf-8") as trace:
            trace.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")
        # Preserve post-terminal key/focus evidence for audit, but do not let
        # releases after the episode boundary alter the closed gate.  They
        # cannot re-arm collection or add a transition.
        if self._terminal_closed or self._identity is None:
            return
        snapshot = self._runtime.apply_key_event(event)
        self._event_snapshots[event["event_seq"]] = snapshot
        # Key events and mirrored commands travel on separate topics.  If a
        # command arrived first, bind it only when its exact source event has
        # subsequently been observed; never substitute a newer key state.
        if (self._latest_command is not None
                and self._latest_command.get("source_key_event_seq") == event["event_seq"]):
            self._latest_command_snapshot = snapshot
            self._latest_command_event_id = f"teleop-event:{event['event_seq']}"

    def _on_episode_event(self, message: String) -> None:
        try:
            event = json.loads(message.data)
            active = self._episodes.apply(event, pending_action=self._runtime.has_pending_action)
            if active is None:
                self._runtime.reset_episode()
                self._identity = None
                self._source_epoch_id = None
                self._minimum_source_timestamp_ns = None
                self._terminal_closed = False
                self._depth_ids.clear()
                self._depth_fingerprints.clear()
                self._pending_observations.clear()
                self._deferred_observations.clear()
                self._observation_fingerprints.clear()
                self._awaiting_result.clear()
                self._results.clear()
                self._autonomous_request = None
                return
            self._identity = {
                "run_id": active.run_id, "episode_id": active.episode_id,
                "scenario_instance_id": active.scenario_instance_id,
                "scenario_source_id": active.scenario_source_id,
                "scenario_family_id": active.scenario_family_id,
                "configuration_hash": active.configuration_hash,
                "source_epoch_id": active.source_epoch_id,
            }
            self._source_epoch_id = active.source_epoch_id
            watermark = event.get("minimum_observation_source_stamp_ns")
            if not isinstance(watermark, int) or watermark < 0:
                raise ValueError("EPISODE_START lacks a valid observation timestamp watermark")
            self._minimum_source_timestamp_ns = watermark
            self._terminal_closed = False
            self._step = 0
            self._autonomous_request = None
        except Exception as exc:
            # An invalid lifecycle payload must not take down the passive
            # recorder.  It is rejected and no transition is added from it.
            self.get_logger().error(
                f"rejected expert lifecycle event: {type(exc).__name__}:{exc}")

    def _on_command(self, message: String) -> None:
        if self._collection_phase != "EXPERT_KEYBOARD":
            return
        try:
            raw = json.loads(message.data)
        except json.JSONDecodeError:
            raw = None
        if (isinstance(raw, dict) and self._last_command_payload == raw
                and raw.get("command_seq") == self._command_seq):
            return
        # Commands are evidence mirrors, not an action authority. Preserve
        # the latest source command when ROS transport reorders an older
        # sequence behind it; never reinterpret that stale delivery as a new
        # expert action. Equal-but-different payloads remain an integrity
        # failure in parse_command.
        if (isinstance(raw, dict) and isinstance(raw.get("command_seq"), int)
                and self._command_seq is not None and raw["command_seq"] < self._command_seq):
            self.get_logger().warning(
                f"dropping stale observed command seq={raw['command_seq']} after seq={self._command_seq}")
            return
        command = parse_command(message.data, self._command_seq)
        self._command_seq = command["command_seq"]
        self._last_command_payload = command
        with self._teleop_command_trace_path.open("a", encoding="utf-8") as trace:
            trace.write(json.dumps(command, sort_keys=True, separators=(",", ":")) + "\n")
        self._latest_command = command
        source_event = command.get("source_key_event_seq")
        self._latest_command_snapshot = self._event_snapshots.get(source_event)
        self._latest_command_event_id = (f"teleop-event:{source_event}"
                                         if self._latest_command_snapshot is not None else None)
        self._observed_command_count += 1
        if self._observed_command_count == 1:
            self.get_logger().info("received first /qbot2e/teleop_observed_commands message")
        # A short physical key press may begin and end between two 15 Hz
        # housekeeping ticks.  The observed nonzero command is the causal
        # evidence, so attempt the same fail-closed opening immediately.  If
        # the first post-ready observation has not arrived yet, the periodic
        # tick remains responsible for retrying the unchanged command.
        self._attempt_open_latest_command(source="command")

    def _on_autonomous_action(self, message: String) -> None:
        if self._collection_phase != "AUTONOMOUS_EXPLORATION":
            return
        action = parse_action(message.data)
        request = self._autonomous_request
        if request is None:
            raise RuntimeError("unsolicited autonomous action")
        if (action["request_sequence"] != request["sequence"]
                or action["observation_source_stamp_ns"] != request["observation_source_stamp_ns"]):
            raise RuntimeError("autonomous action does not answer the outstanding request")
        if self._latest_command is not None and action["sequence"] <= self._latest_command.get("sequence", 0):
            return
        self._latest_command = action
        self._attempt_open_latest_command(source="autonomous_action")

    def _on_depth(self, message: Image) -> None:
        if self._source_epoch_id is None:
            return
        stamp = self._stamp(message)
        if (self._minimum_source_timestamp_ns is not None
                and stamp <= self._minimum_source_timestamp_ns):
            return
        fingerprint = (
            str(message.encoding), int(message.height), int(message.width),
            int(message.step), str(message.header.frame_id), int(message.is_bigendian),
            hashlib.sha256(bytes(message.data)).digest(),
        )
        previous = self._depth_fingerprints.get(stamp)
        if previous is not None:
            if previous == fingerprint:
                self.get_logger().debug(
                    f"dropping duplicate accepted depth frame stamp={stamp}")
                return
            raise ValueError(
                f"conflicting accepted depth frames share source stamp={stamp}")
        self._depth_fingerprints[stamp] = fingerprint
        record = self._capture.add_frame(
            stamp_ns=stamp, encoding=message.encoding, height=int(message.height),
            width=int(message.width), step_bytes=int(message.step),
            frame_id_text=message.header.frame_id, payload=bytes(message.data),
            source_epoch_id=self._source_epoch_id,
            is_bigendian=int(message.is_bigendian))
        self._depth_ids[stamp] = record["raw_depth_frame_id"]
        pending = self._pending_observations.pop(stamp, None)
        if pending is not None:
            self._accept_observation(pending)

    def _on_observation(self, message: QbotObservation) -> None:
        if self._source_epoch_id is None:
            return
        stamp = self._stamp(message)
        if (self._minimum_source_timestamp_ns is not None
                and stamp <= self._minimum_source_timestamp_ns):
            return
        vector = tuple(float(v) for v in message.vector)
        previous = self._observation_fingerprints.get(stamp)
        if previous is not None:
            if previous == vector:
                self.get_logger().debug(
                    f"dropping duplicate source observation stamp={stamp}")
            else:
                self.get_logger().error(
                    f"rejecting conflicting source observation stamp={stamp}")
            return
        self._observation_fingerprints[stamp] = vector
        # ROS delivery order is not global across the depth, observation, and
        # action channels.  A distinct but older observation can arrive after
        # a newer source frame has already been committed to the strict
        # source-time history.  It cannot become a valid successor, so retain
        # neither a capture nor an error that would poison the episode; the
        # chronological accepted stream remains source-true and immutable.
        if (self._runtime.latest is not None
                and stamp < self._runtime.latest.source.timestamp_ns):
            self.get_logger().warning(
                f"dropping stale observation stamp={stamp} after "
                f"{self._runtime.latest.source.timestamp_ns}")
            return
        self._capture.add_observation(stamp_ns=stamp,
                                      vector=list(vector),
                                      frame_id_text=message.header.frame_id,
                                      source_epoch_id=self._source_epoch_id)
        if stamp not in self._depth_ids:
            self._pending_observations[stamp] = message
            return
        self._accept_observation(message)

    def _accept_observation(self, message: QbotObservation, *,
                            authoritative_successor: bool = False) -> None:
        stamp = self._stamp(message)
        if (self._runtime.has_pending_action and stamp in self._results):
            authoritative_successor = True
        if (self._runtime.latest is not None
                and stamp <= self._runtime.latest.source.timestamp_ns):
            # Exact duplicates are handled above; this branch covers a depth
            # frame that arrived first and later completed an observation
            # already superseded by a newer accepted source frame.
            return
        # The authority selects the exact successor timestamp for both
        # collection phases.  ROS does not order observation and result
        # topics together, so retain every post-action frame until that
        # selection is known; otherwise the recorder can bind the action to
        # an earlier frame and reject the authority's later result.
        if ((self._runtime.has_pending_action and not authoritative_successor)
            or (self._collection_phase == "AUTONOMOUS_EXPLORATION"
                and self._autonomous_request is not None)):
            self._deferred_observations[stamp] = message
            self._admit_authoritative_successor()
            return
        measured = self._runtime.add_observation(
            timestamp_ns=stamp, vector=[float(v) for v in message.vector],
            raw_depth_frame_id=self._depth_ids[stamp],
            linear_velocity_mps=float(message.linear_velocity_mps),
            angular_velocity_radps=float(message.angular_velocity_radps),
            goal_distance_m=float(message.goal_distance_m),
            nearest_depth_normalized=float(min(message.depth_sectors)),
            goal_angle_normalized=float(message.goal_angle_normalized))
        if self._runtime.has_pending_action:
            self._awaiting_result[stamp] = measured
            self._try_close(stamp)
        else:
            self._request_autonomous_action()

    def _on_result(self, message: String) -> None:
        result = parse_step_result(message.data)
        stamp = result["observation_source_stamp_ns"]
        self._results[stamp] = result
        # The successor observation may have arrived just before the
        # authority result.  It is retained in the deferred buffer while the
        # first consequence slot is occupied; once the authority names the
        # exact source stamp, admit that frame explicitly and close the same
        # action instead of leaving it pending indefinitely.
        if (self._collection_phase == "EXPERT_KEYBOARD"
                and self._runtime.has_pending_action
                and stamp in self._deferred_observations):
            successor = self._deferred_observations.pop(stamp)
            self._accept_observation(successor, authoritative_successor=True)
        self._try_close(stamp)
        self._admit_authoritative_successor()

    def _admit_authoritative_successor(self) -> None:
        """Admit the authority-selected raw-depth-bound successor frame."""
        if (self._collection_phase != "AUTONOMOUS_EXPLORATION"
                or not self._runtime.has_pending_action
                or self._runtime.action_start_measurement is None):
            return
        start_stamp = self._runtime.action_start_measurement.source.timestamp_ns
        candidates = sorted(
            stamp for stamp in self._results
            if stamp > start_stamp and stamp in self._deferred_observations)
        if not candidates:
            return
        stamp = candidates[0]
        self._accept_observation(
            self._deferred_observations.pop(stamp), authoritative_successor=True)

    def _try_close(self, stamp: int) -> None:
        measured, result = self._awaiting_result.get(stamp), self._results.get(stamp)
        if measured is None or result is None:
            return
        dynamic_evidence = result.get("dynamic_obstacle_evidence")
        if self._dynamic_scene_enabled:
            start = self._runtime.action_start_measurement
            if start is None:
                raise RuntimeError("dynamic transition lacks its source observation")
            validate_transition_evidence(dynamic_evidence, start.source.timestamp_ns,
                                         measured.source.timestamp_ns)
        elif dynamic_evidence is not None:
            raise ValueError("dynamic obstacle evidence received for a static scene")
        row, _ = self._runtime.close_control_tick(
            tick_end_ns=time.monotonic_ns(), consequence=measured,
            reward_total=float(result["reward_total"]),
            reward_components=result["reward_components"],
            terminated=bool(result["terminated"]), truncated=bool(result["truncated"]),
            terminal_reason=str(result["terminal_reason"]),
            dynamic_obstacle_evidence=dynamic_evidence)
        closed = String()
        closed.data = encode_closed_tick(row=row)
        if bool(result["terminated"]) or bool(result["truncated"]):
            self._terminal_closed = True
            if str(result["terminal_reason"]) == "GOAL":
                status = String()
                status.data = json.dumps({
                    "event": "GOAL_REACHED",
                    "run_id": row["run_id"],
                    "episode_id": row["episode_id"],
                    "step_id": row["step_id"],
                    "terminal_reason": "GOAL",
                    "recording": "OFF",
                }, sort_keys=True, separators=(",", ":"))
                self._goal_status_publisher.publish(status)
        self._closed_tick_publisher.publish(closed)
        self._awaiting_result.pop(stamp); self._results.pop(stamp)
        self._step += 1
        self._drain_deferred_observations()

    def _drain_deferred_observations(self) -> None:
        """Admit stored frames only after the pending action is closed."""
        while (not self._runtime.has_pending_action
               and self._autonomous_request is None
               and self._deferred_observations):
            stamp = min(self._deferred_observations)
            self._accept_observation(self._deferred_observations.pop(stamp))

    def _request_autonomous_action(self) -> None:
        if (self._collection_phase != "AUTONOMOUS_EXPLORATION"
                or self._terminal_closed or self._identity is None
                or self._runtime.has_pending_action
                or self._autonomous_request is not None):
            return
        latest = self._runtime.latest
        if latest is None or latest.goal_angle_normalized is None:
            return
        # H9 source history is required even if no shadow actor is available.
        history_length = self._shadow_actor.history_length if self._shadow_actor is not None else 9
        if self._runtime.actor_history(history_length) is None:
            return
        self._autonomous_request_sequence += 1
        request = {
            "sequence": self._autonomous_request_sequence,
            "observation_source_stamp_ns": latest.source.timestamp_ns,
            "goal_angle_normalized": latest.goal_angle_normalized,
        }
        output = String()
        output.data = encode_request(**request)
        self._autonomous_request = request
        self._autonomous_request_publisher.publish(output)

    def _on_tick(self) -> None:
        self._attempt_open_latest_command(source="timer")

    def _attempt_open_latest_command(self, *, source: str) -> None:
        """Open a source-verified action while the expert command is held.

        This method is intentionally invoked both by command arrival and by
        the control timer.  It never publishes motion, and an action still
        requires the keyboard snapshot, identity, raw-depth-bound observation,
        and later authoritative result used by the existing recorder path.
        """
        if self._terminal_closed or self._runtime.has_pending_action or self._latest_command is None:
            return
        command = self._latest_command
        if self._identity is None:
            self._write_open_attempt(command, source, accepted=False,
                                     reason="NO_ACTIVE_EPISODE_IDENTITY")
            return
        command_sequence = command.get("command_seq", command.get("sequence"))
        if not command_sequence_is_unopened(command, self._opened_command_seq):
            return
        if self._collection_phase == "EXPERT_KEYBOARD":
            current_snapshot = self._runtime.core._snapshot
            # A command is eligible only while its exact key state remains
            # active.  A later timer tick may retry an unopened command while
            # its source observation catches up, but must not turn one held
            # command into a stream of duplicate replay transitions.
            if not held_command_is_current(command, current_snapshot,
                                           self._latest_command_snapshot, self._event_seq):
                return
        if self._collection_phase == "AUTONOMOUS_EXPLORATION":
            latest = self._runtime.latest
            action_stamp = int(command["observation_source_stamp_ns"])
            if latest is None or latest.source.timestamp_ns < action_stamp:
                # The action and raw-depth-bound observation travel on
                # different DDS topics. Retain the action and retry after the
                # recorder has accepted its exact source observation.
                return
            if latest.source.timestamp_ns != action_stamp:
                raise RuntimeError(
                    "autonomous action no longer matches the latest source observation")
        actor_evidence: dict[str, Any] = {
            "actor_output_status": "ACTOR_NOT_AVAILABLE",
            "actor_pre_noise_proposal": None,
            "actor_missing_reason": "NO_CHECKPOINT_CONFIGURED",
        }
        if self._shadow_actor is not None:
            history = self._runtime.actor_history(self._shadow_actor.history_length)
            if history is None:
                actor_evidence["actor_missing_reason"] = "NO_HISTORY"
            else:
                proposal = self._shadow_actor.propose(np.asarray(history, dtype=np.float32))
                actor_sources = tuple(self._runtime.core._history)[
                    -self._shadow_actor.history_length:]
                actor_evidence = {
                    "actor_output_status": proposal["actor_output_status"],
                    "actor_pre_noise_proposal": proposal["sim09_normalized_action"],
                    "actor_checkpoint_id": proposal["actor_checkpoint_id"],
                    "actor_call_id": f"{self._identity['source_epoch_id']}:{self._step}",
                    "actor_angular_saturation": proposal["actor_angular_saturation"],
                    "actor_history_source_observation_stamps_ns": [
                        item.timestamp_ns for item in actor_sources],
                    "actor_history_raw_depth_frame_ids": [
                        item.raw_depth_frame_id for item in actor_sources],
                }
        tick_start_ns = time.monotonic_ns()
        identity = {**self._identity, "step_id": self._step}
        opened = self._runtime.open_control_tick(
            tick_start_ns=(int(command["tick_start_ns"])
                           if self._collection_phase == "AUTONOMOUS_EXPLORATION" else tick_start_ns),
            identity=identity,
            normalized_action=(list(command["normalized_action"])
                               if self._collection_phase == "AUTONOMOUS_EXPLORATION"
                               else normalized_command(command, self._linear_max, self._angular_max)),
            command_v_mps=float(command.get("command_v_mps", command.get("linear_x_mps"))),
            command_omega_radps=float(command.get("command_omega_radps", command.get("angular_z_radps"))),
            actor_evidence=actor_evidence,
            action_source_evidence=({
                "schema_version": "reproducible-random-action-source-1.0",
                "mechanism": command["mechanism"],
                "seed": int(command["seed"]),
                "draw_index": int(command["draw_index"]),
                "action_sequence": int(command["sequence"]),
                "request_sequence": int(command["request_sequence"]),
                "observation_source_stamp_ns": int(command["observation_source_stamp_ns"]),
            } if self._collection_phase == "AUTONOMOUS_EXPLORATION" else {
                "schema_version": "held-teleop-command-source-1.0",
                "command_seq": int(command["command_seq"]),
                "transition_sampling": "ONE_PER_NEW_OBSERVED_COMMAND",
                "source_key_event_seq": int(command["source_key_event_seq"]),
                "command_source_timestamp_ns": int(command["timestamp_ns"]),
                "command_clock_domain": str(command["clock_domain"]),
            }),
            evidence_snapshot=self._latest_command_snapshot,
            evidence_key_event_id=self._latest_command_event_id,
            action_interrupted=(self._latest_command_snapshot is not None
                                and self._latest_command_snapshot.expert_eligible
                                and self._runtime.core._snapshot is not None
                                and not self._runtime.core._snapshot.expert_eligible))
        if source == "command" or opened.accepted:
            self._write_open_attempt(command, source, accepted=opened.accepted,
                                     reason=opened.reason)
        if opened.accepted:
            self._opened_command_seq = command_sequence
            if self._collection_phase == "AUTONOMOUS_EXPLORATION":
                self._autonomous_request = None
            latest = self._runtime.latest
            if latest is None or latest.goal_distance_m is None or latest.nearest_depth_normalized is None:
                raise RuntimeError("accepted expert tick lacks Sim09 reward inputs")
            message = String()
            message.data = encode_accepted_tick(
                identity=identity, tick_start_ns=(int(command["tick_start_ns"])
                    if self._collection_phase == "AUTONOMOUS_EXPLORATION" else tick_start_ns),
                observation_source_stamp_ns=latest.source.timestamp_ns,
                goal_distance_m=latest.goal_distance_m,
                nearest_depth_normalized=latest.nearest_depth_normalized)
            self._accepted_tick_publisher.publish(message)

    def _write_open_attempt(self, command: dict[str, Any], source: str, *, accepted: bool,
                            reason: str) -> None:
        """Persist the fail-closed decision behind each command admission.

        This is diagnostic provenance only.  It neither changes the evidence
        gate nor turns a rejected command into a replay transition.
        """
        snapshot = self._latest_command_snapshot
        row = {
            "schema_version": "expert-action-open-attempt-1.0",
            "receipt_monotonic_ns": time.monotonic_ns(),
            "source": source,
            "command_seq": command.get("command_seq"),
            "source_key_event_seq": command.get("source_key_event_seq"),
            "accepted": bool(accepted),
            "reason": reason,
            "identity_bound": self._identity is not None,
            "has_source_observation": self._runtime.latest is not None,
            "key_snapshot_status": None if snapshot is None else snapshot.eligibility_status,
            "key_snapshot_eligible": None if snapshot is None else snapshot.expert_eligible,
        }
        with self._open_attempt_trace_path.open("a", encoding="utf-8") as trace:
            trace.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def main() -> None:
    rclpy.init(); node = ExpertTransitionRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__ == "__main__":
    main()
