#!/usr/bin/env python3
"""Expert input, evidence, transition and collection contracts."""
from __future__ import annotations

if __name__ == "__main__":
    import sys
    from pathlib import Path
    _command = Path(sys.argv[0]).name
    if _command in {"expert_transition_recorder.py", "sim09_expert_step_authority_node.py", "expert_episode_lifecycle_node.py", "teleop_preflight_recorder.py"}:
        from core.expert_collection import recorder_main, authority_main, lifecycle_main, teleop_preflight_main
        if _command == "teleop_preflight_recorder.py":
            teleop_preflight_main()
        elif sys.argv[1:2] == ["--authority"]:
            del sys.argv[1]
            authority_main()
        elif sys.argv[1:2] == ["--lifecycle"]:
            del sys.argv[1]
            lifecycle_main()
        elif _command == "sim09_expert_step_authority_node.py":
            authority_main()
        elif _command == "expert_episode_lifecycle_node.py":
            lifecycle_main()
        else:
            recorder_main()
        raise SystemExit
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Protocol
try:
    from core.episode_manager import ObservedCommandEvidence, KeyGate, ActionTicket, EpisodeHandler, ObservationEvidence
except ModuleNotFoundError as exc:  # The teleop evidence validators also run without ROS.
    if exc.name not in {"std_msgs", "rclpy"}:
        raise
    ObservedCommandEvidence = KeyGate = ActionTicket = EpisodeHandler = ObservationEvidence = None
from core.dataset import UnifiedCollectionStore, AppendOnlyLedger
try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
except ModuleNotFoundError:
    rclpy = None
    Node = object
    String = Any
from core.reward import RewardConfig
from core.reward import depth_collision_guard, evaluate_sim09_step


class EventValidationError(ValueError):
    pass


def parse_event(payload: str, previous_sequence: int | None) -> dict[str, Any]:
    try:
        event = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise EventValidationError("invalid teleop event JSON") from exc
    required = ("event_seq", "event", "key", "clock_domain", "timestamp_ns")
    if not isinstance(event, dict) or any(key not in event for key in required):
        raise EventValidationError("teleop event misses required provenance")
    if not isinstance(event["event_seq"], int) or event["event_seq"] < 1:
        raise EventValidationError("event_seq must be positive integer")
    if previous_sequence is not None and event["event_seq"] <= previous_sequence:
        raise EventValidationError("event_seq is nonmonotonic")
    if event["event"] not in {"KEYDOWN", "KEYUP", "FOCUS_LOST"}:
        raise EventValidationError("unsupported teleop event")
    if not isinstance(event["key"], str) or event["clock_domain"] != "STEADY_MONOTONIC_NS":
        raise EventValidationError("event key/clock is invalid")
    if not isinstance(event["timestamp_ns"], int) or event["timestamp_ns"] < 0:
        raise EventValidationError("event timestamp is invalid")
    return event


def parse_command(payload: str, previous_sequence: int | None) -> dict[str, Any]:
    try:
        command = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise EventValidationError("invalid observed command JSON") from exc
    required = ("command_seq", "clock_domain", "timestamp_ns", "linear_x_mps", "angular_z_radps")
    if not isinstance(command, dict) or any(key not in command for key in required):
        raise EventValidationError("observed command misses required provenance")
    if not isinstance(command["command_seq"], int) or command["command_seq"] < 1:
        raise EventValidationError("command_seq must be positive integer")
    if previous_sequence is not None and command["command_seq"] <= previous_sequence:
        raise EventValidationError("command_seq is nonmonotonic")
    if command["clock_domain"] != "STEADY_MONOTONIC_NS" or not isinstance(command["timestamp_ns"], int):
        raise EventValidationError("observed command clock is invalid")
    if not all(isinstance(command[key], (int, float)) for key in ("linear_x_mps", "angular_z_radps")):
        raise EventValidationError("observed command velocity is invalid")
    if "linear_z_mps" not in command:
        command["linear_z_mps"] = 0.0
    if not isinstance(command["linear_z_mps"], (int, float)):
        raise EventValidationError("observed vertical command velocity is invalid")
    key_sequence = command.get("source_key_event_seq")
    if key_sequence is not None and (
            isinstance(key_sequence, bool) or not isinstance(key_sequence, int)
            or key_sequence < 1):
        raise EventValidationError("source_key_event_seq must be a positive integer when present")
    return command


EVENT_CLOCK = "STEADY_MONOTONIC_NS"


MOVEMENT_KEYS = frozenset({"W", "A", "S", "D"})


KEY_EVENTS = frozenset({"KEYDOWN", "KEYUP"})


@dataclass(frozen=True)
class TeleopEvidenceSnapshot:
    """Immutable eligibility result after one source event."""

    timestamp_ns: int
    last_event: str
    held_movement_keys: tuple[str, ...]
    expert_eligible: bool
    eligibility_status: str


class TeleopEvidenceError(ValueError):
    """Raised for malformed or causally impossible observer evidence."""


@dataclass(frozen=True)
class ExpertStepDecision:
    """Whether a new expert-controlled transition may begin at this tick."""

    accepted: bool
    reason: str
    key_event_id: str | None


class TeleopEvidenceGate:
    """Track only observed movement-key lifecycle boundaries.

    ``FOCUS_LOST`` is an observed abort signal: it clears held keys and closes
    eligibility without claiming that a physical key-up occurred. The accepted
    policy also closes eligibility on an observed ``KEYUP``.
    """

    def __init__(self) -> None:
        self._held_movement_keys: set[str] = set()
        self._last_timestamp_ns: int | None = None
        self._focus_disarmed = False

    def apply_json(self, payload: str) -> TeleopEvidenceSnapshot:
        try:
            event = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise TeleopEvidenceError("invalid teleop event JSON") from exc
        if not isinstance(event, dict):
            raise TeleopEvidenceError("teleop event must be a JSON object")
        return self.apply_event(event)

    def apply_event(self, event: dict[str, Any]) -> TeleopEvidenceSnapshot:
        kind = event.get("event")
        key = event.get("key")
        clock = event.get("clock_domain")
        timestamp = event.get("timestamp_ns")
        if kind not in KEY_EVENTS | {"FOCUS_LOST"}:
            raise TeleopEvidenceError(f"unsupported teleop event: {kind!r}")
        if not isinstance(key, str):
            raise TeleopEvidenceError("teleop event key must be a string")
        if clock != EVENT_CLOCK:
            raise TeleopEvidenceError(f"unexpected event clock: {clock!r}")
        if isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp < 0:
            raise TeleopEvidenceError("teleop event timestamp_ns must be a nonnegative integer")
        if self._last_timestamp_ns is not None and timestamp <= self._last_timestamp_ns:
            raise TeleopEvidenceError("teleop event timestamps must be strictly increasing")
        self._last_timestamp_ns = timestamp

        if kind == "KEYDOWN":
            self._apply_keydown(key)
        elif kind == "KEYUP":
            self._apply_keyup(key)
        else:
            if key:
                raise TeleopEvidenceError("FOCUS_LOST must not name a key")
            self._held_movement_keys.clear()
            self._focus_disarmed = True

        held = tuple(sorted(self._held_movement_keys))
        if held:
            status = "HELD_MOVEMENT_KEY"
        else:
            status = "FOCUS_LOST_DISARMED" if kind == "FOCUS_LOST" else "NO_HELD_MOVEMENT_KEY"
        return TeleopEvidenceSnapshot(
            timestamp_ns=timestamp,
            last_event=kind,
            held_movement_keys=held,
            expert_eligible=bool(held),
            eligibility_status=status,
        )

    def _apply_keydown(self, key: str) -> None:
        if key not in MOVEMENT_KEYS:
            return
        if key in self._held_movement_keys:
            raise TeleopEvidenceError(f"duplicate keydown for held key {key}")
        self._held_movement_keys.add(key)
        self._focus_disarmed = False

    def _apply_keyup(self, key: str) -> None:
        if key not in MOVEMENT_KEYS:
            return
        if key not in self._held_movement_keys and self._focus_disarmed:
            # The physical release may arrive after the focus-loss abort has
            # already made it ineligible. Preserve its source event, but do
            # not resurrect or reject the safely disarmed state.
            return
        if key not in self._held_movement_keys:
            raise TeleopEvidenceError(f"keyup without held key {key}")
        self._held_movement_keys.remove(key)


def decide_expert_step(snapshot: TeleopEvidenceSnapshot, *, tick_start_ns: int,
                       key_event_id: str | None) -> ExpertStepDecision:
    """Gate new expert rows using observed key state, never velocity inference.

    A release/focus event can complete an already-opened action elsewhere, but
    this function never opens a new expert transition after either disarm.
    """
    if tick_start_ns < snapshot.timestamp_ns:
        return ExpertStepDecision(False, "TICK_PRECEDES_LATEST_KEY_EVIDENCE", None)
    if not snapshot.expert_eligible:
        return ExpertStepDecision(False, snapshot.eligibility_status, None)
    if not isinstance(key_event_id, str) or not key_event_id:
        return ExpertStepDecision(False, "MISSING_KEY_EVENT_ID", None)
    return ExpertStepDecision(True, "HELD_MOVEMENT_KEY", key_event_id)


class ObservedCommandTracker:
    def __init__(self, topic: str = "/qbot2e/teleop_observed_commands") -> None:
        if not topic.startswith("/"):
            raise ValueError("observed command topic must be absolute")
        self.topic = topic
        self._last_sequence: int | None = None

    def accept(self, payload: str) -> ObservedCommandEvidence:
        command = parse_command(payload, self._last_sequence)
        self._last_sequence = int(command["command_seq"])
        return ObservedCommandEvidence(
            ref=(f"gz-observed:{self.topic}@{command['timestamp_ns']}"
                 f"#command_seq={command['command_seq']}"),
            sequence=int(command["command_seq"]),
            timestamp_ns=int(command["timestamp_ns"]),
            clock_domain=str(command["clock_domain"]),
            linear_x_mps=float(command["linear_x_mps"]),
            angular_z_radps=float(command["angular_z_radps"]),
        )


class ExpertGateError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExpertGateDecision:
    accepted: bool
    reason: str
    key_gate: KeyGate | None


class EpisodeExpertGate:
    """Monotonic, fail-closed expert authorization state."""

    def __init__(self) -> None:
        self._gate = TeleopEvidenceGate()
        self._last_sequence: int | None = None
        self._snapshot: TeleopEvidenceSnapshot | None = None
        self._active_keydowns: dict[str, tuple[int, str]] = {}

    @property
    def snapshot(self) -> TeleopEvidenceSnapshot | None:
        return self._snapshot

    def accept_payload(self, payload: str) -> TeleopEvidenceSnapshot:
        event = parse_event(payload, self._last_sequence)
        return self.accept_event(event)

    def accept_event(self, event: dict[str, Any]) -> TeleopEvidenceSnapshot:
        sequence = event.get("event_seq")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
            raise ExpertGateError("key event requires positive event_seq")
        if self._last_sequence is not None and sequence <= self._last_sequence:
            raise ExpertGateError("key event sequence is nonmonotonic")
        snapshot = self._gate.apply_event(event)
        kind, key = event["event"], event["key"]
        ref = f"teleop-event:{sequence}@{event['timestamp_ns']}"
        if kind == "FOCUS_LOST":
            self._active_keydowns.clear()
        elif key in MOVEMENT_KEYS and kind == "KEYDOWN":
            self._active_keydowns[key] = (int(event["timestamp_ns"]), ref)
        elif key in MOVEMENT_KEYS and kind == "KEYUP":
            self._active_keydowns.pop(key, None)
        self._last_sequence = sequence
        self._snapshot = snapshot
        return snapshot

    def authorize_interval(self, *, start_stamp_ns: int, end_stamp_ns: int) -> ExpertGateDecision:
        if end_stamp_ns <= start_stamp_ns:
            raise ExpertGateError("invalid expert action interval")
        if self._snapshot is None:
            return ExpertGateDecision(False, "NO_KEY_EVIDENCE", None)
        if not self._snapshot.expert_eligible or not self._active_keydowns:
            return ExpertGateDecision(False, self._snapshot.eligibility_status, None)
        if self._snapshot.timestamp_ns > start_stamp_ns:
            return ExpertGateDecision(False, "ACTION_PRECEDES_LATEST_KEY_EVIDENCE", None)
        latest_down = max(stamp for stamp, _ in self._active_keydowns.values())
        refs = sorted(ref for _, ref in self._active_keydowns.values())
        return ExpertGateDecision(
            True, "HELD_MOVEMENT_KEY",
            KeyGate(ref=";".join(refs), down_stamp_ns=latest_down, up_stamp_ns=None),
        )


@dataclass(frozen=True)
class ExpertActionBinding:
    accepted: bool
    reason: str
    ticket: ActionTicket | None


class EpisodeExpertActionBinder:
    def __init__(self, handler: EpisodeHandler) -> None:
        self.handler = handler
        self.keys = EpisodeExpertGate()
        self.commands = ObservedCommandTracker()

    def accept_key_payload(self, payload: str):
        return self.keys.accept_payload(payload)

    def bind_command_payload(
        self, payload: str, *, requested: tuple[float, float],
        start_stamp_ns: int, end_stamp_ns: int,
    ) -> ExpertActionBinding:
        # Parse command evidence even when disarmed, preserving monotonic source
        # sequence validation while refusing to turn motion into inferred keys.
        observed = self.commands.accept(payload)
        decision = self.keys.authorize_interval(
            start_stamp_ns=start_stamp_ns, end_stamp_ns=end_stamp_ns)
        if not decision.accepted:
            return ExpertActionBinding(False, decision.reason, None)
        ticket = self.handler.issue_observed_action(
            requested=requested, observed=observed,
            start_stamp_ns=start_stamp_ns, end_stamp_ns=end_stamp_ns,
            key_gate=decision.key_gate,
        )
        return ExpertActionBinding(True, decision.reason, ticket)


REQUIRED_IDENTITY = ("run_id", "episode_id", "source_epoch_id",
                     "scenario_instance_id", "scenario_source_id",
                     "scenario_family_id", "configuration_hash")


@dataclass(frozen=True)
class EpisodeBinding:
    run_id: str
    episode_id: int
    source_epoch_id: str
    scenario_instance_id: str
    scenario_source_id: str
    scenario_family_id: str
    configuration_hash: str


class ExpertEpisodeContract:
    def __init__(self) -> None:
        self.active: EpisodeBinding | None = None
        self.last_event_seq = 0
        self.used_epochs: set[str] = set()

    def apply(self, event: dict[str, Any], *, pending_action: bool) -> EpisodeBinding | None:
        sequence = event.get("event_seq")
        if not isinstance(sequence, int) or sequence != self.last_event_seq + 1:
            raise ValueError("episode event_seq must be consecutive")
        kind = event.get("event")
        if kind not in {"EPISODE_START", "EPISODE_END"}:
            raise ValueError("unsupported episode event")
        if pending_action:
            raise ValueError("episode boundary cannot cross a pending expert action")
        missing = [name for name in REQUIRED_IDENTITY if event.get(name) in (None, "")]
        if missing:
            raise ValueError(f"episode event missing identity: {missing}")
        binding = EpisodeBinding(**{name: event[name] for name in REQUIRED_IDENTITY})
        if kind == "EPISODE_START":
            if self.active is not None:
                raise ValueError("cannot start an episode while another is active")
            if binding.source_epoch_id in self.used_epochs:
                raise ValueError("source_epoch_id cannot be reused after reset")
            self.active = binding
            self.used_epochs.add(binding.source_epoch_id)
        else:
            if self.active != binding:
                raise ValueError("episode end identity differs from active episode")
            self.active = None
        self.last_event_seq = sequence
        return self.active


EXPERT_TICK_TOPIC = "/qbot2e/expert_accepted_ticks"


EXPERT_CLOSED_TICK_TOPIC = "/qbot2e/expert_closed_ticks"


def encode_accepted_tick(*, identity: dict[str, Any], tick_start_ns: int,
                         observation_source_stamp_ns: int, goal_distance_m: float,
                         nearest_depth_normalized: float) -> str:
    required = ("run_id", "episode_id", "step_id", "scenario_instance_id",
                "source_epoch_id")
    if any(identity.get(field) in (None, "") for field in required):
        raise ValueError("accepted tick lacks identity")
    if not isinstance(tick_start_ns, int) or tick_start_ns <= 0:
        raise ValueError("accepted tick start must be positive integer")
    if not isinstance(observation_source_stamp_ns, int) or observation_source_stamp_ns <= 0:
        raise ValueError("accepted tick observation stamp must be positive integer")
    values = (goal_distance_m, nearest_depth_normalized)
    if not all(isinstance(value, (int, float)) and math.isfinite(float(value)) for value in values):
        raise ValueError("accepted tick reward inputs must be finite")
    if not 0.0 <= float(nearest_depth_normalized) <= 1.0:
        raise ValueError("nearest normalized depth must lie in [0,1]")
    message = {
        "schema_version": "expert-accepted-tick-1.0",
        **{field: identity[field] for field in required},
        "tick_start_ns": tick_start_ns,
        "clock_domain": "STEADY_MONOTONIC_NS",
        "observation_source_stamp_ns": observation_source_stamp_ns,
        "goal_distance_m": float(goal_distance_m),
        "nearest_depth_normalized": float(nearest_depth_normalized),
    }
    return json.dumps(message, sort_keys=True, separators=(",", ":"))


def parse_accepted_tick(payload: str) -> dict[str, Any]:
    value = json.loads(payload)
    if not isinstance(value, dict) or value.get("schema_version") != "expert-accepted-tick-1.0":
        raise ValueError("unsupported accepted-tick payload")
    # Re-encode for complete validation, while returning the original mapping.
    encode_accepted_tick(
        identity=value, tick_start_ns=value.get("tick_start_ns"),
        observation_source_stamp_ns=value.get("observation_source_stamp_ns"),
        goal_distance_m=value.get("goal_distance_m"),
        nearest_depth_normalized=value.get("nearest_depth_normalized"))
    if value.get("clock_domain") != "STEADY_MONOTONIC_NS":
        raise ValueError("accepted tick uses the wrong clock domain")
    return value


def encode_closed_tick(*, row: dict[str, Any]) -> str:
    required = ("run_id", "episode_id", "step_id", "observation_tp1_source_stamp_ns",
                "terminated", "truncated", "terminal_reason")
    if any(field not in row for field in required):
        raise ValueError("closed tick lacks required result fields")
    terminal = row["terminal_reason"]
    if terminal not in {"GOAL", "COLLISION", "TIMEOUT", "OTHER", "NONE"}:
        raise ValueError("closed tick terminal reason is invalid")
    return json.dumps({"schema_version": "expert-closed-tick-1.0",
                       **{field: row[field] for field in required}},
                      sort_keys=True, separators=(",", ":"))


def parse_closed_tick(payload: str) -> dict[str, Any]:
    value = json.loads(payload)
    if not isinstance(value, dict) or value.get("schema_version") != "expert-closed-tick-1.0":
        raise ValueError("unsupported closed-tick payload")
    encode_closed_tick(row=value)
    return value


_TERMINAL_REASON = {
    "RUNNING": "NONE", "GOAL": "GOAL", "COLLISION": "COLLISION",
    "TIMEOUT": "TIMEOUT", "ABORTED": "OTHER", "ERROR": "OTHER",
}


EPISODE_EVENT_TOPIC = "/qbot2e/expert_episode_events"


STEP_RESULT_TOPIC = "/qbot2e/expert_step_results"


class _RosPublisher(Protocol):
    def publish(self, message: Any) -> None:
        ...


@dataclass(frozen=True)
class ExpertRecorderIdentity:
    run_id: str
    episode_id: int
    source_epoch_id: str
    scenario_instance_id: str
    scenario_source_id: str
    scenario_family_id: str
    configuration_hash: str

    def as_message(self, *, event: str, event_seq: int) -> dict[str, Any]:
        if event not in {"EPISODE_START", "EPISODE_END"}:
            raise ValueError("unsupported recorder episode event")
        if self.episode_id < 1:
            raise ValueError("episode_id must be positive")
        if event_seq < 1:
            raise ValueError("event_seq must be positive")
        message = {"event": event, "event_seq": event_seq}
        message.update(self.__dict__)
        if not all(isinstance(value, str) and value for name, value in message.items()
                   if name not in {"event_seq", "episode_id"}):
            raise ValueError("expert recorder identity fields must be nonempty strings")
        return message


class ExpertRecorderPublisher:
    """Serialize existing handler facts onto the two passive-recorder topics."""

    def __init__(self, *, episode_publish: Callable[[str], None], result_publish: Callable[[str], None],
                 identity: ExpertRecorderIdentity) -> None:
        self._episode_publish = episode_publish
        self._result_publish = result_publish
        self.identity = identity
        self._event_seq = 0
        self._started = False
        self._ended = False

    def publish_start(self) -> dict[str, Any]:
        if self._started or self._ended:
            raise RuntimeError("expert recorder episode is already started or closed")
        self._event_seq += 1
        message = self.identity.as_message(event="EPISODE_START", event_seq=self._event_seq)
        self._episode_publish(json.dumps(message, sort_keys=True, separators=(",", ":")))
        self._started = True
        return message

    def publish_step_result(self, committed_row: dict[str, Any]) -> dict[str, Any]:
        if not self._started or self._ended:
            raise RuntimeError("step result requires an active expert recorder episode")
        if committed_row.get("run_id") != self.identity.run_id:
            raise ValueError("committed row run_id differs from publisher identity")
        stamp = committed_row.get("next_obs_source_stamp_ns")
        if not isinstance(stamp, int) or stamp <= 0:
            raise ValueError("committed row lacks a positive successor source timestamp")
        outcome = str(committed_row.get("outcome", "RUNNING"))
        if outcome not in _TERMINAL_REASON:
            raise ValueError(f"unsupported handler outcome={outcome!r}")
        reward = committed_row.get("reward_total")
        if (not isinstance(reward, (int, float))
                or not math.isfinite(float(reward))):
            raise ValueError("committed row lacks authoritative finite reward_total")
        components = committed_row.get("reward_components")
        if not isinstance(components, dict):
            raise ValueError("committed row lacks authoritative reward_components")
        message = {
            "observation_source_stamp_ns": stamp,
            "reward_total": float(reward),
            "reward_components": components,
            "terminated": bool(committed_row.get("terminated")),
            "truncated": bool(committed_row.get("truncated")),
            "terminal_reason": _TERMINAL_REASON[outcome],
        }
        self._result_publish(json.dumps(message, sort_keys=True, separators=(",", ":")))
        return message

    def publish_end(self) -> dict[str, Any]:
        if not self._started or self._ended:
            raise RuntimeError("expert recorder end requires one active episode")
        self._event_seq += 1
        message = self.identity.as_message(event="EPISODE_END", event_seq=self._event_seq)
        self._episode_publish(json.dumps(message, sort_keys=True, separators=(",", ":")))
        self._ended = True
        return message


class ExpertRecorderRosTopics:
    """Bind the pure contract publisher to the recorder's two ROS topics.

    This small layer deliberately has no subscriptions and no timers.  The
    authoritative episode host must call ``publish_start``,
    ``publish_step_result`` and ``publish_end`` at its own lifecycle points;
    therefore this adapter cannot create actions, commands, rewards, or a
    terminal outcome on its own.
    """

    def __init__(self, *, episode_publisher: _RosPublisher,
                 result_publisher: _RosPublisher, identity: ExpertRecorderIdentity,
                 message_type: Callable[[], Any] = String) -> None:
        if message_type is Any:
            raise RuntimeError("source ROS 2 before binding recorder publishers")
        self._message_type = message_type
        self._episode_publisher = episode_publisher
        self._result_publisher = result_publisher
        self._contract = ExpertRecorderPublisher(
            episode_publish=self._publish_episode,
            result_publish=self._publish_result,
            identity=identity,
        )
        self.identity = identity

    def _message(self, payload: str) -> Any:
        message = self._message_type()
        message.data = payload
        return message

    def _publish_episode(self, payload: str) -> None:
        self._episode_publisher.publish(self._message(payload))

    def _publish_result(self, payload: str) -> None:
        self._result_publisher.publish(self._message(payload))

    def publish_start(self) -> dict[str, Any]:
        return self._contract.publish_start()

    def publish_step_result(self, committed_row: dict[str, Any]) -> dict[str, Any]:
        return self._contract.publish_step_result(committed_row)

    def publish_end(self) -> dict[str, Any]:
        return self._contract.publish_end()


class ExpertRecorderRosPublisher(Node):
    """ROS 2 publisher endpoint for an existing authoritative episode host.

    Construct it in the host that owns ``EpisodeHandler``; this class exposes
    no control loop and cannot be used as a replacement episode manager.
    """

    def __init__(self, *, identity: ExpertRecorderIdentity,
                 episode_topic: str = EPISODE_EVENT_TOPIC,
                 result_topic: str = STEP_RESULT_TOPIC) -> None:
        if rclpy is None:
            raise RuntimeError("source ROS 2 before creating recorder publishers")
        super().__init__("qbot2e_expert_recorder_publishers")
        self._topics = ExpertRecorderRosTopics(
            episode_publisher=self.create_publisher(String, episode_topic, 10),
            result_publisher=self.create_publisher(String, result_topic, 50),
            identity=identity,
        )
        self.identity = identity

    def publish_start(self) -> dict[str, Any]:
        return self._topics.publish_start()

    def publish_step_result(self, committed_row: dict[str, Any]) -> dict[str, Any]:
        return self._topics.publish_step_result(committed_row)

    def publish_end(self) -> dict[str, Any]:
        return self._topics.publish_end()


class ExpertEpisodeRecorderBridge:
    """Publish only after the existing handler has committed each lifecycle fact.

    This class never calls the handler's start, action, reward, or end methods.
    A ROS session host must call the bridge after its own successful handler
    operation, keeping the handler as the only lifecycle authority.
    """

    def __init__(self, *, handler: Any, publisher: Any) -> None:
        self._handler = handler
        self._publisher = publisher
        expected = self.identity_from_handler(handler)
        if getattr(publisher, "identity", None) != expected:
            raise ValueError("publisher identity must exactly match bound handler identity")
        self._started = False
        self._ended = False

    @staticmethod
    def identity_from_handler(handler: Any) -> ExpertRecorderIdentity:
        ready = getattr(handler, "ready", None)
        run_id = getattr(handler, "run_id", None)
        if getattr(handler, "controller_source", None) != "EXPERT":
            raise ValueError("recorder bridge only permits EXPERT handler sessions")
        values = (run_id, getattr(ready, "clock_epoch_id", None),
                  getattr(ready, "scenario_instance_id", None),
                  getattr(ready, "scenario_source_id", None),
                  getattr(ready, "scenario_family_id", None),
                  getattr(ready, "configuration_hash", None))
        if not all(isinstance(value, str) and value for value in values):
            raise ValueError("handler lacks authoritative recorder identity fields")
        # EpisodeHandler owns exactly one episode within its run directory.
        return ExpertRecorderIdentity(
            run_id=run_id, episode_id=1, source_epoch_id=ready.clock_epoch_id,
            scenario_instance_id=ready.scenario_instance_id,
            scenario_source_id=ready.scenario_source_id,
            scenario_family_id=ready.scenario_family_id,
            configuration_hash=ready.configuration_hash,
        )

    def publish_started_after_handler(self) -> dict[str, Any]:
        if self._started or self._ended:
            raise RuntimeError("handler recorder bridge episode is already started or closed")
        if getattr(getattr(self._handler, "state", None), "value", None) != "RUNNING":
            raise RuntimeError("handler must be RUNNING before recorder start publication")
        self._started = True
        return self._publisher.publish_start()

    def publish_committed_after_handler(self, committed_row: dict[str, Any]) -> dict[str, Any]:
        if not self._started or self._ended:
            raise RuntimeError("committed publication requires a started recorder bridge")
        if committed_row.get("run_id") != getattr(self._handler, "run_id", None):
            raise ValueError("committed row does not belong to bound handler run")
        return self._publisher.publish_step_result(committed_row)

    def publish_ended_after_handler(self) -> dict[str, Any]:
        if not self._started or self._ended:
            raise RuntimeError("handler recorder bridge end requires one active episode")
        if getattr(getattr(self._handler, "state", None), "value", None) != "CLOSED":
            raise RuntimeError("handler must be CLOSED before recorder end publication")
        self._ended = True
        return self._publisher.publish_end()


class ExpertTransitionError(ValueError):
    pass


@dataclass(frozen=True)
class SourceObservation:
    timestamp_ns: int
    vector: tuple[float, ...]
    raw_depth_frame_id: str


@dataclass(frozen=True)
class OpenResult:
    accepted: bool
    reason: str


def _vector(value: Any, length: int, field: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ExpertTransitionError(f"{field} must contain exactly {length} values")
    try:
        result = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ExpertTransitionError(f"{field} contains a nonnumeric value") from exc
    if not all(math.isfinite(item) for item in result):
        raise ExpertTransitionError(f"{field} contains a non-finite value")
    return result


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ExpertTransitionError(f"{field} must be finite")
    return float(value)


class ExpertTransitionCore:
    """Gate and assemble immediate one-step expert rows from source evidence."""

    def __init__(self, *, maximum_history_length: int = 18,
                 collection_phase: str = "EXPERT_KEYBOARD") -> None:
        if maximum_history_length <= 0:
            raise ValueError("maximum_history_length must be positive")
        self.maximum_history_length = maximum_history_length
        if collection_phase not in {"EXPERT_KEYBOARD", "AUTONOMOUS_EXPLORATION"}:
            raise ValueError("unsupported collection_phase")
        self.collection_phase = collection_phase
        self._gate = TeleopEvidenceGate()
        self._snapshot: TeleopEvidenceSnapshot | None = None
        self._latest_key_event_id: str | None = None
        self._history: deque[SourceObservation] = deque(maxlen=maximum_history_length)
        self._pending: dict[str, Any] | None = None
        self._last_observation_stamp: int | None = None

    @property
    def has_pending_action(self) -> bool:
        return self._pending is not None

    @property
    def awaits_first_consequence(self) -> bool:
        """Whether the open action still needs its immediate successor."""
        return self._pending is not None and self._pending["first_consequence"] is None

    def apply_key_event(self, event: dict[str, Any]) -> TeleopEvidenceSnapshot:
        snapshot = self._gate.apply_event(event)
        sequence = event.get("event_seq")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
            raise ExpertTransitionError("key event requires a positive event_seq")
        self._snapshot = snapshot
        self._latest_key_event_id = f"teleop-event:{sequence}"
        if self._pending is not None and not snapshot.expert_eligible:
            self._pending["action_interrupted"] = True
            self._pending["interrupting_key_event_id"] = self._latest_key_event_id
            self._pending["interrupt_reason"] = snapshot.eligibility_status
        return snapshot

    def add_observation(self, *, timestamp_ns: int, vector: list[float] | tuple[float, ...],
                        raw_depth_frame_id: str) -> SourceObservation:
        if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, int) or timestamp_ns < 0:
            raise ExpertTransitionError("observation timestamp must be a nonnegative integer")
        if self._last_observation_stamp is not None and timestamp_ns <= self._last_observation_stamp:
            raise ExpertTransitionError("observation timestamps must be strictly increasing")
        if not isinstance(raw_depth_frame_id, str) or not raw_depth_frame_id:
            raise ExpertTransitionError("observation requires an exact raw-depth frame identity")
        observation = SourceObservation(timestamp_ns, _vector(vector, 22, "observation"), raw_depth_frame_id)
        if self._pending is not None:
            if self._pending["first_consequence"] is not None:
                raise ExpertTransitionError("pending action must close on the first following observation")
            self._pending["first_consequence"] = observation
        self._history.append(observation)
        self._last_observation_stamp = timestamp_ns
        return observation

    def open_action(self, *, tick_start_ns: int, identity: dict[str, Any],
                    normalized_action: list[float] | tuple[float, ...], command_v_mps: float,
                    command_omega_radps: float, actor_evidence: dict[str, Any],
                    action_source_evidence: dict[str, Any] | None = None,
                    evidence_snapshot: TeleopEvidenceSnapshot | None = None,
                    evidence_key_event_id: str | None = None,
                    action_interrupted: bool = False) -> OpenResult:
        if self._pending is not None:
            raise ExpertTransitionError("cannot open a second expert action before closing the first")
        if isinstance(tick_start_ns, bool) or not isinstance(tick_start_ns, int) or tick_start_ns < 0:
            raise ExpertTransitionError("tick_start_ns must be a nonnegative integer")
        snapshot = evidence_snapshot or self._snapshot
        key_event_id = evidence_key_event_id or self._latest_key_event_id
        if self.collection_phase == "EXPERT_KEYBOARD":
            if snapshot is None:
                return OpenResult(False, "NO_KEY_EVIDENCE")
            decision = decide_expert_step(
                snapshot, tick_start_ns=tick_start_ns, key_event_id=key_event_id
            )
            if not decision.accepted:
                return OpenResult(False, decision.reason)
            accepted_key_event_id = decision.key_event_id
            held_keys = list(snapshot.held_movement_keys)
        else:
            accepted_key_event_id = None
            held_keys = []
        if not self._history:
            return OpenResult(False, "NO_SOURCE_OBSERVATION")
        required_identity = (
            "run_id", "episode_id", "step_id", "scenario_instance_id",
            "scenario_source_id", "scenario_family_id", "configuration_hash",
            "source_epoch_id",
        )
        missing = [field for field in required_identity if identity.get(field) in (None, "")]
        if missing:
            raise ExpertTransitionError(f"missing expert action identity: {missing}")
        status = actor_evidence.get("actor_output_status")
        if status in {"SHADOW_FROZEN_ACTOR", "LIVE_ACTOR_PRE_NOISE"}:
            proposal = _vector(actor_evidence.get("actor_pre_noise_proposal"), 2, "actor_pre_noise_proposal")
            checkpoint = actor_evidence.get("actor_checkpoint_id")
            call_id = actor_evidence.get("actor_call_id")
            if not all(isinstance(value, str) and value for value in (checkpoint, call_id)):
                raise ExpertTransitionError("shadow actor requires checkpoint and call identities")
            actor_missing_reason = None
        elif status == "ACTOR_NOT_AVAILABLE":
            if actor_evidence.get("actor_pre_noise_proposal") is not None:
                raise ExpertTransitionError("unavailable actor cannot contain a proposal")
            reason = actor_evidence.get("actor_missing_reason")
            if not isinstance(reason, str) or not reason:
                raise ExpertTransitionError("unavailable actor requires an explicit reason")
            proposal, actor_missing_reason = None, reason
        else:
            raise ExpertTransitionError("expert actions require shadow actor evidence or explicit unavailability")

        observation = self._history[-1]
        history_t = tuple(self._history)
        source_evidence = None if action_source_evidence is None else dict(action_source_evidence)
        self._pending = {
            **identity,
            "tick_start_ns": tick_start_ns,
            "observation_t": observation,
            "history_t": history_t,
            "normalized_action": _vector(normalized_action, 2, "normalized_action"),
            "command_v_mps": _finite(command_v_mps, "command_v_mps"),
            "command_omega_radps": _finite(command_omega_radps, "command_omega_radps"),
            "key_event_id": accepted_key_event_id,
            "held_movement_keys": held_keys,
            "actor_output_status": status,
            "actor_pre_noise_proposal": None if proposal is None else list(proposal),
            "actor_checkpoint_id": actor_evidence.get("actor_checkpoint_id"),
            "actor_call_id": actor_evidence.get("actor_call_id"),
            "actor_missing_reason": actor_missing_reason,
            "actor_angular_saturation": actor_evidence.get("actor_angular_saturation"),
            "actor_history_source_observation_stamps_ns":
                actor_evidence.get("actor_history_source_observation_stamps_ns"),
            "actor_history_raw_depth_frame_ids":
                actor_evidence.get("actor_history_raw_depth_frame_ids"),
            "action_source_evidence": source_evidence,
            "action_interrupted": bool(action_interrupted),
            "interrupting_key_event_id": None,
            "interrupt_reason": None,
            "first_consequence": None,
        }
        return OpenResult(True, "HELD_MOVEMENT_KEY" if self.collection_phase == "EXPERT_KEYBOARD"
                          else "AUTONOMOUS_ACTION_SOURCE_VERIFIED")

    def close_action(self, *, tick_end_ns: int, consequence: SourceObservation,
                     measured_v_mps: float, measured_omega_radps: float,
                     reward_total: float, reward_components: dict[str, Any] | None,
                     terminated: bool, truncated: bool, terminal_reason: str,
                     measured_linear_acceleration_mps2: float | None = None,
                     measured_angular_acceleration_radps2: float | None = None) -> dict[str, Any]:
        if self._pending is None:
            raise ExpertTransitionError("no expert action is open")
        pending = self._pending
        if consequence is not pending["first_consequence"] or consequence is not self._history[-1]:
            raise ExpertTransitionError("consequence must be the first following source observation")
        if consequence.timestamp_ns <= pending["observation_t"].timestamp_ns:
            raise ExpertTransitionError("consequence is not the immediate later observation")
        if not isinstance(tick_end_ns, int) or tick_end_ns <= pending["tick_start_ns"]:
            raise ExpertTransitionError("control interval must be positive")
        if terminal_reason not in {"GOAL", "COLLISION", "TIMEOUT", "OTHER", "NONE"}:
            raise ExpertTransitionError("invalid terminal reason")
        history_tp1 = tuple(self._history)
        if history_tp1[-1] != consequence:
            raise ExpertTransitionError("next history does not end at consequence")
        history_t = pending["history_t"]
        row = {
            "schema_version": "unified-level-a-1.0",
            "ledger_row_id": f"{pending['run_id']}:{pending['episode_id']}:{pending['step_id']}",
            "run_id": pending["run_id"],
            "episode_id": pending["episode_id"],
            "step_id": pending["step_id"],
            "scenario_instance_id": pending["scenario_instance_id"],
            "scenario_source_id": pending["scenario_source_id"],
            "scenario_family_id": pending["scenario_family_id"],
            "configuration_hash": pending["configuration_hash"],
            "source_epoch_id": pending["source_epoch_id"],
            "collection_phase": self.collection_phase,
            "command_source": ("GAZEBO_HARMONIC_GUI_TELEOP"
                               if self.collection_phase == "EXPERT_KEYBOARD"
                               else "REPRODUCIBLE_RANDOM_EXPLORATION"),
            "control_mode": self.collection_phase,
            "clock_id": "STEADY_MONOTONIC_NS",
            "control_tick_start_ns": pending["tick_start_ns"],
            "control_tick_end_ns": tick_end_ns,
            "observation_t": list(pending["observation_t"].vector),
            "observation_tp1": list(consequence.vector),
            "observation_t_source_stamp_ns": pending["observation_t"].timestamp_ns,
            "observation_tp1_source_stamp_ns": consequence.timestamp_ns,
            "normalized_action_executed": list(pending["normalized_action"]),
            "command_v_mps": pending["command_v_mps"],
            "command_omega_radps": pending["command_omega_radps"],
            "measured_v_mps": _finite(measured_v_mps, "measured_v_mps"),
            "measured_omega_radps": _finite(measured_omega_radps, "measured_omega_radps"),
            "measured_linear_acceleration_mps2": (
                None if measured_linear_acceleration_mps2 is None else
                _finite(measured_linear_acceleration_mps2, "measured_linear_acceleration_mps2")
            ),
            "measured_angular_acceleration_radps2": (
                None if measured_angular_acceleration_radps2 is None else
                _finite(measured_angular_acceleration_radps2, "measured_angular_acceleration_radps2")
            ),
            "measured_acceleration_status": (
                "DERIVED_FROM_CONSECUTIVE_SOURCE_TIMESTAMPS"
                if measured_linear_acceleration_mps2 is not None
                and measured_angular_acceleration_radps2 is not None
                else "UNAVAILABLE"
            ),
            "reward_total": _finite(reward_total, "reward_total"),
            "reward_components": reward_components,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "terminal_reason": terminal_reason,
            "keyboard_pressed": self.collection_phase == "EXPERT_KEYBOARD",
            "key_event_id": pending["key_event_id"],
            "held_movement_keys_at_action": pending["held_movement_keys"],
            "action_interrupted": pending["action_interrupted"],
            "interrupting_key_event_id": pending["interrupting_key_event_id"],
            "interrupt_reason": pending["interrupt_reason"],
            "actor_output_status": pending["actor_output_status"],
            "actor_pre_noise_proposal": pending["actor_pre_noise_proposal"],
            "actor_checkpoint_id": pending["actor_checkpoint_id"],
            "actor_call_id": pending["actor_call_id"],
            "actor_missing_reason": pending["actor_missing_reason"],
            "actor_angular_saturation": pending["actor_angular_saturation"],
            "actor_history_source_observation_stamps_ns":
                pending["actor_history_source_observation_stamps_ns"],
            "actor_history_raw_depth_frame_ids":
                pending["actor_history_raw_depth_frame_ids"],
            "action_source_evidence": pending["action_source_evidence"],
            "raw_depth_frame_id_t": pending["observation_t"].raw_depth_frame_id,
            "raw_depth_frame_id_tp1": consequence.raw_depth_frame_id,
            "history_source_observation_stamps_ns": [item.timestamp_ns for item in history_t],
            "history_source_ref": {
                "status": "SOURCE_TRUE",
                "maximum_history_length": self.maximum_history_length,
                "history_t_observation_stamps_ns": [item.timestamp_ns for item in history_t],
                "history_tp1_observation_stamps_ns": [item.timestamp_ns for item in history_tp1],
                "history_t_raw_depth_frame_ids": [item.raw_depth_frame_id for item in history_t],
                "history_tp1_raw_depth_frame_ids": [item.raw_depth_frame_id for item in history_tp1],
                "history_t_observations": [list(item.vector) for item in history_t],
                "history_tp1_observations": [list(item.vector) for item in history_tp1],
            },
        }
        self._pending = None
        return row


@dataclass(frozen=True)
class MeasuredObservation:
    source: SourceObservation
    linear_velocity_mps: float
    angular_velocity_radps: float
    goal_distance_m: float | None = None
    nearest_depth_normalized: float | None = None
    goal_angle_normalized: float | None = None


class ExpertRecorderRuntime:
    def __init__(self, root: Path, *, maximum_history_length: int = 18,
                 collection_phase: str = "EXPERT_KEYBOARD") -> None:
        self.collection_phase = collection_phase
        self.core = ExpertTransitionCore(maximum_history_length=maximum_history_length,
                                         collection_phase=collection_phase)
        self.store = UnifiedCollectionStore(root)
        self.latest: MeasuredObservation | None = None
        self.action_start_measurement: MeasuredObservation | None = None

    @property
    def has_pending_action(self) -> bool:
        return self.core.has_pending_action

    @property
    def awaits_first_consequence(self) -> bool:
        """Expose the one successor observation required to close an action."""
        return self.core.awaits_first_consequence

    def actor_history(self, history_length: int) -> list[list[float]] | None:
        """Return the latest complete source-true history for a shadow actor."""
        if history_length <= 0:
            raise ValueError("history_length must be positive")
        history = tuple(self.core._history)
        if len(history) < history_length:
            return None
        return [list(item.vector) for item in history[-history_length:]]

    def apply_key_event(self, event: dict[str, Any]):
        return self.core.apply_key_event(event)

    def add_observation(self, *, timestamp_ns: int, vector: list[float],
                        raw_depth_frame_id: str, linear_velocity_mps: float,
                        angular_velocity_radps: float, goal_distance_m: float | None = None,
                        nearest_depth_normalized: float | None = None,
                        goal_angle_normalized: float | None = None) -> MeasuredObservation:
        if not all(math.isfinite(float(v)) for v in (linear_velocity_mps, angular_velocity_radps)):
            raise ValueError("measured velocities must be finite")
        source = self.core.add_observation(
            timestamp_ns=timestamp_ns, vector=vector,
            raw_depth_frame_id=raw_depth_frame_id,
        )
        measured = MeasuredObservation(
            source, float(linear_velocity_mps), float(angular_velocity_radps),
            None if goal_distance_m is None else float(goal_distance_m),
            None if nearest_depth_normalized is None else float(nearest_depth_normalized),
            None if goal_angle_normalized is None else float(goal_angle_normalized),
        )
        self.latest = measured
        return measured

    def open_control_tick(self, *, tick_start_ns: int, identity: dict[str, Any],
                          normalized_action: list[float], command_v_mps: float,
                          command_omega_radps: float,
                          actor_evidence: dict[str, Any],
                          action_source_evidence: dict[str, Any] | None = None,
                          evidence_snapshot: Any = None,
                          evidence_key_event_id: str | None = None,
                          action_interrupted: bool = False) -> OpenResult:
        result = self.core.open_action(
            tick_start_ns=tick_start_ns, identity=identity,
            normalized_action=normalized_action, command_v_mps=command_v_mps,
            command_omega_radps=command_omega_radps, actor_evidence=actor_evidence,
            action_source_evidence=action_source_evidence,
            evidence_snapshot=evidence_snapshot,
            evidence_key_event_id=evidence_key_event_id,
            action_interrupted=action_interrupted,
        )
        if result.accepted:
            if self.latest is None:
                raise RuntimeError("accepted action lacks a measured source observation")
            self.action_start_measurement = self.latest
        return result

    def close_control_tick(self, *, tick_end_ns: int, consequence: MeasuredObservation,
                           reward_total: float, reward_components: dict[str, Any] | None,
                           terminated: bool, truncated: bool,
                           terminal_reason: str,
                           dynamic_obstacle_evidence: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        start = self.action_start_measurement
        if start is None:
            raise RuntimeError("no accepted expert action measurement")
        elapsed = (consequence.source.timestamp_ns - start.source.timestamp_ns) / 1e9
        if elapsed <= 0.0:
            raise ValueError("acceleration requires increasing source timestamps")
        linear_acceleration = (
            consequence.linear_velocity_mps - start.linear_velocity_mps
        ) / elapsed
        angular_acceleration = (
            consequence.angular_velocity_radps - start.angular_velocity_radps
        ) / elapsed
        row = self.core.close_action(
            tick_end_ns=tick_end_ns, consequence=consequence.source,
            measured_v_mps=consequence.linear_velocity_mps,
            measured_omega_radps=consequence.angular_velocity_radps,
            measured_linear_acceleration_mps2=linear_acceleration,
            measured_angular_acceleration_radps2=angular_acceleration,
            reward_total=reward_total, reward_components=reward_components,
            terminated=terminated, truncated=truncated,
            terminal_reason=terminal_reason,
        )
        if dynamic_obstacle_evidence is not None:
            row["dynamic_obstacle_evidence"] = dynamic_obstacle_evidence
        self.action_start_measurement = None
        return self.store.append(row)

    def reset_episode(self) -> None:
        if self.core.has_pending_action:
            raise RuntimeError("cannot reset while an expert action awaits its consequence")
        maximum = self.core.maximum_history_length
        self.core = ExpertTransitionCore(maximum_history_length=maximum,
                                         collection_phase=self.collection_phase)
        self.latest = None
        self.action_start_measurement = None


class ExpertEpisodeSession:
    """One strict expert session; motion and reward authority stay outside."""

    def __init__(self, *, handler: EpisodeHandler, recorder: ExpertEpisodeRecorderBridge) -> None:
        if handler.controller_source != "EXPERT":
            raise ValueError("expert session requires an EXPERT EpisodeHandler")
        self.handler = handler
        self.recorder = recorder
        self.actions = EpisodeExpertActionBinder(handler)
        self._started = False
        self._closed = False

    def start_after_fresh_observation(self, observation: ObservationEvidence) -> None:
        if self._started or self._closed:
            raise RuntimeError("expert session is already started or closed")
        self.handler.add_initial_observation(observation)
        self.recorder.publish_started_after_handler()
        self._started = True

    def accept_key_event(self, payload: str) -> Any:
        if self._closed:
            raise RuntimeError("expert session is closed")
        return self.actions.accept_key_payload(payload)

    def bind_observed_command(self, payload: str, *, requested: tuple[float, float],
                              start_stamp_ns: int, end_stamp_ns: int) -> ExpertActionBinding:
        if not self._started or self._closed:
            raise RuntimeError("expert session is not running")
        return self.actions.bind_command_payload(
            payload, requested=requested, start_stamp_ns=start_stamp_ns,
            end_stamp_ns=end_stamp_ns)

    def complete_authoritative_step(
        self, successor: ObservationEvidence, *, reward_total: float,
        reward_components: dict[str, float], terminated: bool = False,
        truncated: bool = False, outcome: str = "RUNNING", **kwargs: Any,
    ) -> dict[str, Any]:
        """Commit only a result produced by the external reward authority."""
        if not self._started or self._closed:
            raise RuntimeError("expert session is not running")
        row = self.handler.complete_action(
            successor, reward_total=reward_total, reward_components=reward_components,
            terminated=terminated, truncated=truncated, outcome=outcome, **kwargs)
        self.recorder.publish_committed_after_handler(row)
        if self.handler.state.value == "CLOSED":
            self.recorder.publish_ended_after_handler()
            self._closed = True
        return row

    def abort(self, reason: str) -> dict[str, Any]:
        if not self._started or self._closed:
            raise RuntimeError("expert session is not running")
        end = self.handler.abort(reason)
        self.recorder.publish_ended_after_handler()
        self._closed = True
        return end


@dataclass(frozen=True)
class Sim09ExpertAuthorityConfig:
    goal_threshold_m: float
    maximum_episode_steps: int
    reward_config: RewardConfig
    step_penalty: float
    reward_scale: float
    depth_near_range_m: float
    depth_far_range_m: float
    static_collision_distance_m: float
    static_safe_distance_m: float
    static_proximity_max_penalty: float


@dataclass(frozen=True)
class SuccessorEvidence:
    """One source-stamped observation retained across ROS topic reordering."""

    observation_source_stamp_ns: int
    goal_distance_m: float
    nearest_depth_normalized: float
    collision: bool


class SuccessorEvidenceBuffer:
    """Keep recent source facts so tick and observation topics need not race."""

    def __init__(self, maximum_entries: int = 128) -> None:
        if maximum_entries <= 0:
            raise ValueError("maximum_entries must be positive")
        self._maximum_entries = maximum_entries
        self._entries: dict[int, SuccessorEvidence] = {}

    def reset(self) -> None:
        self._entries.clear()

    def add(self, evidence: SuccessorEvidence) -> bool:
        """Store one source observation and report whether it was new.

        Collision is arrival-interval evidence, not an attribute of the raw
        source observation.  A transport replay of an already stored source
        frame can therefore legitimately arrive after a contact callback has
        set its collision flag.  Deduplicate that replay without consuming the
        flag; it belongs to the next genuinely newer source frame.
        """
        existing = self._entries.get(evidence.observation_source_stamp_ns)
        if existing is not None:
            if (evidence.goal_distance_m != existing.goal_distance_m
                    or evidence.nearest_depth_normalized
                    != existing.nearest_depth_normalized):
                raise ValueError(
                    "conflicting source observation timestamp "
                    f"stamp={evidence.observation_source_stamp_ns} "
                    f"existing=(goal={existing.goal_distance_m:.9g},"
                    f"nearest={existing.nearest_depth_normalized:.9g}) "
                    f"incoming=(goal={evidence.goal_distance_m:.9g},"
                    f"nearest={evidence.nearest_depth_normalized:.9g})")
            return False
        self._entries[evidence.observation_source_stamp_ns] = evidence
        if len(self._entries) > self._maximum_entries:
            del self._entries[min(self._entries)]
        return True

    def first_strictly_after(self, stamp_ns: int) -> SuccessorEvidence | None:
        eligible = [key for key in self._entries if key > stamp_ns]
        return None if not eligible else self._entries[min(eligible)]


class Sim09ExpertTickAuthority:
    """Match an accepted tick to exactly its first later observation.

    Dynamic-clearance values must be supplied together, or both omitted.  A
    ROS host must reject dynamic scenes when it has no independent source for
    those values.
    """

    def __init__(self, config: Sim09ExpertAuthorityConfig) -> None:
        if config.maximum_episode_steps <= 0:
            raise ValueError("maximum_episode_steps must be positive")
        self.config = config
        self._pending: dict[str, Any] | None = None
        self._completed_steps = 0

    @property
    def has_pending_tick(self) -> bool:
        return self._pending is not None

    @property
    def pending_tick(self) -> dict[str, Any]:
        if self._pending is None:
            raise RuntimeError("no accepted tick awaits a successor observation")
        return dict(self._pending)

    def accept_tick(self, tick: dict[str, Any]) -> None:
        if self._pending is not None:
            raise RuntimeError("a prior accepted tick lacks its successor observation")
        self._pending = dict(tick)

    def evaluate_successor(self, *, observation_source_stamp_ns: int,
                           goal_distance_m: float, nearest_depth_normalized: float,
                           collision: bool, previous_dynamic_distance_m: float | None = None,
                           current_dynamic_distance_m: float | None = None,
                           nearest_laser_distance_m: float | None = None,
                           laser_stamp_ns: int = 0, laser_status: str = "invalid") -> dict[str, object]:
        tick = self._pending
        if tick is None:
            raise RuntimeError("no accepted tick awaits a successor observation")
        if observation_source_stamp_ns <= int(tick["observation_source_stamp_ns"]):
            raise ValueError("successor observation must be strictly later than accepted tick observation")
        if (previous_dynamic_distance_m is None) != (current_dynamic_distance_m is None):
            raise ValueError("dynamic-clearance evidence must be present for both observations or neither")
        collision = bool(collision) or (self.config.reward_config.reward_mode == "SIMPLE_STATIC_V1" and depth_collision_guard(
            nearest_depth_normalized=float(nearest_depth_normalized),
            depth_near_range_m=self.config.depth_near_range_m,
            depth_far_range_m=self.config.depth_far_range_m,
            static_collision_distance_m=self.config.static_collision_distance_m,
        ))
        evaluation = evaluate_sim09_step(
            previous_goal_distance_m=float(tick["goal_distance_m"]),
            current_goal_distance_m=float(goal_distance_m), collision=collision,
            goal_threshold_m=self.config.goal_threshold_m,
            episode_step_limit=(self._completed_steps + 1) >= self.config.maximum_episode_steps,
            environment_step_limit=False, reward_config=self.config.reward_config,
            previous_dynamic_distance_m=previous_dynamic_distance_m,
            current_dynamic_distance_m=current_dynamic_distance_m,
            step_penalty=self.config.step_penalty, reward_scale=self.config.reward_scale,
            nearest_depth_normalized=float(nearest_depth_normalized),
            depth_near_range_m=self.config.depth_near_range_m,
            depth_far_range_m=self.config.depth_far_range_m,
            static_collision_distance_m=self.config.static_collision_distance_m,
            static_safe_distance_m=self.config.static_safe_distance_m,
            static_proximity_max_penalty=self.config.static_proximity_max_penalty,
            nearest_laser_distance_m=nearest_laser_distance_m,
            laser_stamp_ns=laser_stamp_ns, laser_status=laser_status,
        )
        self._pending = None
        self._completed_steps += 1
        return evaluation.recorder_result(observation_source_stamp_ns)

    def reset_episode(self) -> None:
        if self._pending is not None:
            raise RuntimeError("cannot reset while an accepted tick awaits its successor")
        self._completed_steps = 0


# ROS process bindings are initialized only in ROS environments.
import hashlib
import os
import site
import threading
import time
import numpy as np
from core.autonomous_collection import AUTONOMOUS_ACTION_TOPIC, AUTONOMOUS_REQUEST_TOPIC, encode_request, parse_action
if rclpy is not None:
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image, LaserScan
    from ros_gz_interfaces.msg import Contacts
    from qbot2e_sim.msg import QbotObservation
    from core.observation import LaserBuffer
    from core.scenario_manager import load_s8_runtime_scenario
    from core.gazebo_interface import DynamicPoseBuffer, publish_dynamic_velocity, validate_dynamic_scene, validate_transition_evidence
    from core.gazebo_interface import circle_intersects_oriented_box, contact_collision_reason
    from core.dataset import RawDepthStore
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


def lifecycle_main() -> None:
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


def recorder_main() -> None:
    rclpy.init(); node = ExpertTransitionRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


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


def authority_main() -> None:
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


class Sim09ShadowActor:
    """Frozen H9 actor proposal adapter; it never publishes a command."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        history_length: int = 9,
        maximum_linear_speed_mps: float = 0.50,
        maximum_angular_speed_radps: float = 1.57,
    ) -> None:
        import torch
        from core.td3 import inspect_checkpoint
        from core.networks import TLD3Actor
        self.report = inspect_checkpoint(
            checkpoint,
            expected_history_length=history_length,
            expected_linear_speed_mps=maximum_linear_speed_mps,
            expected_angular_speed_radps=maximum_angular_speed_radps,
            require_trained=True,
            allow_actor_angular_saturation=True,
        )
        if not self.report["compatible"]:
            raise ValueError(
                "checkpoint is not a usable frozen Sim09 H9 actor: "
                + ", ".join(self.report["blockers"])
            )
        architecture = self.report["architecture"]
        hidden_dim = 256 if architecture == "CURRENT_256" else 128
        payload = torch.load(Path(checkpoint).expanduser().resolve(), map_location="cpu", weights_only=True)
        actor = TLD3Actor(
            hidden_dim=hidden_dim,
            maximum_linear_speed_mps=maximum_linear_speed_mps,
            maximum_angular_speed_radps=maximum_angular_speed_radps,
        )
        actor.load_state_dict(payload["actor"])
        actor.eval()
        self._actor = actor
        self._history_length = int(history_length)
        self._v_max = float(maximum_linear_speed_mps)
        self._w_max = float(maximum_angular_speed_radps)
        self._angular_cap = float(self.report["actor_angular_saturation"]["normalized_sim09_cap"] or 1.0)

    @property
    def history_length(self) -> int:
        return self._history_length

    def propose(self, history: np.ndarray) -> dict[str, Any]:
        import torch
        from core.networks import OBSERVATION_DIM
        sequence = np.asarray(history, dtype=np.float32)
        expected = (self._history_length, OBSERVATION_DIM)
        if sequence.shape != expected:
            raise ValueError(f"expected H9 history shape {expected}, got {sequence.shape}")
        if not np.isfinite(sequence).all():
            raise ValueError("history contains NaN or infinity")
        with torch.no_grad():
            raw = self._actor(torch.from_numpy(sequence).unsqueeze(0))[0].numpy()
        normalized = raw.astype(np.float32, copy=True)
        normalized[0] = np.clip(normalized[0], 0.0, 1.0)
        normalized[1] = np.clip(normalized[1] * self._angular_cap, -self._angular_cap, self._angular_cap)
        physical = np.array(
            [normalized[0] * self._v_max, normalized[1] * self._w_max], dtype=np.float32
        )
        return {
            "actor_output_status": "SHADOW_FROZEN_ACTOR",
            "actor_checkpoint_id": self.report["checkpoint_sha256"],
            "model_history_length": self._history_length,
            "raw_checkpoint_normalized_action": raw.astype(np.float32).tolist(),
            "sim09_normalized_action": normalized.tolist(),
            "sim09_physical_action": physical.tolist(),
            "actor_angular_saturation": self.report["actor_angular_saturation"],
        }


if __name__ in {"expert_transition_recorder", "teleop_evidence", "expert_tick_contract"}:
    from core.expert_collection import (
        EVENT_CLOCK,
        EXPERT_CLOSED_TICK_TOPIC,
        EXPERT_TICK_TOPIC,
        KEY_EVENTS,
        MOVEMENT_KEYS,
        ExpertEpisodeLifecycleNode,
        ExpertStepDecision,
        ExpertTransitionRecorder,
        GoalObservationFallback,
        TeleopEvidenceError,
        TeleopEvidenceGate,
        TeleopEvidenceSnapshot,
        Sim09ExpertStepAuthorityNode,
        authority_main,
        boundary_collision_reason,
        decide_expert_step,
        encode_accepted_tick,
        encode_closed_tick,
        lifecycle_main,
        parse_accepted_tick,
        parse_closed_tick,
        parse_step_result,
        recorder_main,
    )


class TeleopPreflightRecorder(Node):
    def __init__(self) -> None:
        if rclpy is None:
            raise RuntimeError("rclpy is unavailable; source the ROS 2 environment before starting recorder")
        super().__init__("qbot2e_teleop_preflight_recorder")
        self.declare_parameter("evidence_directory", "")
        self.declare_parameter("event_topic", "/qbot2e/teleop_events")
        self.declare_parameter("command_topic", "/qbot2e/teleop_observed_commands")
        self.declare_parameter("odom_topic", "/odom")
        root = str(self.get_parameter("evidence_directory").value).strip()
        if not root:
            raise ValueError("evidence_directory must be explicit")
        self._ledger = AppendOnlyLedger(Path(root) / "teleop_preflight_events.jsonl")
        self._sequence: int | None = None
        self._last_event_payload: dict[str, Any] | None = None
        self._command_sequence: int | None = None
        self._last_command_payload: dict[str, Any] | None = None
        self._row = 0
        self.create_subscription(String, str(self.get_parameter("event_topic").value), self._on_event, 20)
        self.create_subscription(String, str(self.get_parameter("command_topic").value), self._on_command, 20)
        self.create_subscription(Odometry, str(self.get_parameter("odom_topic").value), self._on_odom, qos_profile_sensor_data)

    def _append(self, kind: str, details: dict[str, Any]) -> None:
        self._row += 1
        self._ledger.append({
            "schema_version": "tm2-teleop-preflight-v1",
            "ledger_row_id": f"teleop-preflight:{self._row}",
            "kind": kind,
            "recorder_monotonic_ns": time.monotonic_ns(),
            **details,
        })

    def _on_event(self, message: String) -> None:
        try:
            try:
                raw = json.loads(message.data)
            except json.JSONDecodeError:
                raw = None
            if (isinstance(raw, dict) and self._last_event_payload == raw
                    and raw.get("event_seq") == self._sequence):
                return
            event = parse_event(message.data, self._sequence)
            self._sequence = event["event_seq"]
            self._last_event_payload = event
            self._append("KEY_EVENT", event)
        except EventValidationError as exc:
            self._append("INVALID_KEY_EVENT", {"error": str(exc), "payload": message.data})
            self.get_logger().error(f"Rejected teleop evidence: {exc}")

    def _on_command(self, message: String) -> None:
        try:
            try:
                raw = json.loads(message.data)
            except json.JSONDecodeError:
                raw = None
            if (isinstance(raw, dict) and self._last_command_payload == raw
                    and raw.get("command_seq") == self._command_sequence):
                return
            command = parse_command(message.data, self._command_sequence)
            self._command_sequence = command["command_seq"]
            self._last_command_payload = command
            self._append("COMMAND", command)
        except EventValidationError as exc:
            self._append("INVALID_COMMAND", {"error": str(exc), "payload": message.data})
            self.get_logger().error(f"Rejected command evidence: {exc}")

    def _on_odom(self, message: Odometry) -> None:
        stamp_ns = int(message.header.stamp.sec) * 1_000_000_000 + int(message.header.stamp.nanosec)
        self._append("ODOMETRY", {
            "source_stamp_ns": stamp_ns,
            "clock_domain": "ROS_HEADER",
            "linear_x_mps": float(message.twist.twist.linear.x),
            "angular_z_radps": float(message.twist.twist.angular.z),
            "measurement_independence": "REQUIRES_DIFFDRIVE_OPEN_LOOP_SOURCE_CHECK",
        })


def teleop_preflight_main() -> None:
    if rclpy is None:
        raise RuntimeError("rclpy is unavailable; source the ROS 2 environment before starting recorder")
    rclpy.init()
    node = TeleopPreflightRecorder()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()



if __name__ == "teleop_preflight_recorder":
    from core.expert_collection import (EventValidationError, parse_command, parse_event,
                                        TeleopPreflightRecorder, teleop_preflight_main as main)
