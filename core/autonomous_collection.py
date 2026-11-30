"""Autonomous action, exploration policy and eligibility contracts."""
from __future__ import annotations
from dataclasses import dataclass
from enum import StrEnum
import json
import math
import random
from typing import Any


AUTONOMOUS_ACTION_TOPIC = "/qbot2e/autonomous_exploration_actions"


AUTONOMOUS_REQUEST_TOPIC = "/qbot2e/autonomous_exploration_requests"


def encode_request(*, sequence: int, observation_source_stamp_ns: int,
                   goal_angle_normalized: float) -> str:
    if not isinstance(sequence, int) or sequence < 1:
        raise ValueError("sequence must be positive")
    if not isinstance(observation_source_stamp_ns, int) or observation_source_stamp_ns <= 0:
        raise ValueError("observation_source_stamp_ns must be positive")
    angle = float(goal_angle_normalized)
    if not math.isfinite(angle) or not -1.0 <= angle <= 1.0:
        raise ValueError("goal_angle_normalized is outside Sim09 range")
    return json.dumps({
        "schema_version": "autonomous-exploration-request-1.0",
        "sequence": sequence,
        "observation_source_stamp_ns": observation_source_stamp_ns,
        "goal_angle_normalized": angle,
    }, sort_keys=True, separators=(",", ":"))


def parse_request(payload: str) -> dict[str, Any]:
    value = json.loads(payload)
    if not isinstance(value, dict) or value.get("schema_version") != "autonomous-exploration-request-1.0":
        raise ValueError("unsupported autonomous request payload")
    expected = encode_request(
        sequence=value.get("sequence"),
        observation_source_stamp_ns=value.get("observation_source_stamp_ns"),
        goal_angle_normalized=value.get("goal_angle_normalized"))
    if json.loads(expected) != value:
        raise ValueError("autonomous request payload has unknown or altered fields")
    return value


def encode_action(*, sequence: int, request_sequence: int, tick_start_ns: int,
                  observation_source_stamp_ns: int,
                  normalized_action: list[float], command_v_mps: float,
                  command_omega_radps: float, seed: int, draw_index: int) -> str:
    values = [*normalized_action, command_v_mps, command_omega_radps]
    if not isinstance(sequence, int) or sequence < 1:
        raise ValueError("sequence must be positive")
    if not isinstance(request_sequence, int) or request_sequence < 1:
        raise ValueError("request_sequence must be positive")
    if not isinstance(tick_start_ns, int) or tick_start_ns <= 0:
        raise ValueError("tick_start_ns must be positive")
    if not isinstance(observation_source_stamp_ns, int) or observation_source_stamp_ns <= 0:
        raise ValueError("observation_source_stamp_ns must be positive")
    if len(normalized_action) != 2 or not all(math.isfinite(float(v)) for v in values):
        raise ValueError("action values must be finite two-dimensional controls")
    if not 0.0 <= float(normalized_action[0]) <= 1.0 or not -1.0 <= float(normalized_action[1]) <= 1.0:
        raise ValueError("normalized action is outside Sim09 range")
    if not isinstance(seed, int) or not isinstance(draw_index, int) or draw_index < 0:
        raise ValueError("random source identity is invalid")
    return json.dumps({
        "schema_version": "autonomous-exploration-action-1.0",
        "sequence": sequence,
        "request_sequence": request_sequence,
        "tick_start_ns": tick_start_ns,
        "clock_domain": "STEADY_MONOTONIC_NS",
        "observation_source_stamp_ns": observation_source_stamp_ns,
        "normalized_action": [float(v) for v in normalized_action],
        "command_v_mps": float(command_v_mps),
        "command_omega_radps": float(command_omega_radps),
        "mechanism": "REPRODUCIBLE_RANDOM_EXPLORATION",
        "seed": seed,
        "draw_index": draw_index,
    }, sort_keys=True, separators=(",", ":"))


def parse_action(payload: str) -> dict[str, Any]:
    value = json.loads(payload)
    if not isinstance(value, dict) or value.get("schema_version") != "autonomous-exploration-action-1.0":
        raise ValueError("unsupported autonomous action payload")
    expected = encode_action(
        sequence=value.get("sequence"), tick_start_ns=value.get("tick_start_ns"),
        request_sequence=value.get("request_sequence"),
        observation_source_stamp_ns=value.get("observation_source_stamp_ns"),
        normalized_action=value.get("normalized_action"),
        command_v_mps=value.get("command_v_mps"),
        command_omega_radps=value.get("command_omega_radps"),
        seed=value.get("seed"), draw_index=value.get("draw_index"))
    if json.loads(expected) != value:
        raise ValueError("autonomous action payload has unknown or altered fields")
    return value


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class ExplorationAction:
    normalized: tuple[float, float]
    draw_index: int


class HeldRandomExplorationPolicy:
    """Sample independent bounded controls; goal observations do not steer it."""

    def __init__(self, *, seed: int, minimum_linear_normalized: float,
                 action_hold_steps: int = 5) -> None:
        if not 0.0 <= minimum_linear_normalized <= 1.0:
            raise ValueError("minimum_linear_normalized must lie in [0,1]")
        if action_hold_steps <= 0:
            raise ValueError("action_hold_steps must be positive")
        self._rng = random.Random(int(seed))
        self._minimum = float(minimum_linear_normalized)
        self._hold_steps = int(action_hold_steps)
        self._held: ExplorationAction | None = None
        self._remaining = 0
        self._next_draw_index = 0

    def choose(self, goal_angle_normalized: float) -> ExplorationAction:
        if self._held is None or self._remaining <= 0:
            v_norm = self._rng.uniform(self._minimum, 1.0)
            # Keep the goal angle in the message contract for provenance, but
            # do not use it to bias exploration toward the goal.
            _ = goal_angle_normalized
            omega_norm = self._rng.uniform(-1.0, 1.0)
            self._held = ExplorationAction(
                normalized=(v_norm, omega_norm),
                draw_index=self._next_draw_index)
            self._next_draw_index += 1
            self._remaining = self._hold_steps
        self._remaining -= 1
        return self._held

    def reset_hold(self) -> None:
        """End the current held command without rewinding the RNG stream."""
        self._held = None
        self._remaining = 0


MOVEMENT_KEYS = frozenset({"W", "A", "S", "D"})


EVENT_CLOCK = "STEADY_MONOTONIC_NS"


class GateState(StrEnum):
    DISARMED = "DISARMED"
    ARMED_HELD = "ARMED_HELD"
    PENDING_FINALIZATION = "PENDING_FINALIZATION"
    FAULT = "FAULT"


class CausalGateError(ValueError):
    pass


@dataclass(frozen=True)
class KeyEvent:
    event_seq: int
    event: str
    key: str
    timestamp_ns: int
    clock_domain: str


@dataclass(frozen=True)
class GateDecision:
    transition_id: str
    accepted: bool
    reason: str
    state: GateState


class ExpertEligibilityGate:
    """Conservatively gate authoritative, same-clock action intervals.

    An action can open while a movement key is held, but it becomes eligible
    only on finalization.  A key-up or focus loss before its end revokes it.
    This accommodates late next-observation delivery without treating that
    delivery as another action.
    """

    def __init__(self) -> None:
        self._events: list[KeyEvent] = []
        self._held: set[str] = set()
        self._pending: dict[str, tuple[int, int, tuple[str, ...]]] = {}
        self._fault = False

    @property
    def state(self) -> GateState:
        if self._fault:
            return GateState.FAULT
        if self._pending:
            return GateState.PENDING_FINALIZATION
        return GateState.ARMED_HELD if self._held else GateState.DISARMED

    def ingest(self, source: dict[str, Any]) -> KeyEvent:
        event = KeyEvent(
            event_seq=source.get("event_seq"), event=source.get("event"),
            key=source.get("key"), timestamp_ns=source.get("timestamp_ns"),
            clock_domain=source.get("clock_domain"),
        )
        if not isinstance(event.event_seq, int) or event.event_seq < 0:
            raise CausalGateError("event_seq must be a nonnegative integer")
        if event.event not in {"KEYDOWN", "KEYUP", "FOCUS_LOST", "STOP"}:
            raise CausalGateError(f"unsupported event: {event.event!r}")
        if not isinstance(event.key, str) or not isinstance(event.timestamp_ns, int) or event.timestamp_ns < 0:
            raise CausalGateError("event key/timestamp is malformed")
        if event.clock_domain != EVENT_CLOCK:
            raise CausalGateError(f"unverified event clock: {event.clock_domain!r}")
        if self._events and (event.event_seq <= self._events[-1].event_seq or event.timestamp_ns <= self._events[-1].timestamp_ns):
            self._fault = True
            raise CausalGateError("event sequence or timestamp is nonmonotonic")
        self._events.append(event)
        if event.event == "KEYDOWN" and event.key in MOVEMENT_KEYS:
            self._held.add(event.key)
        elif event.event == "KEYUP" and event.key in MOVEMENT_KEYS:
            self._held.discard(event.key)
        elif event.event in {"FOCUS_LOST", "STOP"}:
            self._held.clear()
        return event

    def open_step(self, transition_id: str, *, action_start_ns: int, action_end_ns: int,
                  clock_domain: str) -> GateDecision:
        if clock_domain != EVENT_CLOCK:
            return GateDecision(transition_id, False, "BLOCKED_CAUSAL_GATE_CLOCK_DOMAIN", self.state)
        if action_end_ns <= action_start_ns:
            return GateDecision(transition_id, False, "NONPOSITIVE_ACTION_INTERVAL", self.state)
        if not isinstance(transition_id, str) or not transition_id:
            return GateDecision(str(transition_id), False, "MISSING_TRANSITION_ID", self.state)
        if transition_id in self._pending:
            return GateDecision(transition_id, False, "DUPLICATE_PENDING_TRANSITION", self.state)
        if self._fault:
            return GateDecision(transition_id, False, "GATE_FAULT", self.state)
        if not self._held:
            return GateDecision(transition_id, False, "NO_HELD_MOVEMENT_KEY", self.state)
        latest = self._events[-1] if self._events else None
        if latest is None or action_start_ns < latest.timestamp_ns:
            return GateDecision(transition_id, False, "ACTION_PRECEDES_LATEST_EVENT", self.state)
        held = tuple(sorted(self._held))
        self._pending[transition_id] = (action_start_ns, action_end_ns, held)
        return GateDecision(transition_id, False, "PENDING_NEXT_OBSERVATION", self.state)

    def finalize_step(self, transition_id: str, *, next_observation_stamp_ns: int,
                      clock_domain: str) -> GateDecision:
        pending = self._pending.pop(transition_id, None)
        if pending is None:
            return GateDecision(transition_id, False, "UNKNOWN_PENDING_TRANSITION", self.state)
        start, end, held_at_start = pending
        if clock_domain != EVENT_CLOCK:
            return GateDecision(transition_id, False, "BLOCKED_CAUSAL_GATE_CLOCK_DOMAIN", self.state)
        if next_observation_stamp_ns < end:
            return GateDecision(transition_id, False, "NEXT_OBSERVATION_PRECEDES_ACTION_END", self.state)
        crossing = [event for event in self._events if start <= event.timestamp_ns < end]
        if crossing:
            return GateDecision(transition_id, False, "EVENT_CROSSES_ACTION_INTERVAL", self.state)
        released = [event for event in self._events if event.event in {"KEYUP", "FOCUS_LOST", "STOP"} and event.timestamp_ns <= start]
        if released and not held_at_start:
            return GateDecision(transition_id, False, "DISARMED_BEFORE_ACTION", self.state)
        return GateDecision(transition_id, True, "HELD_KEY_COMPLETE_ACTION_INTERVAL", self.state)
