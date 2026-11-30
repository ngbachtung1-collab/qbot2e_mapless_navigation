"""TM2 causal eligibility primitives for the existing collection recorder.

This is not a teleoperation backend.  The Gazebo GUI Teleop plugin remains the
command producer; this module consumes its passive lifecycle evidence and
decides whether a *new* expert replay entry is permitted.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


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
