#!/usr/bin/env python3
"""Strict state gate for passive Gazebo-GUI keyboard evidence.

This module deliberately has no ROS or Gazebo dependency.  A collection node
feeds it the JSON payloads published by ``QbotTeleopEventObserver`` and uses
the resulting snapshot to decide whether an expert-controlled transition may
be opened.  It never infers a key release from a velocity message or focus
change.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any


EVENT_CLOCK = "STEADY_MONOTONIC_NS"
# Sim09 actions are strictly planar: linear x and angular z.  The stock
# plugin's Q/E vertical commands remain observable diagnostics but cannot open
# a replay-compatible expert interval.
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
