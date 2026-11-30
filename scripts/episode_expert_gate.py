"""Bind source keyboard lifecycle evidence to Episode Handler key gates.

The adapter consumes only events emitted by ``QbotTeleopEventObserver``.  It
does not infer key state from velocity and does not publish motion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from episode_handler_runtime import KeyGate
from teleop_evidence import MOVEMENT_KEYS, TeleopEvidenceGate, TeleopEvidenceSnapshot
from teleop_preflight_recorder import parse_event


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
