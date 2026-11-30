"""Offline H1 history reconstruction from a complete chronological ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class HistoryResult:
    status: str
    source_step_ids: tuple[int, ...]
    observations: tuple[tuple[float, ...], ...]
    reason: str | None = None


@dataclass(frozen=True)
class TransitionHistoryResult:
    """Source-true actor and next-state histories for one continuous transition."""

    status: str
    history_t: HistoryResult
    history_tp1: HistoryResult
    reason: str | None = None


def reconstruct_history(rows: list[dict[str, Any]], target_step_id: int, history_length: int) -> HistoryResult:
    """Return a source-true padded H history ending at target, or an explicit blocker.

    Padding repeats the first verified observation, matching the current Sim-09
    evaluation convention. Rows must be one episode, time ordered, and complete.
    """
    if history_length <= 0:
        raise ValueError("history_length must be positive")
    if not rows:
        return HistoryResult("INSUFFICIENT_HISTORY_CONTEXT", (), (), "EMPTY_EPISODE")
    ordered = sorted(rows, key=lambda row: row["step_id"])
    if len({row["episode_id"] for row in ordered}) != 1:
        return HistoryResult("INSUFFICIENT_HISTORY_CONTEXT", (), (), "CROSSES_EPISODE_BOUNDARY")
    ids = [row["step_id"] for row in ordered]
    if ids != list(range(ids[0], ids[0] + len(ids))):
        return HistoryResult("INSUFFICIENT_HISTORY_CONTEXT", (), (), "NONCONSECUTIVE_SOURCE_STEPS")
    positions = {step_id: index for index, step_id in enumerate(ids)}
    if target_step_id not in positions:
        return HistoryResult("INSUFFICIENT_HISTORY_CONTEXT", (), (), "TARGET_NOT_RECORDED")
    target_index = positions[target_step_id]
    start_index = max(0, target_index - history_length + 1)
    selected = ordered[start_index : target_index + 1]
    observations = [tuple(row["observation_t"]) for row in selected]
    source_ids = [row["step_id"] for row in selected]
    if not observations:
        return HistoryResult("INSUFFICIENT_HISTORY_CONTEXT", (), (), "NO_OBSERVATIONS")
    padding = history_length - len(observations)
    if padding:
        observations = [observations[0]] * padding + observations
        source_ids = [source_ids[0]] * padding + source_ids
    return HistoryResult("OK", tuple(source_ids), tuple(observations))


def reconstruct_transition_histories(rows: list[dict[str, Any]], target_step_id: int,
                                     history_length: int) -> TransitionHistoryResult:
    """Reconstruct H_t and H_t+1 only from consecutive source ledger rows.

    A terminal or sparse row has no synthetic successor.  It is returned as an
    explicit blocker rather than treating replay order or a copied observation
    as chronological evidence.
    """
    history_t = reconstruct_history(rows, target_step_id, history_length)
    if history_t.status != "OK":
        unavailable = HistoryResult("INSUFFICIENT_HISTORY_CONTEXT", (), (), history_t.reason)
        return TransitionHistoryResult("INSUFFICIENT_HISTORY_CONTEXT", history_t, unavailable, history_t.reason)
    history_tp1 = reconstruct_history(rows, target_step_id + 1, history_length)
    if history_tp1.status != "OK":
        return TransitionHistoryResult("INSUFFICIENT_HISTORY_CONTEXT", history_t, history_tp1,
                                       "NEXT_SOURCE_STEP_NOT_RECORDED")
    return TransitionHistoryResult("OK", history_t, history_tp1)
