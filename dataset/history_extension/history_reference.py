"""Serialize only verified H1 lineage for Level-B replay references."""
from __future__ import annotations

from history_contract import TransitionHistoryResult


def build_history_source_reference(result: TransitionHistoryResult, history_length: int) -> dict:
    if history_length <= 0:
        raise ValueError("history_length must be positive")
    if result.status != "OK":
        return {"status": "INSUFFICIENT_HISTORY_CONTEXT", "history_length": history_length,
                "reason": result.reason}
    current, following = result.history_t, result.history_tp1
    if len(current.source_step_ids) != history_length or len(following.source_step_ids) != history_length:
        return {"status": "INSUFFICIENT_HISTORY_CONTEXT", "history_length": history_length,
                "reason": "HISTORY_LENGTH_MISMATCH"}
    return {"status": "SOURCE_TRUE", "history_length": history_length,
            "history_t_step_ids": list(current.source_step_ids),
            "history_tp1_step_ids": list(following.source_step_ids)}
