"""Validate replay-to-ledger recurrent-history lineage without storing arrays."""
from __future__ import annotations
from typing import Any


def history_reference_status(reference: Any) -> str:
    if not isinstance(reference, dict) or reference.get("status") != "SOURCE_TRUE":
        return "INSUFFICIENT_HISTORY_CONTEXT"
    maximum = reference.get("maximum_history_length")
    t_stamps = reference.get("history_t_observation_stamps_ns")
    tp1_stamps = reference.get("history_tp1_observation_stamps_ns")
    if isinstance(maximum, int) and maximum > 0 and isinstance(t_stamps, list) and isinstance(tp1_stamps, list):
        t_observations = reference.get("history_t_observations")
        tp1_observations = reference.get("history_tp1_observations")
        t_depth = reference.get("history_t_raw_depth_frame_ids")
        tp1_depth = reference.get("history_tp1_raw_depth_frame_ids")
        sequences = (t_stamps, tp1_stamps)
        if not all(sequence and len(sequence) <= maximum for sequence in sequences):
            return "INSUFFICIENT_HISTORY_CONTEXT"
        if not all(all(isinstance(value, int) for value in sequence) for sequence in sequences):
            return "INSUFFICIENT_HISTORY_CONTEXT"
        if not all(sequence == sorted(set(sequence)) for sequence in sequences):
            return "INSUFFICIENT_HISTORY_CONTEXT"
        if t_stamps[-1] >= tp1_stamps[-1]:
            return "INSUFFICIENT_HISTORY_CONTEXT"
        if not all(isinstance(values, list) and len(values) == len(stamps) for values, stamps in (
            (t_observations, t_stamps), (tp1_observations, tp1_stamps),
            (t_depth, t_stamps), (tp1_depth, tp1_stamps),
        )):
            return "INSUFFICIENT_HISTORY_CONTEXT"
        if not all(isinstance(vector, list) and len(vector) == 22
                   for vector in t_observations + tp1_observations):
            return "INSUFFICIENT_HISTORY_CONTEXT"
        if not all(isinstance(frame, str) and frame for frame in t_depth + tp1_depth):
            return "INSUFFICIENT_HISTORY_CONTEXT"
        return "SOURCE_TRUE"
    length = reference.get("history_length")
    current, following = reference.get("history_t_step_ids"), reference.get("history_tp1_step_ids")
    if not isinstance(length, int) or length <= 0 or not isinstance(current, list) or not isinstance(following, list):
        return "INSUFFICIENT_HISTORY_CONTEXT"
    if len(current) != length or len(following) != length or not all(isinstance(v, int) for v in current + following):
        return "INSUFFICIENT_HISTORY_CONTEXT"
    return "SOURCE_TRUE"
