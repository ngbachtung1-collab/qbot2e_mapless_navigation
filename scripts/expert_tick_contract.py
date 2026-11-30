"""Strict internal handoff for an accepted expert recorder control tick."""

from __future__ import annotations

import json
import math
from typing import Any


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
