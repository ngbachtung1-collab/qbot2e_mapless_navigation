"""Strict source contract for collection-only autonomous exploration actions."""

from __future__ import annotations

import json
import math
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
