"""Offline validation for C1 immutable one-step ledger rows.

This module does not subscribe to ROS, publish commands, or write a replay bank.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


EXPLORATION_PHASES = {"EXPERT_KEYBOARD", "AUTONOMOUS_EXPLORATION"}
TERMINAL_REASONS = {"GOAL", "COLLISION", "TIMEOUT", "OTHER", "NONE"}
ACTOR_STATUSES = {
    "LIVE_ACTOR_PRE_NOISE",
    "SHADOW_FROZEN_ACTOR",
    "ACTOR_NOT_AVAILABLE",
}


@dataclass(frozen=True)
class ContractViolation:
    code: str
    detail: str


def validate_atomic_step(row: dict[str, Any], observation_dim: int = 22, action_dim: int = 2) -> list[ContractViolation]:
    """Return C1 violations without coercing absent source values to defaults."""
    violations: list[ContractViolation] = []
    required = {
        "run_id", "episode_id", "scenario_instance_id", "step_id", "collection_phase",
        "control_tick_start_ns", "control_tick_end_ns", "observation_t", "observation_tp1",
        "normalized_action_executed", "reward_total", "terminated", "truncated", "terminal_reason",
        "keyboard_pressed", "actor_output_status",
    }
    for field in sorted(required - row.keys()):
        violations.append(ContractViolation("MISSING_FIELD", field))
    if violations:
        return violations
    if row["collection_phase"] not in EXPLORATION_PHASES:
        violations.append(ContractViolation("INVALID_PHASE", str(row["collection_phase"])))
    if row["terminal_reason"] not in TERMINAL_REASONS:
        violations.append(ContractViolation("INVALID_TERMINAL_REASON", str(row["terminal_reason"])))
    if row["actor_output_status"] not in ACTOR_STATUSES:
        violations.append(ContractViolation("INVALID_ACTOR_STATUS", str(row["actor_output_status"])))
    if len(row["observation_t"]) != observation_dim or len(row["observation_tp1"]) != observation_dim:
        violations.append(ContractViolation("OBSERVATION_SHAPE", f"expected {observation_dim}"))
    if len(row["normalized_action_executed"]) != action_dim:
        violations.append(ContractViolation("ACTION_SHAPE", f"expected {action_dim}"))
    if row["control_tick_end_ns"] <= row["control_tick_start_ns"]:
        violations.append(ContractViolation("NONPOSITIVE_CONTROL_INTERVAL", "end must exceed start"))
    if row["collection_phase"] == "EXPERT_KEYBOARD" and not row["keyboard_pressed"]:
        violations.append(ContractViolation("EXPERT_WITHOUT_HELD_KEY", "new expert rows require a held valid key"))
    if row["actor_output_status"] == "ACTOR_NOT_AVAILABLE" and not row.get("actor_missing_reason"):
        violations.append(ContractViolation("ACTOR_MISSING_REASON_REQUIRED", "missing actor requires a precise reason"))
    return violations


def validate_episode_order(rows: list[dict[str, Any]]) -> list[ContractViolation]:
    """Validate chronological C1 adjacency without bridging episode or mode changes."""
    violations: list[ContractViolation] = []
    previous: dict[str, Any] | None = None
    for row in rows:
        violations.extend(validate_atomic_step(row))
        if previous is not None:
            if (row["run_id"], row["episode_id"]) == (previous["run_id"], previous["episode_id"]):
                if row["step_id"] != previous["step_id"] + 1:
                    violations.append(ContractViolation("NONCONSECUTIVE_STEP", f"{previous['step_id']}->{row['step_id']}"))
                if row["control_tick_start_ns"] < previous["control_tick_end_ns"]:
                    violations.append(ContractViolation("NONMONOTONE_CLOCK", "overlapping control intervals"))
        previous = row
    return violations
