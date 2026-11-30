"""Conservative C4 replay-eligibility filtering over immutable ledger rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FilterConfig:
    enabled: bool = False
    feature_epsilon: float | None = None
    action_epsilon: float | None = None
    reward_epsilon: float | None = None
    maximum_skipped_steps: int | None = None
    version: str = "UNAPPROVED"


@dataclass(frozen=True)
class FilterDecision:
    accepted: bool
    reason: str
    metrics: dict[str, float]


PROTECTED_TERMINALS = {"GOAL", "COLLISION", "TIMEOUT", "OTHER"}


def decide_replay_eligibility(candidate: dict[str, Any], reference: dict[str, Any] | None, config: FilterConfig) -> FilterDecision:
    """Decide Level-B eligibility without modifying Level-A chronology."""
    if not config.enabled:
        return FilterDecision(True, "FILTER_DISABLED", {})
    if None in (config.feature_epsilon, config.action_epsilon, config.reward_epsilon, config.maximum_skipped_steps):
        return FilterDecision(True, "INSUFFICIENT_EVIDENCE_TO_DROP", {})
    if reference is None:
        return FilterDecision(True, "FIRST_ACCEPTED_STEP", {})
    if candidate.get("terminated") or candidate.get("truncated") or candidate.get("terminal_reason") in PROTECTED_TERMINALS:
        return FilterDecision(True, "PROTECTED_TERMINAL", {})
    if candidate.get("near_collision") or candidate.get("safety_event"):
        return FilterDecision(True, "PROTECTED_SAFETY_EVENT", {})
    if candidate.get("key_boundary") or candidate.get("actuator_change") or candidate.get("steering_reversal"):
        return FilterDecision(True, "PROTECTED_CONTROL_EVENT", {})
    identity = ("run_id", "episode_id", "scenario_instance_id", "collection_phase", "control_mode")
    if any(candidate.get(field) != reference.get(field) for field in identity):
        return FilterDecision(True, "SOURCE_CONTEXT_CHANGED", {})
    try:
        observation = np.asarray(candidate["observation_t"], dtype=np.float64)
        observation_ref = np.asarray(reference["observation_t"], dtype=np.float64)
        action = np.asarray(candidate["normalized_action_executed"], dtype=np.float64)
        action_ref = np.asarray(reference["normalized_action_executed"], dtype=np.float64)
        reward = float(candidate["reward_total"])
        reward_ref = float(reference["reward_total"])
    except (KeyError, TypeError, ValueError):
        return FilterDecision(True, "INSUFFICIENT_EVIDENCE_TO_DROP", {})
    if observation.shape != observation_ref.shape or action.shape != action_ref.shape or observation.size == 0 or action.size == 0:
        return FilterDecision(True, "INSUFFICIENT_EVIDENCE_TO_DROP", {})
    if not all(np.isfinite(value).all() for value in (observation, observation_ref, action, action_ref)) or not np.isfinite([reward, reward_ref]).all():
        return FilterDecision(True, "INSUFFICIENT_EVIDENCE_TO_DROP", {})
    skipped = int(candidate["step_id"]) - int(reference["step_id"]) - 1
    metrics = {
        "feature_delta_max": float(np.max(np.abs(observation - observation_ref))),
        "action_delta_max": float(np.max(np.abs(action - action_ref))),
        "reward_delta": abs(reward - reward_ref),
        "skipped_steps": float(skipped),
    }
    if skipped >= int(config.maximum_skipped_steps):
        return FilterDecision(True, "HEARTBEAT_RETAIN", metrics)
    near_duplicate = (
        metrics["feature_delta_max"] < float(config.feature_epsilon)
        and metrics["action_delta_max"] < float(config.action_epsilon)
        and metrics["reward_delta"] < float(config.reward_epsilon)
    )
    return FilterDecision(not near_duplicate, "NEAR_DUPLICATE" if near_duplicate else "SIGNIFICANT_CHANGE", metrics)
