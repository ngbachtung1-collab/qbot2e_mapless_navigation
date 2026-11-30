"""Validation for per-scenario exploratory actor proposal evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ActorEvidenceViolation:
    code: str
    detail: str


AVAILABLE = {"LIVE_ACTOR_PRE_NOISE", "SHADOW_FROZEN_ACTOR", "RETROSPECTIVE_ACTOR"}
MISSING_REASONS = {"NO_CHECKPOINT", "H_MISMATCH", "NO_HISTORY", "SOURCE_NOT_VERIFIED", "OTHER"}


def validate_actor_evidence(row: dict[str, Any]) -> list[ActorEvidenceViolation]:
    violations: list[ActorEvidenceViolation] = []
    required = {"actor_call_id", "run_id", "episode_id", "scenario_instance_id", "step_id", "actor_output_status", "executed_action_normalized"}
    for field in sorted(required - row.keys()):
        violations.append(ActorEvidenceViolation("MISSING_FIELD", field))
    if violations:
        return violations
    status = row["actor_output_status"]
    executed = np.asarray(row["executed_action_normalized"], dtype=np.float64)
    if executed.shape != (2,) or not np.isfinite(executed).all():
        violations.append(ActorEvidenceViolation("INVALID_EXECUTED_ACTION", "expected two finite normalized controls"))
    if status in AVAILABLE:
        for field in ("actor_history_hash", "actor_checkpoint_id", "model_history_length", "observation_schema_version"):
            if row.get(field) in (None, ""):
                violations.append(ActorEvidenceViolation("MISSING_ACTOR_PROVENANCE", field))
        actor = np.asarray(row.get("actor_action_normalized", []), dtype=np.float64)
        if actor.shape != (2,) or not np.isfinite(actor).all():
            violations.append(ActorEvidenceViolation("INVALID_ACTOR_ACTION", "expected two finite normalized controls"))
        if status == "RETROSPECTIVE_ACTOR" and row.get("proposal_made_during_collection"):
            violations.append(ActorEvidenceViolation("RETROSPECTIVE_MISLABELED_ONLINE", "retrospective output is a later analysis view"))
    elif status == "ACTOR_NOT_AVAILABLE":
        if row.get("missing_reason") not in MISSING_REASONS:
            violations.append(ActorEvidenceViolation("INVALID_MISSING_REASON", str(row.get("missing_reason"))))
        missing_action = row.get("actor_action_normalized")
        if missing_action is not None and np.asarray(missing_action).size != 0:
            violations.append(ActorEvidenceViolation("FABRICATED_MISSING_ACTOR_ACTION", "unavailable actor must have null action"))
    else:
        violations.append(ActorEvidenceViolation("INVALID_ACTOR_STATUS", str(status)))
    if row.get("collection_phase") == "EXPERT_KEYBOARD" and not row.get("keyboard_pressed"):
        violations.append(ActorEvidenceViolation("EXPERT_ACTOR_ROW_WITHOUT_HELD_KEY", "C2 eligibility applies to attached actor evidence"))
    return violations
