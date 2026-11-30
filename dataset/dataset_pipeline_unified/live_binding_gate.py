"""Static completeness gate for the decision packet's remaining live bindings.

Passing this gate is not permission to run Gazebo, collect data, train, evaluate,
or change deployment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LiveBindingViolation:
    code: str
    detail: str


REQUIRED_BINDINGS = {
    "scenario_generation", "gazebo_teleop_safety", "collection_storage",
    "history_experiment_execution", "inspection_source_binding",
}


def validate_live_bindings(bundle: dict[str, Any]) -> list[LiveBindingViolation]:
    """Require verified evidence IDs for each operational binding, never authority."""
    violations: list[LiveBindingViolation] = []
    for name in sorted(REQUIRED_BINDINGS):
        binding = bundle.get(name)
        if not isinstance(binding, dict):
            violations.append(LiveBindingViolation("MISSING_LIVE_BINDING", name))
            continue
        if binding.get("status") != "VERIFIED":
            violations.append(LiveBindingViolation("LIVE_BINDING_NOT_VERIFIED", name))
        evidence_id = binding.get("evidence_id")
        if not isinstance(evidence_id, str) or not evidence_id.strip():
            violations.append(LiveBindingViolation("LIVE_BINDING_EVIDENCE_ID_MISSING", name))
    prohibited = {"simulator_run", "data_collection", "training_experiment", "deployment_change"}
    attempted = set(bundle.get("requested_actions", [])) & prohibited
    for action in sorted(attempted):
        violations.append(LiveBindingViolation("EXECUTION_AUTHORITY_NOT_GRANTED", action))
    return violations


def live_binding_status(bundle: dict[str, Any]) -> dict[str, Any]:
    """Report binding completeness while explicitly withholding execution authority."""
    violations = validate_live_bindings(bundle)
    return {
        "status": "LIVE_BINDINGS_COMPLETE" if not violations else "LIVE_BINDINGS_INCOMPLETE",
        "violations": [item.code for item in violations],
        "execution_authorized": False,
    }
