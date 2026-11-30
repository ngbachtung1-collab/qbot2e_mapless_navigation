"""Static boundary checks for the accepted Sim09 H9/H18 history roles.

No checkpoint is loaded, converted, trained, evaluated, or deployed here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class InterfaceViolation:
    code: str
    detail: str


def validate_sim09_history_interface(interface: dict[str, Any]) -> list[InterfaceViolation]:
    """Validate declared role/shape boundaries without claiming compatibility.

    H9 is the authoritative baseline and its ONNX/MATLAB interface remains
    untouched.  H18 is only a controlled Sim09 experiment candidate; a generic
    H6 actor is not a substitute for either path.
    """
    required = {"interface_id", "role", "history_length", "observation_dim", "action_dim", "execution_scope"}
    missing = sorted(required - interface.keys())
    if missing:
        return [InterfaceViolation("MISSING_INTERFACE_FIELD", field) for field in missing]
    violations: list[InterfaceViolation] = []
    role = interface["role"]
    history_length = interface["history_length"]
    if interface["observation_dim"] != 22 or interface["action_dim"] != 2:
        violations.append(InterfaceViolation("SIM09_SHAPE_MISMATCH", "expected observation=22, action=2"))
    if role == "AUTHORITATIVE_H9_BASELINE":
        if history_length != 9:
            violations.append(InterfaceViolation("AUTHORITATIVE_H9_REQUIRED", str(history_length)))
        if interface["execution_scope"] != "UNCHANGED_DEPLOYMENT_INTERFACE":
            violations.append(InterfaceViolation("H9_DEPLOYMENT_MUTATION_FORBIDDEN", str(interface["execution_scope"])))
    elif role == "CONTROLLED_H18_CANDIDATE":
        if history_length != 18:
            violations.append(InterfaceViolation("CONTROLLED_H18_REQUIRED", str(history_length)))
        if interface["execution_scope"] != "OFFLINE_CONTROLLED_EXPERIMENT":
            violations.append(InterfaceViolation("H18_SCOPE_RESTRICTED", str(interface["execution_scope"])))
    else:
        violations.append(InterfaceViolation("UNAPPROVED_HISTORY_ROLE", str(role)))
    return violations


def interface_status(interface: dict[str, Any]) -> dict[str, Any]:
    """Report static eligibility, never experiment or deployment success."""
    violations = validate_sim09_history_interface(interface)
    return {
        "status": "STATIC_INTERFACE_CONSISTENT" if not violations else "STATIC_INTERFACE_BLOCKED",
        "violations": [item.code for item in violations],
        "checkpoint_loaded": False,
        "experiment_run": False,
        "deployment_changed": False,
    }
