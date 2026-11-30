"""Static S4/S6 review gate for converting candidates into a frozen manifest.

It does not generate scenarios, spawn Gazebo entities, or assign any current
candidate to a production partition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FreezeViolation:
    code: str
    detail: str


PRODUCTION_PARTITIONS = {"TRAIN_POOL", "WITHIN_FAMILY_HOLDOUT", "STRUCTURAL_HOLDOUT"}
REQUIRED_FIELDS = {
    "scenario_instance_id", "configuration_hash", "primary_family", "geometry_template_group",
    "partition", "live_feasibility_status", "live_feasibility_evidence_id",
    "reviewer_decision_id", "reviewer_status",
}


def validate_frozen_scenario(record: dict[str, Any]) -> list[FreezeViolation]:
    """Require source-backed feasibility and review before a production manifest."""
    violations: list[FreezeViolation] = []
    for field in sorted(REQUIRED_FIELDS - record.keys()):
        violations.append(FreezeViolation("MISSING_FREEZE_FIELD", field))
    if violations:
        return violations
    for field in ("scenario_instance_id", "configuration_hash", "primary_family", "geometry_template_group",
                  "live_feasibility_evidence_id", "reviewer_decision_id"):
        if not isinstance(record[field], str) or not record[field].strip():
            violations.append(FreezeViolation("UNBOUND_FREEZE_FIELD", field))
    if record["primary_family"] == "UNKNOWN":
        violations.append(FreezeViolation("PRIMARY_FAMILY_UNRESOLVED", "UNKNOWN"))
    if record["partition"] not in PRODUCTION_PARTITIONS:
        violations.append(FreezeViolation("PARTITION_NOT_FROZEN", str(record["partition"])))
    if record["live_feasibility_status"] != "GAZEBO_CERTIFIED":
        violations.append(FreezeViolation("LIVE_FEASIBILITY_NOT_CERTIFIED", str(record["live_feasibility_status"])))
    if record["reviewer_status"] != "APPROVED":
        violations.append(FreezeViolation("REVIEW_NOT_APPROVED", str(record["reviewer_status"])))
    return violations


def freeze_status(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Assess supplied declarations; no catalog record is changed."""
    violations = [violation for record in records for violation in validate_frozen_scenario(record)]
    ids = [str(record.get("scenario_instance_id", "")) for record in records]
    if len(ids) != len(set(ids)):
        violations.append(FreezeViolation("DUPLICATE_SCENARIO_ID", "manifest"))
    return {"status": "FROZEN_MANIFEST_ELIGIBLE" if records and not violations else "FROZEN_MANIFEST_BLOCKED",
            "violations": [item.code for item in violations], "records_mutated": False}
