"""Static C1/C4 contract for Level-A chronology and Level-B replay references.

No ledger or replay store is opened or modified by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StorageViolation:
    code: str
    detail: str


LEVEL_A_REQUIRED = {"ledger_row_id", "run_id", "episode_id", "step_id", "row_sha256"}
LEVEL_B_REQUIRED = {"ledger_row_id", "level_a_row_sha256", "replay_eligible", "decision_reason"}
LEVEL_B_FORBIDDEN_PAYLOAD = {"observation_t", "observation_tp1", "normalized_action_executed", "reward_total"}


def validate_level_a_chronology(rows: list[dict[str, Any]]) -> list[StorageViolation]:
    """Ensure a declared Level-A sequence is addressable and append-only in order."""
    violations: list[StorageViolation] = []
    seen_ids: set[str] = set()
    last_by_episode: dict[tuple[str, str], int] = {}
    for index, row in enumerate(rows):
        missing = sorted(LEVEL_A_REQUIRED - row.keys())
        violations.extend(StorageViolation("LEVEL_A_MISSING_FIELD", f"{index}:{field}") for field in missing)
        if missing:
            continue
        row_id = str(row["ledger_row_id"])
        if not row_id or row_id in seen_ids:
            violations.append(StorageViolation("LEVEL_A_DUPLICATE_ID", row_id))
        seen_ids.add(row_id)
        if not isinstance(row["row_sha256"], str) or len(row["row_sha256"]) != 64:
            violations.append(StorageViolation("LEVEL_A_HASH_INVALID", row_id))
        key = (str(row["run_id"]), str(row["episode_id"]))
        step = row["step_id"]
        if not isinstance(step, int):
            violations.append(StorageViolation("LEVEL_A_STEP_INVALID", row_id))
        elif key in last_by_episode and step <= last_by_episode[key]:
            violations.append(StorageViolation("LEVEL_A_NOT_APPEND_ONLY", row_id))
        elif isinstance(step, int):
            last_by_episode[key] = step
    return violations


def validate_level_b_references(level_a_rows: list[dict[str, Any]], references: list[dict[str, Any]]) -> list[StorageViolation]:
    """Allow Level-B to select immutable Level-A rows without duplicating payload."""
    violations: list[StorageViolation] = []
    source_hashes = {str(row.get("ledger_row_id")): row.get("row_sha256") for row in level_a_rows}
    seen: set[str] = set()
    for index, ref in enumerate(references):
        missing = sorted(LEVEL_B_REQUIRED - ref.keys())
        violations.extend(StorageViolation("LEVEL_B_MISSING_FIELD", f"{index}:{field}") for field in missing)
        if missing:
            continue
        row_id = str(ref["ledger_row_id"])
        if row_id in seen:
            violations.append(StorageViolation("LEVEL_B_DUPLICATE_REFERENCE", row_id))
        seen.add(row_id)
        if row_id not in source_hashes:
            violations.append(StorageViolation("LEVEL_B_UNKNOWN_LEVEL_A_ID", row_id))
        elif ref["level_a_row_sha256"] != source_hashes[row_id]:
            violations.append(StorageViolation("LEVEL_B_SOURCE_HASH_MISMATCH", row_id))
        for field in sorted(LEVEL_B_FORBIDDEN_PAYLOAD & ref.keys()):
            violations.append(StorageViolation("LEVEL_B_PAYLOAD_DUPLICATION_FORBIDDEN", field))
    return violations


def storage_status(level_a_rows: list[dict[str, Any]], references: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate a supplied declaration without persisting a bank."""
    violations = validate_level_a_chronology(level_a_rows) + validate_level_b_references(level_a_rows, references)
    return {"status": "STORAGE_SEPARATION_VALID" if not violations else "STORAGE_SEPARATION_BLOCKED",
            "violations": [item.code for item in violations], "writes_storage": False}
