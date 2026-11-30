"""Frozen Stage-2 validation protocol for the native PyTorch Sim09 actor.

This module is intentionally ROS-free.  It validates panel membership against
the immutable approved S8 catalog before Gazebo or a checkpoint is opened.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


class ValidationProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class ValidationCase:
    panel: str
    scenario_instance_id: str
    source_scenario_id: str
    partition: str
    catalog_sha256: str
    allow_model_selection: bool


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve(protocol_path: Path, value: str) -> Path:
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = protocol_path.parent / candidate
    return candidate.resolve()


def load_validation_protocol(path: Path) -> dict[str, Any]:
    protocol_path = path.expanduser().resolve()
    if not protocol_path.is_file():
        raise ValidationProtocolError(f"VALIDATION_PROTOCOL_NOT_FOUND:{protocol_path}")
    try:
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationProtocolError("VALIDATION_PROTOCOL_INVALID_JSON") from exc
    if protocol.get("schema_version") != "SIM09_VALIDATION_PROTOCOL_V1":
        raise ValidationProtocolError("VALIDATION_PROTOCOL_SCHEMA_MISMATCH")

    catalog = _resolve(protocol_path, str(protocol.get("catalog_path", "")))
    if not catalog.is_file():
        raise ValidationProtocolError(f"VALIDATION_CATALOG_NOT_FOUND:{catalog}")
    catalog_hash = _sha256(catalog)
    if catalog_hash != protocol.get("catalog_sha256"):
        raise ValidationProtocolError("VALIDATION_CATALOG_HASH_MISMATCH")

    for label in ("materialization_index", "handoff_index"):
        artifact = _resolve(protocol_path, str(protocol.get(f"{label}_path", "")))
        if not artifact.is_file():
            raise ValidationProtocolError(f"VALIDATION_{label.upper()}_NOT_FOUND:{artifact}")
        if _sha256(artifact) != protocol.get(f"{label}_sha256"):
            raise ValidationProtocolError(f"VALIDATION_{label.upper()}_HASH_MISMATCH")
        protocol[f"_{label}_path"] = str(artifact)

    rows = [json.loads(line) for line in catalog.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    by_id = {str(row["scenario_instance_id"]): row for row in rows}
    if len(by_id) != len(rows):
        raise ValidationProtocolError("VALIDATION_CATALOG_DUPLICATE_ID")

    panels = protocol.get("panels")
    if not isinstance(panels, dict):
        raise ValidationProtocolError("VALIDATION_PANELS_MISSING")
    required = {"quick", "full_validation", "final_test"}
    if set(panels) != required:
        raise ValidationProtocolError("VALIDATION_PANEL_SET_MISMATCH")

    ids_by_panel: dict[str, list[str]] = {}
    for name in sorted(required):
        panel = panels[name]
        ids = panel.get("scenario_instance_ids")
        if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
            raise ValidationProtocolError(f"VALIDATION_PANEL_IDS_INVALID:{name}")
        partition = panel.get("partition")
        for scenario_id in ids:
            row = by_id.get(str(scenario_id))
            if row is None:
                raise ValidationProtocolError(f"VALIDATION_SCENARIO_UNKNOWN:{scenario_id}")
            if row.get("partition") != partition:
                raise ValidationProtocolError(
                    f"VALIDATION_SCENARIO_PARTITION_MISMATCH:{name}:{scenario_id}"
                )
        ids_by_panel[name] = [str(value) for value in ids]

    within = sorted(str(row["scenario_instance_id"]) for row in rows
                    if row.get("partition") == "WITHIN_FAMILY_HOLDOUT")
    structural = sorted(str(row["scenario_instance_id"]) for row in rows
                        if row.get("partition") == "STRUCTURAL_HOLDOUT")
    if sorted(ids_by_panel["full_validation"]) != within:
        raise ValidationProtocolError("FULL_VALIDATION_MUST_EQUAL_WITHIN_FAMILY_HOLDOUT")
    if sorted(ids_by_panel["final_test"]) != structural:
        raise ValidationProtocolError("FINAL_TEST_MUST_EQUAL_STRUCTURAL_HOLDOUT")
    if not set(ids_by_panel["quick"]) < set(within):
        raise ValidationProtocolError("QUICK_PANEL_MUST_BE_PROPER_WITHIN_FAMILY_SUBSET")
    if set(ids_by_panel["full_validation"]) & set(ids_by_panel["final_test"]):
        raise ValidationProtocolError("VALIDATION_AND_FINAL_PANELS_OVERLAP")

    schedule = protocol.get("schedule", {})
    if schedule.get("counter") != "ENVIRONMENT_TRANSITIONS":
        raise ValidationProtocolError("VALIDATION_SCHEDULE_COUNTER_MISMATCH")
    if schedule.get("milestone_percentages") != [20, 40, 60, 80, 100]:
        raise ValidationProtocolError("VALIDATION_SCHEDULE_MILESTONES_MISMATCH")
    if protocol.get("selection_priority") != [
        "FEWER_COLLISIONS", "MORE_SUCCESSES", "SHORTER_ELAPSED_TIME"
    ]:
        raise ValidationProtocolError("VALIDATION_SELECTION_PRIORITY_MISMATCH")
    if protocol.get("operational_failure_outcome") != "ABORTED":
        raise ValidationProtocolError("VALIDATION_ABORT_OUTCOME_MISMATCH")

    protocol["_protocol_path"] = str(protocol_path)
    protocol["_catalog_path"] = str(catalog)
    protocol["_catalog_rows"] = by_id
    return protocol


def select_validation_case(
    protocol: dict[str, Any], *, panel: str, scenario_instance_id: str,
    allow_final_test: bool = False,
) -> ValidationCase:
    panels = protocol["panels"]
    if panel not in panels:
        raise ValidationProtocolError(f"VALIDATION_PANEL_UNKNOWN:{panel}")
    if panel == "final_test" and not allow_final_test:
        raise ValidationProtocolError("FINAL_TEST_REQUIRES_EXPLICIT_ACCESS")
    panel_spec = panels[panel]
    if scenario_instance_id not in panel_spec["scenario_instance_ids"]:
        raise ValidationProtocolError(
            f"SCENARIO_NOT_IN_VALIDATION_PANEL:{panel}:{scenario_instance_id}"
        )
    row = protocol["_catalog_rows"][scenario_instance_id]
    return ValidationCase(
        panel=panel,
        scenario_instance_id=scenario_instance_id,
        source_scenario_id=str(row.get("source_scenario_id", "")),
        partition=str(row["partition"]),
        catalog_sha256=str(protocol["catalog_sha256"]),
        allow_model_selection=bool(panel_spec["allow_model_selection"]),
    )
