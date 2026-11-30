#!/usr/bin/env python3
"""Validate the unified pipeline's offline evidence ledger and artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def validate(project_root: Path) -> dict[str, Any]:
    pipeline_root = project_root / "dataset/dataset_pipeline_unified"
    state_path = pipeline_root / "integration_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys)
    yaml_paths = sorted(pipeline_root.glob("*.yaml"))
    for path in yaml_paths:
        yaml.safe_load(path.read_text(encoding="utf-8"))
    missing: list[str] = []
    artifact_count = 0
    for stage in state["stages"]:
        for reference in stage.get("artifact_refs", []):
            artifact_count += 1
            if not (project_root / reference).is_file():
                missing.append(reference)
    permitted = {
        "NOT_STARTED", "READY", "RUNNING", "PASS_SYNTHETIC", "PASS_REAL",
        "BLOCKED_SOURCE", "BLOCKED_APPROVAL", "BLOCKED_ENVIRONMENT",
        "BLOCKED_RECONCILIATION", "NOT_OBSERVABLE", "FAILED_TEST",
        "AWAITING_USER_ACCEPTANCE",
    }
    invalid_statuses = sorted({stage["status"] for stage in state["stages"] if stage["status"] not in permitted})
    if missing or invalid_statuses:
        raise ValueError(f"missing_artifacts={missing}, invalid_statuses={invalid_statuses}")
    return {
        "status": "PASS_SYNTHETIC",
        "stage_count": len(state["stages"]),
        "artifact_reference_count": artifact_count,
        "yaml_manifest_count": len(yaml_paths),
        "overall_status": state["overall_status"],
        "missing_artifacts": missing,
        "invalid_statuses": invalid_statuses,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(validate(args.project_root.resolve()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
