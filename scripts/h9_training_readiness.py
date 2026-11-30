#!/usr/bin/env python3
"""Fail-closed H3/H9 training readiness gate for the unified pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch


def _load(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def evaluate_readiness(
    *,
    integration_state: dict[str, Any],
    quota_summary: dict[str, Any] | None,
    handoff_manifest: dict[str, Any] | None,
    training_authorized: bool,
    cuda_available: bool,
) -> dict[str, Any]:
    stages = {
        str(row.get("stage")): row
        for row in integration_state.get("stages", [])
        if isinstance(row, dict)
    }
    collection_stage = stages.get("08-09", {})
    quota_ready = bool(
        quota_summary
        and quota_summary.get("status") == "READY_TO_FREEZE"
        and quota_summary.get("freeze_allowed") is True
        and quota_summary.get("banks", {}).get("EXPERT_KEYBOARD", {}).get("accepted_count") == 5998
        and quota_summary.get("banks", {}).get("AUTONOMOUS_EXPLORATION", {}).get("accepted_count") == 2968
    )
    handoff_ready = bool(
        handoff_manifest
        and handoff_manifest.get("status") == "C6_HANDOFF_INDEXES_READY"
        and handoff_manifest.get("source_counts", {}).get("level_a") == 8966
        and handoff_manifest.get("source_counts", {}).get("level_b") == 8966
    )
    checks = {
        "explicit_h9_training_authorization": bool(training_authorized),
        "collection_stage_pass_real": collection_stage.get("status") == "PASS_REAL",
        "exact_frozen_5998_expert_2968_autonomous_banks": quota_ready,
        "c6_handoff_has_8966_level_a_and_level_b_rows": handoff_ready,
        "cuda_device_available_for_extended_run": bool(cuda_available),
    }
    blockers = [name for name, passed in checks.items() if not passed]
    return {
        "schema_version": "h9-training-readiness-1.0",
        "status": "READY_FOR_H9_TRAINING" if not blockers else "BLOCKED_H9_TRAINING",
        "ready": not blockers,
        "checks": checks,
        "blockers": blockers,
        "collection_stage_status": collection_stage.get("status", "MISSING"),
        "scope": "NATIVE_PYTORCH_SIM09_H9_1P57_RADPS",
        "execution_performed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--integration-state", type=Path, required=True)
    parser.add_argument("--quota-summary", type=Path)
    parser.add_argument("--handoff-manifest", type=Path)
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    report = evaluate_readiness(
        integration_state=_load(args.integration_state) or {},
        quota_summary=_load(args.quota_summary),
        handoff_manifest=_load(args.handoff_manifest),
        training_authorized=args.authorized,
        cuda_available=torch.cuda.is_available(),
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["ready"] else 2)


if __name__ == "__main__":
    main()
