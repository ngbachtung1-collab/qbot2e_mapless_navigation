#!/usr/bin/env python3
"""Resumable sequential Gazebo certification for a staged scenario catalog."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Callable

from catalog_migration import audit_staged
from gazebo_smoke_scene import smoke_scene
from scenario_materializer import verify_gazebo_evidence


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _already_valid(entry: dict[str, Any]) -> bool:
    manifest_path = Path(entry["manifest_path"])
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    evidence_path = Path(str(manifest.get("gazebo_evidence_path", "")))
    if entry.get("status") != "GAZEBO_CERTIFIED" or manifest.get("status") != "GAZEBO_CERTIFIED":
        return False
    if not evidence_path.is_file():
        return False
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    return verify_gazebo_evidence(manifest, evidence)["status"] == "PASS_REAL"


def certify_staged_catalog(
    staged_root: Path,
    resource_path: Path,
    *,
    max_scenes: int | None = None,
    partition_prefix: str = "qbot_contact_v2",
    runner: Callable[..., dict[str, Any]] = smoke_scene,
) -> dict[str, Any]:
    """Certify pending entries one at a time and persist progress after each run."""
    if max_scenes is not None and max_scenes < 1:
        raise ValueError("max_scenes must be positive")
    staged = staged_root.resolve()
    index_path = staged / "materialization_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    report_path = staged / "certification_progress.json"
    report = {
        "schema_version": "scenario-catalog-certification-progress-1.0",
        "execution_mode": "SEQUENTIAL_ISOLATED_HEADLESS_NO_TRAINING_NO_INFERENCE_NO_COLLECTION",
        "staged_root": str(staged),
        "attempted_this_run": 0,
        "certified_before_run": 0,
        "certified_after_run": 0,
        "failures": [],
        "status": "RUNNING",
    }
    _write_json(report_path, report)

    completed = 0
    for ordinal, entry in enumerate(index.get("entries", []), start=1):
        # smoke_scene refreshes the central index; reload before every decision.
        current = json.loads(index_path.read_text(encoding="utf-8"))
        entry = current["entries"][ordinal - 1]
        if _already_valid(entry):
            report["certified_before_run"] += 1
            continue
        if max_scenes is not None and completed >= max_scenes:
            break
        scenario_id = entry["scenario_instance_id"]
        manifest_path = Path(entry["manifest_path"])
        partition = f"{partition_prefix}_{ordinal:03d}_{scenario_id[-8:]}"
        report["attempted_this_run"] += 1
        try:
            runner(
                manifest_path=manifest_path,
                resource_path=resource_path.resolve(),
                partition=partition,
            )
            completed += 1
        except Exception as exc:
            report["failures"].append({
                "scenario_instance_id": scenario_id,
                "exception_type": type(exc).__name__,
                "message": str(exc),
            })
            report["status"] = "STOPPED_ON_FAILURE"
            _write_json(report_path, report)
            raise
        report["last_certified_scenario_instance_id"] = scenario_id
        _write_json(report_path, report)

    refreshed = json.loads(index_path.read_text(encoding="utf-8"))
    report["certified_after_run"] = sum(
        1 for entry in refreshed.get("entries", []) if _already_valid(entry)
    )
    report["remaining"] = refreshed.get("scenario_count", 0) - report["certified_after_run"]
    report["status"] = "ALL_CERTIFIED" if report["remaining"] == 0 else "PAUSED_RESUMABLE"
    _write_json(report_path, report)
    if report["remaining"] == 0:
        report["promotion_audit"] = audit_staged(staged)
        _write_json(report_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequentially certify a staged scenario catalog")
    parser.add_argument("--staged-root", type=Path, required=True)
    parser.add_argument("--resource-path", type=Path, required=True)
    parser.add_argument("--max-scenes", type=int)
    parser.add_argument("--partition-prefix", default="qbot_contact_v2")
    args = parser.parse_args()
    result = certify_staged_catalog(
        args.staged_root, args.resource_path,
        max_scenes=args.max_scenes, partition_prefix=args.partition_prefix,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
