#!/usr/bin/env python3
"""Derive the autonomous-only v11 pool without changing certified source rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--audit-path", type=Path, required=True)
    parser.add_argument("--exclude", action="append", default=[])
    args = parser.parse_args()

    source = args.source_manifest.resolve()
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    excluded = set(args.exclude)
    source_ids = {str(row.get("scenario_instance_id")) for row in rows}
    unknown = excluded - source_ids
    if unknown:
        raise ValueError(f"excluded IDs are not in source manifest: {sorted(unknown)}")
    selected = [row for row in rows if str(row["scenario_instance_id"]) not in excluded]
    if not selected:
        raise ValueError("autonomous pool must not be empty")
    if any(row.get("partition") != "TRAIN_POOL" for row in selected):
        raise ValueError("autonomous pool must contain only TRAIN_POOL rows")
    if any(row.get("live_feasibility_status") != "GAZEBO_CERTIFIED" for row in selected):
        raise ValueError("autonomous pool must contain only Gazebo-certified rows")

    output = args.output_manifest.resolve()
    audit = args.audit_path.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in selected)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(output)
    atomic_json(audit, {
        "schema_version": "autonomous-v11-scenario-pool-1.0",
        "source_manifest": str(source),
        "source_manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "pool_manifest": str(output),
        "pool_manifest_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "selected_count": len(selected),
        "excluded_scenario_instance_ids": sorted(excluded),
        "selection_reason": (
            "USER_DIRECTIVE_2026-10-25_USE_REMAINING_V11_REPLAY_SCENARIOS_FOR_AUTONOMOUS_COLLECTION"),
    })


if __name__ == "__main__":
    main()
