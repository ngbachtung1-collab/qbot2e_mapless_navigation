#!/usr/bin/env python3
"""Produce a collection handoff only after every scrambled placement is certified."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scenario_materializer import verify_gazebo_evidence


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote fully certified scrambled start/goal variants")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--materialization-index", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--approval-id", required=True)
    args = parser.parse_args()
    catalog = rows(args.catalog.resolve())
    index = json.loads(args.materialization_index.resolve().read_text(encoding="utf-8"))
    by_id = {entry["scenario_instance_id"]: entry for entry in index.get("entries", [])}
    output: list[dict] = []
    for record in catalog:
        entry = by_id.get(record["scenario_instance_id"])
        if entry is None or entry.get("status") != "GAZEBO_CERTIFIED":
            raise RuntimeError(f"uncertified materialization: {record['scenario_instance_id']}")
        manifest_path = Path(entry["manifest_path"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        evidence_path = Path(str(manifest.get("gazebo_evidence_path", "")))
        if not evidence_path.is_file() or verify_gazebo_evidence(
                manifest, json.loads(evidence_path.read_text(encoding="utf-8"))
        )["status"] != "PASS_REAL":
            raise RuntimeError(f"invalid Gazebo certificate: {record['scenario_instance_id']}")
        promoted = dict(record)
        promoted.update({
            "approval_state": "APPROVED",
            "reviewer_status": "APPROVED",
            "reviewer_decision_id": args.approval_id,
            "partition": "TRAIN_POOL",
            "live_feasibility_status": "GAZEBO_CERTIFIED",
            "live_feasibility_evidence_id": f"GZCERT_{sha256(evidence_path)[:20]}",
        })
        output.append(promoted)
    if len(output) != len(catalog) or not output:
        raise RuntimeError("empty or incomplete promotion")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in output),
                        encoding="utf-8")
    print(json.dumps({
        "status": "HANDOFF_READY", "scenario_count": len(output),
        "manifest": str(args.out.resolve()), "manifest_sha256": sha256(args.out.resolve()),
        "materialization_index": str(args.materialization_index.resolve()),
        "materialization_index_sha256": sha256(args.materialization_index.resolve()),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
