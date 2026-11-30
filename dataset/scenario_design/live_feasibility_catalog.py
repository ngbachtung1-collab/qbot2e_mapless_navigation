#!/usr/bin/env python3
"""Join immutable scenarios to independently verified Gazebo certificates."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from scenario_materializer import verify_gazebo_evidence


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_live_candidate(candidate: dict[str, Any], generated_root: Path) -> dict[str, Any]:
    identifier = candidate["scenario_instance_id"]
    manifest_path = generated_root / identifier / "materialization_manifest.json"
    issues: list[str] = []
    manifest: dict[str, Any] = {}
    evidence: dict[str, Any] = {}
    evidence_path: Path | None = None
    if not manifest_path.is_file():
        issues.append("MATERIALIZATION_MANIFEST_MISSING")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("scenario_instance_id") != identifier:
            issues.append("SCENARIO_ID_MISMATCH")
        if manifest.get("configuration_hash") != candidate.get("configuration_hash"):
            issues.append("CONFIGURATION_HASH_MISMATCH")
        if manifest.get("status") != "GAZEBO_CERTIFIED":
            issues.append("MATERIALIZATION_NOT_CERTIFIED")
        raw_evidence_path = manifest.get("gazebo_evidence_path")
        if not isinstance(raw_evidence_path, str) or not raw_evidence_path:
            issues.append("GAZEBO_EVIDENCE_PATH_MISSING")
        else:
            evidence_path = Path(raw_evidence_path)
            if not evidence_path.is_file():
                issues.append("GAZEBO_EVIDENCE_FILE_MISSING")
            else:
                evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
                verification = verify_gazebo_evidence(manifest, evidence)
                issues.extend(f"LIVE_EVIDENCE:{issue}" for issue in verification["issues"])
    passed = not issues
    evidence_sha256 = _sha256(evidence_path) if passed and evidence_path is not None else None
    return {
        "schema_version": "scenario-live-feasibility-1.0",
        "scenario_instance_id": identifier,
        "configuration_hash": candidate["configuration_hash"],
        "live_feasibility_status": "GAZEBO_CERTIFIED" if passed else "LIVE_FEASIBILITY_FAILED",
        "live_feasibility_evidence_id": f"GZCERT_{evidence_sha256[:20]}" if evidence_sha256 else None,
        "materialization_manifest_path": str(manifest_path.resolve()),
        "materialization_manifest_sha256": _sha256(manifest_path) if manifest_path.is_file() else None,
        "gazebo_evidence_path": str(evidence_path.resolve()) if evidence_path is not None else None,
        "gazebo_evidence_sha256": evidence_sha256,
        "gazebo_version": evidence.get("gazebo_version"),
        "certificate_schema_version": evidence.get("schema_version"),
        "reset_check_count": len(evidence.get("reset_checks", [])) if evidence else 0,
        "issues": issues,
        "claims_withheld": ["kinematic executability", "policy solvability", "navigation success"],
    }


def build_live_feasibility_catalog(catalog_path: Path, generated_root: Path,
                                   output_path: Path, summary_path: Path) -> dict[str, Any]:
    candidates = [json.loads(line) for line in catalog_path.read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    identifiers = [row.get("scenario_instance_id") for row in candidates]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("duplicate scenario_instance_id in candidate catalog")
    rows = [verify_live_candidate(candidate, generated_root) for candidate in candidates]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                           encoding="utf-8")
    counts = Counter(row["live_feasibility_status"] for row in rows)
    summary = {
        "schema_version": "scenario-live-feasibility-summary-1.0",
        "source_catalog_path": str(catalog_path.resolve()),
        "source_catalog_sha256": _sha256(catalog_path),
        "generated_root": str(generated_root.resolve()),
        "live_feasibility_path": str(output_path.resolve()),
        "live_feasibility_sha256": _sha256(output_path),
        "scenario_count": len(rows),
        "status_counts": dict(sorted(counts.items())),
        "status": "PASS_REAL" if counts == {"GAZEBO_CERTIFIED": len(rows)} and rows else "LIVE_FEASIBILITY_INCOMPLETE",
        "gazebo_started": False,
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and catalog existing Gazebo certificates")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--generated-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_live_feasibility_catalog(
        args.catalog, args.generated_root, args.out, args.summary
    ), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
