#!/usr/bin/env python3
"""Create an S2 family-review queue without approving unresolved classifications."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from geometry_classifier import classify_provisional


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def review_record(record: dict[str, Any]) -> dict[str, Any]:
    classification = classify_provisional(record)
    unresolved = [name for name, value in classification.get("predicate_evidence", {}).items()
                  if value == "UNRESOLVED"]
    return {
        "schema_version": "scenario-family-review-1.0",
        "scenario_instance_id": record["scenario_instance_id"],
        "configuration_hash": record["configuration_hash"],
        "source_scenario_id": record.get("source_scenario_id"),
        "provisional_result": classification,
        "review_state": "PENDING" if classification["primary_family"] == "UNKNOWN" else "READY_FOR_REVIEW",
        "unresolved_predicates": unresolved,
        "required_evidence": (
            ["complete named corridor audit", "complete route-interaction audit"]
            if unresolved else []
        ),
        "approved_primary_family": None,
        "outcome_used_for_classification": False,
    }


def build_review_catalog(catalog_path: Path, output_path: Path, summary_path: Path,
                         route_evidence_path: Path | None = None) -> dict[str, Any]:
    candidates = [json.loads(line) for line in catalog_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if route_evidence_path is not None:
        route_by_id = {row["scenario_instance_id"]: row for row in
                       (json.loads(line) for line in route_evidence_path.read_text(encoding="utf-8").splitlines() if line.strip())}
        for candidate in candidates:
            route = route_by_id.get(candidate["scenario_instance_id"])
            if route is not None and route.get("configuration_hash") == candidate.get("configuration_hash"):
                candidate["route_evidence"] = route["route_evidence"]
    rows = [review_record(candidate) for candidate in candidates]
    if len({row["scenario_instance_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate scenario_instance_id in candidate catalog")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    states = Counter(row["review_state"] for row in rows)
    predicate_states = Counter(
        (name, str(value))
        for row in rows
        for name, value in row["provisional_result"].get("predicate_evidence", {}).items()
    )
    summary = {
        "schema_version": "scenario-family-review-summary-1.0",
        "source_catalog_path": str(catalog_path.resolve()),
        "source_catalog_sha256": _sha256(catalog_path),
        "review_catalog_path": str(output_path.resolve()),
        "review_catalog_sha256": _sha256(output_path),
        "route_evidence_sha256": _sha256(route_evidence_path) if route_evidence_path else None,
        "scenario_count": len(rows),
        "review_state_counts": dict(sorted(states.items())),
        "predicate_state_counts": {
            f"{name}:{value}": count for (name, value), count in sorted(predicate_states.items())
        },
        "approved_family_count": 0,
        "status": "REVIEW_REQUIRED" if any(row["review_state"] == "PENDING" for row in rows) else "READY_FOR_REVIEW",
        "claims_withheld": ["approved family", "partition", "coverage-cell membership"],
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a non-approving family review queue")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--route-evidence", type=Path)
    args = parser.parse_args()
    print(json.dumps(build_review_catalog(args.catalog, args.out, args.summary, args.route_evidence), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
