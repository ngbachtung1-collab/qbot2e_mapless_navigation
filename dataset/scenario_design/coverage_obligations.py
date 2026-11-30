"""S7 declared coverage obligations; never computes observed coverage."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


def _hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _approved_cell(rule: dict[str, Any], taxonomy_version: str) -> dict[str, Any] | None:
    bins = rule.get("bin_definitions")
    if rule.get("approval_state") != "APPROVED" or rule.get("feasibility_status") != "STATIC_PREFLIGHT_PASS":
        return None
    if not isinstance(bins, dict) or not bins:
        return None
    normalized_bins = {}
    for factor, interval in sorted(bins.items()):
        if not isinstance(interval, dict) or set(interval) != {"lower", "upper"}:
            return None
        lower, upper = float(interval["lower"]), float(interval["upper"])
        if lower >= upper:
            return None
        normalized_bins[factor] = {"lower": lower, "upper": upper}
    identity = {
        "taxonomy_version": taxonomy_version,
        "family_id": rule["family_id"],
        "subtype_path": list(rule.get("subtype_path", [])),
        "bin_definitions": normalized_bins,
    }
    return {
        "cell_id": f"CELL_{_hash(identity)[:20]}",
        **identity,
        "feasibility_status": "STATIC_PREFLIGHT_PASS",
        "source_rule_ids": list(rule.get("source_rule_ids", [])),
        "approval_state": "APPROVED",
    }


def build_coverage_obligations(
    records: list[dict[str, Any]],
    approved_family_bins: list[dict[str, Any]],
    taxonomy_version: str,
    *,
    denominator_approved: bool,
) -> dict[str, Any]:
    """Build finite declared cells and memberships without run/visit counts."""
    cells_by_id = {}
    for rule in approved_family_bins:
        cell = _approved_cell(rule, taxonomy_version)
        if cell is not None:
            cells_by_id[cell["cell_id"]] = cell
    cells = [cells_by_id[key] for key in sorted(cells_by_id)]
    memberships = []
    for record in records:
        matched = []
        factors = record.get("factor_values")
        if record.get("primary_family") not in {None, "UNKNOWN"} and isinstance(factors, dict):
            for cell in cells:
                if cell["family_id"] != record["primary_family"]:
                    continue
                if all(factor in factors and interval["lower"] <= float(factors[factor]) < interval["upper"]
                       for factor, interval in cell["bin_definitions"].items()):
                    matched.append(cell["cell_id"])
        if matched:
            for cell_id in matched:
                memberships.append({"scenario_instance_id": record["scenario_instance_id"], "cell_id": cell_id,
                                    "taxonomy_version": taxonomy_version, "membership_status": "DECLARED_MEMBER",
                                    "reason": "APPROVED_FACTOR_INTERVAL_MATCH"})
        else:
            reason = "UNRESOLVED_PRIMARY_FAMILY" if record.get("primary_family") in {None, "UNKNOWN"} else \
                     "MISSING_FACTOR_VALUES" if not isinstance(factors, dict) else "NO_APPROVED_INTERVAL_MATCH"
            memberships.append({"scenario_instance_id": record["scenario_instance_id"], "cell_id": "CELL_UNRESOLVED",
                                "taxonomy_version": taxonomy_version, "membership_status": "UNRESOLVED", "reason": reason})
    finite = denominator_approved and bool(cells) and all(item["cell_id"] != "CELL_UNRESOLVED" for item in memberships)
    return {
        "cells": cells,
        "memberships": memberships,
        "manifest": {
            "taxonomy_version": taxonomy_version,
            "declared_feasible_cell_count": len(cells) if finite else None,
            "denominator_status": "APPROVED_FINITE" if finite else "DENOMINATOR_UNKNOWN",
            "bin_edge_policy": "LOWER_INCLUSIVE_UPPER_EXCLUSIVE",
            "observed_coverage_computed": False,
        },
    }


def write_coverage_obligations(result: dict[str, Any], output_directory: Path) -> dict[str, str]:
    """Write S-owned declarations only; no run or observation source is accepted."""
    output_directory.mkdir(parents=True, exist_ok=True)
    cells_path = output_directory / "coverage_obligations.jsonl"
    memberships_path = output_directory / "scenario_cell_membership.csv"
    manifest_path = output_directory / "coverage_manifest.yaml"
    cells_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in result["cells"]), encoding="utf-8")
    with memberships_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["scenario_instance_id", "cell_id", "taxonomy_version", "membership_status", "reason"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result["memberships"])
    manifest_path.write_text(yaml.safe_dump(result["manifest"], sort_keys=True), encoding="utf-8")
    return {"coverage_obligations": str(cells_path), "scenario_cell_membership": str(memberships_path),
            "coverage_manifest": str(manifest_path)}
