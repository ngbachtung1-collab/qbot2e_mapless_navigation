"""D11 observed coverage counting without inventing catalog denominators."""

from __future__ import annotations

from typing import Any


def scenario_coverage(observations: list[dict[str, Any]], declared_cells: set[str] | None) -> dict[str, Any]:
    observed_pairs = {
        (str(row["scenario_instance_id"]), str(row["cell_id"]))
        for row in observations
        if row.get("membership_status") == "MATCHED" and row.get("cell_id")
    }
    observed_cells = {cell_id for _, cell_id in observed_pairs}
    result: dict[str, Any] = {
        "observed_instance_cell_pairs": len(observed_pairs),
        "observed_distinct_cells": len(observed_cells),
        "observed_cell_ids": sorted(observed_cells),
    }
    if declared_cells is None:
        result.update({"denominator_status": "DENOMINATOR_UNKNOWN", "declared_cell_count": None, "saturation": None})
    else:
        result.update({
            "denominator_status": "APPROVED_DECLARED_CELLS",
            "declared_cell_count": len(declared_cells),
            "saturation": (len(observed_cells & declared_cells) / len(declared_cells)) if declared_cells else None,
        })
    return result


def behavior_coverage(segments: list[dict[str, Any]]) -> dict[str, Any]:
    accepted = {
        str(row["behavior_signature"])
        for row in segments
        if row.get("review_status") == "ACCEPTED" and row.get("behavior_signature")
    }
    return {
        "confirmed_behavior_count": len(accepted),
        "confirmed_behavior_signatures": sorted(accepted),
        "unreviewed_counted": False,
        "sufficiency_claim": False,
    }
