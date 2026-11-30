#!/usr/bin/env python3
"""Derive a review-only S7 coverage proposal from frozen geometry.

The output is explicitly PROPOSED_NOT_APPROVED.  It calculates only immutable
geometry factors and never writes coverage obligations or a denominator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from geometry_classifier import obstacle_boxes, segment_box_distance


GOAL_DISTANCE_BINS = ((1.35, 1.58), (1.58, 1.82), (1.82, 2.05))
DIRECT_OBSTACLE_DISTANCE_BINS = ((0.18, 0.75), (0.75, 0.95), (0.95, 2.18))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _index(value: float, bins: tuple[tuple[float, float], ...]) -> int | None:
    for index, (lower, upper) in enumerate(bins):
        if lower <= value < upper or (index == len(bins) - 1 and value <= upper):
            return index
    return None


def factors(record: dict[str, Any]) -> dict[str, float]:
    start = (float(record["start"]["x"]), float(record["start"]["y"]))
    goal = (float(record["goal"]["x"]), float(record["goal"]["y"]))
    nearest = min(segment_box_distance(start, goal, box)
                  for obstacle in record["obstacles"] for box in obstacle_boxes(obstacle, 0.0))
    return {
        "goal_distance_m": math.dist(start, goal),
        "nearest_obstacle_distance_to_direct_goal_segment_m": nearest,
    }


def build_proposal(catalog: Path) -> dict[str, Any]:
    records = [json.loads(line) for line in catalog.read_text(encoding="utf-8").splitlines() if line.strip()]
    assignments: list[dict[str, Any]] = []
    cells = Counter()
    variants = Counter()
    out_of_range = []
    for record in records:
        values = factors(record)
        goal_bin = _index(values["goal_distance_m"], GOAL_DISTANCE_BINS)
        obstacle_bin = _index(values["nearest_obstacle_distance_to_direct_goal_segment_m"], DIRECT_OBSTACLE_DISTANCE_BINS)
        if goal_bin is None or obstacle_bin is None:
            out_of_range.append(record["scenario_instance_id"])
            cell_id = None
        else:
            cell_id = f"PROPOSED_OPEN_G{goal_bin + 1}_O{obstacle_bin + 1}"
            cells[cell_id] += 1
        variant_set = sorted(record.get("geometry_variants", []))
        variants.update(variant_set)
        assignments.append({
            "scenario_instance_id": record["scenario_instance_id"],
            "primary_family": record["primary_family"],
            "factor_values": values,
            "proposed_cell_id": cell_id,
            "geometry_variants": variant_set,
        })
    return {
        "schema_version": "scenario-coverage-proposal-1.0",
        "status": "PROPOSED_NOT_APPROVED",
        "source_catalog_path": str(catalog.resolve()),
        "source_catalog_sha256": sha256(catalog),
        "scenario_count": len(records),
        "family": "OPEN_GOAL_APPROACH",
        "proposed_factor_definitions": {
            "goal_distance_m": {
                "unit": "m", "formula": "Euclidean start-to-goal distance",
                "reason": "changes the required travel extent",
                "bins": [{"lower": lo, "upper": hi} for lo, hi in GOAL_DISTANCE_BINS],
            },
            "nearest_obstacle_distance_to_direct_goal_segment_m": {
                "unit": "m", "formula": "minimum raw obstacle-outline distance to the start-goal segment",
                "reason": "separates open routes by nearby-obstacle influence without changing family classification",
                "bins": [{"lower": lo, "upper": hi} for lo, hi in DIRECT_OBSTACLE_DISTANCE_BINS],
            },
        },
        "proposed_cross_product_cell_count": len(GOAL_DISTANCE_BINS) * len(DIRECT_OBSTACLE_DISTANCE_BINS),
        "proposed_cell_counts": dict(sorted(cells.items())),
        "geometry_variant_occurrences": dict(sorted(variants.items())),
        "out_of_range_scenario_ids": out_of_range,
        "assignments": assignments,
        "not_approved": [
            "factor boundaries", "finite coverage denominator", "coverage obligations", "scenario cell membership",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a review-only S7 coverage proposal")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    proposal = build_proposal(args.catalog)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(proposal, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: proposal[key] for key in (
        "status", "scenario_count", "proposed_cross_product_cell_count", "proposed_cell_counts", "out_of_range_scenario_ids",
    )}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
