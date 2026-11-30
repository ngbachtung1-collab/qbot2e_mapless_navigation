"""D4 hierarchical aggregation with explicitly separated estimands."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def aggregate_binary_runs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"status": "NOT_OBSERVABLE", "reason": "NO_RUNS"}
    total_hits = 0
    total_samples = 0
    run_rates: list[float] = []
    instance_rates: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        hits = int(row["hits"])
        samples = int(row["samples"])
        if samples <= 0 or hits < 0 or hits > samples:
            raise ValueError("require 0 <= hits <= samples and samples > 0")
        rate = hits / samples
        total_hits += hits
        total_samples += samples
        run_rates.append(rate)
        instance_rates[str(row["scenario_instance_id"])].append(rate)
    per_instance = {instance: sum(rates) / len(rates) for instance, rates in instance_rates.items()}
    return {
        "status": "PASS_SYNTHETIC",
        "pooled_sample_weighted": total_hits / total_samples,
        "equal_run_proposed": sum(run_rates) / len(run_rates),
        "equal_instance_proposed": sum(per_instance.values()) / len(per_instance),
        "run_count": len(rows),
        "instance_count": len(per_instance),
        "policy_status": "PROPOSED_AWAITING_USER_APPROVAL",
    }
