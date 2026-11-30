"""D6 source-preserving reward and return summaries."""

from __future__ import annotations

from typing import Any

import numpy as np


def summarize_run_rewards(values: list[float | None], gamma: float | None = None) -> dict[str, Any]:
    finite = np.asarray([float(value) for value in values if value is not None and np.isfinite(float(value))], dtype=np.float64)
    missing = len(values) - finite.size
    complete = missing == 0
    summary: dict[str, Any] = {
        "n_valid_values": int(finite.size),
        "n_missing_values": int(missing),
        "n_positive": int(np.count_nonzero(finite > 0.0)),
        "n_zero": int(np.count_nonzero(finite == 0.0)),
        "n_negative": int(np.count_nonzero(finite < 0.0)),
        "undiscounted_return": float(np.sum(finite)) if complete else None,
        "return_status": "COMPLETE" if complete else "INCOMPLETE_REWARD_SERIES",
        "diagnostic_quality_claim": False,
    }
    if finite.size:
        quantiles = np.quantile(finite, [0.05, 0.25, 0.5, 0.75, 0.95])
        summary.update({
            "mean": float(np.mean(finite)), "std": float(np.std(finite)),
            "q05": float(quantiles[0]), "q25": float(quantiles[1]),
            "median": float(quantiles[2]), "q75": float(quantiles[3]),
            "q95": float(quantiles[4]), "iqr": float(quantiles[3] - quantiles[1]),
            "min": float(np.min(finite)), "max": float(np.max(finite)),
        })
    if gamma is None:
        summary.update({"discounted_return": None, "discount_status": "NOT_OBSERVABLE"})
    elif not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must lie in [0,1]")
    elif not complete:
        summary.update({"discounted_return": None, "discount_status": "INCOMPLETE_REWARD_SERIES"})
    else:
        reward_array = np.asarray(values, dtype=np.float64)
        weights = np.power(gamma, np.arange(reward_array.size, dtype=np.float64))
        summary.update({"discounted_return": float(np.sum(weights * reward_array)), "discount_status": "COMPLETE"})
    return summary


def fixed_histogram(values: list[float | None], edges: list[float], edges_version: str) -> dict[str, Any]:
    bins = np.asarray(edges, dtype=np.float64)
    if bins.ndim != 1 or bins.size < 2 or not np.all(np.diff(bins) > 0.0):
        raise ValueError("histogram edges must be strictly increasing")
    finite = np.asarray([float(value) for value in values if value is not None and np.isfinite(float(value))], dtype=np.float64)
    invalid_count = len(values) - finite.size
    in_range = finite[(finite >= bins[0]) & (finite <= bins[-1])]
    out_of_range = int(finite.size - in_range.size)
    counts, _ = np.histogram(in_range, bins=bins)
    denominator = int(finite.size)
    return {
        "bin_edges_version": edges_version,
        "edges": bins.tolist(),
        "raw_counts": counts.tolist(),
        "probability_mass": (counts / denominator).tolist() if denominator else [0.0] * len(counts),
        "n_valid": denominator,
        "invalid_count": invalid_count,
        "out_of_range_count": out_of_range,
    }
