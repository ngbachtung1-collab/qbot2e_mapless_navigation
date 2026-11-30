"""D3 run and scenario-instance reporting primitives."""

from __future__ import annotations

from collections import Counter
from math import atan2, cos, isfinite, sin
from typing import Any

import numpy as np


def feature_summary(values: list[float | None], edges: list[float], lags: list[int]) -> dict[str, Any]:
    """Summarize a linear feature while retaining invalid and tail counts."""
    valid = np.asarray([float(v) for v in values if v is not None and isfinite(float(v))], dtype=np.float64)
    bins = np.asarray(edges, dtype=np.float64)
    if bins.ndim != 1 or bins.size < 2 or not np.all(np.diff(bins) > 0):
        raise ValueError("bin edges must be strictly increasing")
    in_range = valid[(valid >= bins[0]) & (valid <= bins[-1])]
    counts, _ = np.histogram(in_range, bins=bins)
    result: dict[str, Any] = {
        "valid_count": int(valid.size), "invalid_count": len(values) - int(valid.size),
        "bin_edges": bins.tolist(), "histogram_counts": counts.tolist(),
        "out_of_range_count": int(valid.size - in_range.size), "autocorrelation": {},
    }
    if valid.size:
        q = np.quantile(valid, [.05, .25, .50, .75, .95])
        result.update({"min": float(valid.min()), "max": float(valid.max()),
                       "q05": float(q[0]), "q25": float(q[1]), "median": float(q[2]),
                       "q75": float(q[3]), "q95": float(q[4]),
                       "mean": float(valid.mean()), "std": float(valid.std())})
    for lag in lags:
        if lag <= 0:
            raise ValueError("autocorrelation lags must be positive")
        if valid.size <= lag or np.std(valid[:-lag]) == 0 or np.std(valid[lag:]) == 0:
            result["autocorrelation"][str(lag)] = None
        else:
            result["autocorrelation"][str(lag)] = float(np.corrcoef(valid[:-lag], valid[lag:])[0, 1])
    return result


def circular_summary(values_rad: list[float | None], edges_rad: list[float]) -> dict[str, Any]:
    """Circular summary using wrapped angles and a resultant, not linear mean."""
    valid = np.asarray([float(v) for v in values_rad if v is not None and isfinite(float(v))], dtype=np.float64)
    wrapped = np.arctan2(np.sin(valid), np.cos(valid))
    base = feature_summary(wrapped.tolist(), edges_rad, [])
    base.pop("mean", None)
    if wrapped.size:
        mean_sin, mean_cos = float(np.mean(np.sin(wrapped))), float(np.mean(np.cos(wrapped)))
        base["circular_mean_rad"] = atan2(mean_sin, mean_cos)
        base["resultant_length"] = (mean_sin ** 2 + mean_cos ** 2) ** .5
    base["statistic_kind"] = "CIRCULAR"
    return base


def visited_extent(poses: list[dict[str, float]], world_extent: dict[str, float] | None = None) -> dict[str, Any]:
    if not poses:
        return {"status": "NOT_OBSERVABLE", "reason": "NO_RECORDED_POSE", "world_extent": world_extent}
    xs, ys = [float(p["x"]) for p in poses], [float(p["y"]) for p in poses]
    return {"status": "OBSERVED", "visited_extent": {"min_x": min(xs), "max_x": max(xs),
            "min_y": min(ys), "max_y": max(ys)}, "world_extent": world_extent,
            "interpretation": "VISITED_TRAJECTORY_EXTENT_NOT_WORLD_AREA"}


def run_capability_report(run: dict[str, Any]) -> dict[str, Any]:
    """Expose missing D3 layers instead of constructing them from episode rows."""
    capabilities = {}
    required = {
        "trajectory": "poses", "actor_inputs": "actor_inputs", "raw_depth": "raw_depth_refs",
        "actions_and_commands": "actions", "rewards": "rewards", "behaviors": "behavior_segments",
    }
    for name, field in required.items():
        capabilities[name] = {"status": "AVAILABLE"} if run.get(field) else {
            "status": "NOT_RECORDED", "reason": f"MISSING_{field.upper()}"}
    return {
        "run_id": run["run_id"], "scenario_instance_id": run.get("scenario_instance_id", "UNKNOWN"),
        "family_id": run.get("family_id", "UNKNOWN"), "terminal_outcome": run.get("terminal_outcome", "UNKNOWN"),
        "episode_length_steps": run.get("episode_length_steps"), "capabilities": capabilities,
    }


def aggregate_instance(run_reports: list[dict[str, Any]]) -> dict[str, Any]:
    if not run_reports:
        raise ValueError("at least one run is required")
    instance_ids = {r["scenario_instance_id"] for r in run_reports}
    if len(instance_ids) != 1:
        raise ValueError("cannot aggregate different scenario instances")
    run_ids = [r["run_id"] for r in run_reports]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("duplicate run_id")
    return {"scenario_instance_id": next(iter(instance_ids)), "run_count": len(run_reports),
            "independent_scenario_instance_count": 1,
            "outcome_counts": dict(sorted(Counter(r.get("terminal_outcome", "UNKNOWN") for r in run_reports).items())),
            "interpretation": "REPEATED_RUNS_OF_ONE_INSTANCE"}

