"""Strict optional producers for the read-only training observer.

Call these only with measured values from real sampler/probe/evaluation paths.
They never select samples, call an actor, or change a checkpoint.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np


def _append(path: Path, fields: tuple[str, ...], row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8", buffering=1) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def append_actual_sample_counts(path: str | Path, *, critic_update: int, sampled_sources: list[str]) -> None:
    """Log one completed real minibatch; duplicate draws count separately."""
    allowed = {"EXPERT", "FREE_EXPLORE", "ONLINE_TRAINING"}
    if critic_update < 0 or not sampled_sources or set(sampled_sources) - allowed:
        raise ValueError("require a nonempty actual source label for every sampled element")
    counts = Counter(sampled_sources)
    _append(Path(path), ("critic_update", "batch_size", "expert_draws", "free_explore_draws", "online_training_draws"), {
        "critic_update": critic_update, "batch_size": len(sampled_sources),
        "expert_draws": counts["EXPERT"], "free_explore_draws": counts["FREE_EXPLORE"],
        "online_training_draws": counts["ONLINE_TRAINING"],
    })


def append_fixed_probe_summary(path: str | Path, *, critic_update: int, probe_bank_hash: str,
                               raw_actor_actions: np.ndarray, saturation_epsilon: float) -> None:
    """Log pre-noise normalized N×2 actor outputs from one immutable H9 bank."""
    values = np.asarray(raw_actor_actions, dtype=np.float64)
    if critic_update < 0 or not probe_bank_hash or values.ndim != 2 or values.shape[1] != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("require critic update, immutable probe hash, and finite N×2 outputs")
    if not 0 < saturation_epsilon < 0.5 or np.any(values[:, 0] < 0) or np.any(values[:, 0] > 1) or np.any(values[:, 1] < -1) or np.any(values[:, 1] > 1):
        raise ValueError("invalid actor range or saturation epsilon")
    epsilon = saturation_epsilon
    linear = np.mean((values[:, 0] <= epsilon) | (values[:, 0] >= 1 - epsilon))
    angular = np.mean((values[:, 1] <= -1 + epsilon) | (values[:, 1] >= 1 - epsilon))
    _append(Path(path), ("critic_update", "probe_bank_hash", "saturation_epsilon", "num_probes", "linear_saturation_fraction", "angular_saturation_fraction"), {
        "critic_update": critic_update, "probe_bank_hash": probe_bank_hash, "saturation_epsilon": epsilon,
        "num_probes": len(values), "linear_saturation_fraction": f"{linear:.10f}",
        "angular_saturation_fraction": f"{angular:.10f}",
    })
