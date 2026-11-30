"""Deterministic, source-aware replay selection for the Training Manager.

This module selects immutable transition references only.  It does not alter
the existing TD3 update, frozen source rows, reward, or network architecture.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import random
from typing import Any


SOURCE_ORDER = ("EXPERT", "FREE_EXPLORE", "ONLINE_TRAINING")
TRAIN_ONLY = "TRAIN_POOL"


class ReplaySamplingError(ValueError):
    pass


@dataclass(frozen=True)
class BatchResult:
    transition_ids: tuple[str, ...]
    batch_draws: tuple[dict[str, Any], ...]
    composition: dict[str, int]


def largest_remainder_quotas(batch_size: int, weights: dict[str, float]) -> dict[str, int]:
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ReplaySamplingError("batch_size must be a positive integer")
    if set(weights) != set(SOURCE_ORDER):
        raise ReplaySamplingError("source_weights must contain exactly EXPERT, FREE_EXPLORE, ONLINE_TRAINING")
    values = [weights[source] for source in SOURCE_ORDER]
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0.0 for value in values):
        raise ReplaySamplingError("source weights must be finite nonnegative numbers")
    total = sum(values)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ReplaySamplingError(f"source weights must sum to 1, got {total}")
    ideal = {source: batch_size * float(weights[source]) for source in SOURCE_ORDER}
    quotas = {source: math.floor(ideal[source]) for source in SOURCE_ORDER}
    remaining = batch_size - sum(quotas.values())
    rank = {source: index for index, source in enumerate(SOURCE_ORDER)}
    for source in sorted(SOURCE_ORDER, key=lambda item: (-(ideal[item] - quotas[item]), rank[item]))[:remaining]:
        quotas[source] += 1
    return quotas


class SourceAwareReplay:
    """An immutable replay snapshot with explicit train/holdout filtering."""

    def __init__(self, entries: list[dict[str, Any]], snapshot_id: str) -> None:
        if not isinstance(snapshot_id, str) or not snapshot_id:
            raise ReplaySamplingError("snapshot_id is required")
        self.snapshot_id = snapshot_id
        self._by_source: dict[str, list[dict[str, Any]]] = {source: [] for source in SOURCE_ORDER}
        seen: set[str] = set()
        for entry in entries:
            transition_id = entry.get("transition_id")
            source = entry.get("replay_source")
            if not isinstance(transition_id, str) or not transition_id:
                raise ReplaySamplingError("entry lacks transition_id")
            if transition_id in seen:
                raise ReplaySamplingError(f"duplicate transition_id: {transition_id}")
            seen.add(transition_id)
            if source not in SOURCE_ORDER:
                raise ReplaySamplingError(f"invalid replay source: {source!r}")
            if entry.get("partition") != TRAIN_ONLY:
                continue
            if entry.get("history_status") != "SOURCE_TRUE":
                continue
            self._by_source[source].append(dict(entry))
        for source in SOURCE_ORDER:
            self._by_source[source].sort(key=lambda item: item["transition_id"])

    def available_entries(self, source: str) -> tuple[dict[str, Any], ...]:
        if source not in SOURCE_ORDER:
            raise ReplaySamplingError(f"invalid replay source: {source!r}")
        return tuple(dict(item) for item in self._by_source[source])

    def sample_batch(self, *, experiment_id: str, training_update_id: str, batch_size: int,
                     stage_sampler_config: dict[str, Any], replay_snapshot_id: str,
                     rng_state: int) -> BatchResult:
        if replay_snapshot_id != self.snapshot_id:
            raise ReplaySamplingError("replay snapshot id does not match immutable view")
        if stage_sampler_config.get("on_missing_stratum") != "FAIL_CLOSED":
            raise ReplaySamplingError("only explicit FAIL_CLOSED policy is supported")
        replacement = stage_sampler_config.get("replacement")
        if not isinstance(replacement, bool):
            raise ReplaySamplingError("replacement must be explicit boolean")
        quotas = largest_remainder_quotas(batch_size, stage_sampler_config.get("source_weights", {}))
        rng = random.Random(rng_state)
        selected: list[dict[str, Any]] = []
        for source in SOURCE_ORDER:
            count = quotas[source]
            pool = self._by_source[source]
            if count == 0:
                continue
            if not pool:
                raise ReplaySamplingError(f"INSUFFICIENT_ELIGIBLE_SAMPLES({source},all,{count})")
            if not replacement and count > len(pool):
                raise ReplaySamplingError(f"INSUFFICIENT_ELIGIBLE_SAMPLES({source},all,{count})")
            picks = [rng.choice(pool) for _ in range(count)] if replacement else rng.sample(pool, count)
            selected.extend(picks)
        draws = []
        for position, entry in enumerate(selected):
            draws.append({
                "experiment_id": experiment_id,
                "training_update_id": training_update_id,
                "batch_draw_id": f"{training_update_id}:{position}",
                "batch_position": position,
                "transition_id": entry["transition_id"],
                "source_bank_version": self.snapshot_id,
                "replay_source": entry["replay_source"],
                "scenario_instance_id": entry.get("scenario_instance_id", "UNAVAILABLE"),
                "primary_family": entry.get("primary_family", "UNAVAILABLE"),
                "configuration_hash": entry.get("configuration_hash"),
                "source_level_a_sha256": entry.get("source_level_a_sha256"),
                "replacement": replacement,
                "rng_seed": rng_state,
            })
        return BatchResult(tuple(item["transition_id"] for item in selected), tuple(draws), dict(Counter(item["replay_source"] for item in selected)))
