"""Online sequence storage and deterministic frozen replay selection."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Any, Optional

import numpy as np

OBSERVATION_DIM = 22
ACTION_DIM = 2

SOURCE_ORDER = ("EXPERT", "FREE_EXPLORE", "ONLINE_TRAINING")

@dataclass
class Transition:
    state: np.ndarray
    action: np.ndarray
    reward: float
    next_state: np.ndarray
    done: bool
    outcome: str
    episode_id: int
    scenario_id: str
    scenario_category: str
    step_index: int

    def validate(self) -> None:
        if self.state.shape != (OBSERVATION_DIM,):
            raise ValueError(f"state shape={self.state.shape}, expected (22,)")
        if self.next_state.shape != (OBSERVATION_DIM,):
            raise ValueError(
                f"next_state shape={self.next_state.shape}, expected (22,)"
            )
        if self.action.shape != (ACTION_DIM,):
            raise ValueError(f"action shape={self.action.shape}, expected (2,)")
        if not np.isfinite(self.state).all():
            raise ValueError("state contains NaN/inf")
        if not np.isfinite(self.next_state).all():
            raise ValueError("next_state contains NaN/inf")
        if not np.isfinite(self.action).all():
            raise ValueError("action contains NaN/inf")
        if not math.isfinite(float(self.reward)):
            raise ValueError("reward is not finite")

class OnlineSequenceReplayBuffer:
    """Fixed-capacity circular replay with recurrent-window validation.

    Transitions are written one at a time while an episode is running. A sampled
    H-step window is accepted only if all H state transitions belong to the same
    episode and have consecutive step indices. Therefore wrapping / overwriting
    old data can never silently create a sequence across episode boundaries.
    """

    def __init__(self, capacity: int, seed: int = 0) -> None:
        if capacity <= 1:
            raise ValueError("capacity must exceed 1")
        self.capacity = int(capacity)
        self._state = np.empty((capacity, OBSERVATION_DIM), dtype=np.float32)
        self._action = np.empty((capacity, ACTION_DIM), dtype=np.float32)
        self._reward = np.empty((capacity,), dtype=np.float32)
        self._next_state = np.empty((capacity, OBSERVATION_DIM), dtype=np.float32)
        self._done = np.empty((capacity,), dtype=np.float32)
        self._episode_id = np.empty((capacity,), dtype=np.int64)
        self._step_index = np.empty((capacity,), dtype=np.int64)
        self._scenario_category = np.empty((capacity,), dtype=object)
        self._scenario_id = np.empty((capacity,), dtype=object)
        self._outcome = np.empty((capacity,), dtype=object)
        self._transition_id = np.empty((capacity,), dtype=object)
        self._write = 0
        self._size = 0
        self._rng = random.Random(int(seed))
        self._valid_window_cache: dict[int, int] = {}

    def __len__(self) -> int:
        return self._size

    @property
    def transition_count(self) -> int:
        return self._size

    @property
    def oldest_physical_index(self) -> int:
        return (self._write - self._size) % self.capacity

    def _physical(self, logical_index: int) -> int:
        if logical_index < 0 or logical_index >= self._size:
            raise IndexError(logical_index)
        return (self.oldest_physical_index + logical_index) % self.capacity

    def add(self, transition: Transition) -> None:
        transition.validate()
        # If the circular buffer is full, its oldest window is the only
        # previously valid window that can disappear after this write.
        if self._size == self.capacity:
            for history_length in self._valid_window_cache:
                if (history_length <= self._size and
                        self._window_physical_indices(history_length - 1, history_length) is not None):
                    self._valid_window_cache[history_length] -= 1
        i = self._write
        self._state[i] = transition.state
        self._action[i] = transition.action
        self._reward[i] = float(transition.reward)
        self._next_state[i] = transition.next_state
        self._done[i] = float(transition.done)
        self._episode_id[i] = int(transition.episode_id)
        self._step_index[i] = int(transition.step_index)
        self._scenario_category[i] = str(transition.scenario_category)
        self._scenario_id[i] = str(transition.scenario_id)
        self._outcome[i] = str(transition.outcome)
        self._transition_id[i] = f"{transition.episode_id}:{transition.step_index}:{transition.scenario_id}"
        self._write = (self._write + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)
        for history_length in self._valid_window_cache:
            if (history_length <= self._size and
                    self._window_physical_indices(self._size - 1, history_length) is not None):
                self._valid_window_cache[history_length] += 1

    def _window_physical_indices(self, end_logical: int, history_length: int) -> Optional[list[int]]:
        start_logical = end_logical - history_length + 1
        if start_logical < 0:
            return None
        physical = [self._physical(j) for j in range(start_logical, end_logical + 1)]
        episode_ids = [int(self._episode_id[p]) for p in physical]
        if len(set(episode_ids)) != 1:
            return None
        steps = [int(self._step_index[p]) for p in physical]
        first = steps[0]
        if steps != list(range(first, first + history_length)):
            return None
        return physical

    def valid_window_count(self, history_length: int) -> int:
        if history_length <= 0:
            raise ValueError("history_length must be positive")
        if history_length in self._valid_window_cache:
            return self._valid_window_cache[history_length]
        if self._size < history_length:
            self._valid_window_cache[history_length] = 0
            return 0
        count = 0
        for end_logical in range(history_length - 1, self._size):
            if self._window_physical_indices(end_logical, history_length) is not None:
                count += 1
        self._valid_window_cache[history_length] = count
        return count

    def sample(self, batch_size: int, history_length: int) -> dict[str, np.ndarray]:
        if self._size < history_length:
            raise ValueError("not enough replay for a recurrent window")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        chosen: list[list[int]] = []
        # Sampling with replacement is standard for replay and avoids scanning the
        # complete 100k buffer on every optimizer step.
        attempts = 0
        maximum_attempts = max(10_000, batch_size * 200)
        while len(chosen) < batch_size and attempts < maximum_attempts:
            end = self._rng.randrange(history_length - 1, self._size)
            window = self._window_physical_indices(end, history_length)
            attempts += 1
            if window is not None:
                chosen.append(window)

        if len(chosen) < batch_size:
            valid = self.valid_window_count(history_length)
            raise ValueError(
                f"could sample only {len(chosen)}/{batch_size} recurrent windows; valid={valid}, replay={self._size}"
            )

        state_sequences = np.empty(
            (batch_size, history_length, OBSERVATION_DIM), dtype=np.float32
        )
        next_sequences = np.empty_like(state_sequences)
        current_states = np.empty((batch_size, OBSERVATION_DIM), dtype=np.float32)
        actions = np.empty((batch_size, ACTION_DIM), dtype=np.float32)
        rewards = np.empty((batch_size, 1), dtype=np.float32)
        dones = np.empty((batch_size, 1), dtype=np.float32)
        categories: list[str] = []
        draw_ids: list[str] = []
        draw_episode_ids: list[int] = []
        draw_scenario_ids: list[str] = []

        for row, physical in enumerate(chosen):
            seq = self._state[physical]
            final = physical[-1]
            state_sequences[row] = seq
            next_sequences[row, :-1] = seq[1:]
            next_sequences[row, -1] = self._next_state[final]
            current_states[row] = self._state[final]
            actions[row] = self._action[final]
            rewards[row, 0] = self._reward[final]
            dones[row, 0] = self._done[final]
            categories.append(str(self._scenario_category[final]))
            draw_ids.append(str(self._transition_id[final]))
            draw_episode_ids.append(int(self._episode_id[final]))
            draw_scenario_ids.append(str(self._scenario_id[final]))

        return {
            "state_sequence": state_sequences,
            "next_state_sequence": next_sequences,
            "current_state": current_states,
            "action": actions,
            "reward": rewards,
            "done": dones,
            "scenario_category": np.asarray(categories, dtype=str),
            "draw_final_transition_ids": np.asarray(draw_ids, dtype=str),
            "draw_episode_ids": np.asarray(draw_episode_ids, dtype=np.int64),
            "draw_scenario_ids": np.asarray(draw_scenario_ids, dtype=str),
        }

    def sample_category(
        self, batch_size: int, history_length: int, category: str
    ) -> dict[str, np.ndarray]:
        """Sample recurrent windows whose final transition belongs to one category.

        This is used only for diagnostics. Optimizer minibatches remain ordinary
        mixed replay samples, preserving TD3 behavior while making per-scenario
        loss curves scientifically interpretable.
        """
        if self._size < history_length:
            raise ValueError("not enough replay for a recurrent window")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        wanted = str(category)
        chosen: list[list[int]] = []
        attempts = 0
        maximum_attempts = max(20_000, batch_size * 1000)
        while len(chosen) < batch_size and attempts < maximum_attempts:
            end = self._rng.randrange(history_length - 1, self._size)
            window = self._window_physical_indices(end, history_length)
            attempts += 1
            if window is None:
                continue
            final = window[-1]
            if str(self._scenario_category[final]) == wanted:
                chosen.append(window)
        if len(chosen) < batch_size:
            raise ValueError(
                f"category={wanted!r} has insufficient valid recurrent windows "
                f"for diagnostic batch {batch_size}; sampled={len(chosen)}"
            )

        state_sequences = np.empty(
            (batch_size, history_length, OBSERVATION_DIM), dtype=np.float32
        )
        next_sequences = np.empty_like(state_sequences)
        current_states = np.empty((batch_size, OBSERVATION_DIM), dtype=np.float32)
        actions = np.empty((batch_size, ACTION_DIM), dtype=np.float32)
        rewards = np.empty((batch_size, 1), dtype=np.float32)
        dones = np.empty((batch_size, 1), dtype=np.float32)
        for row, physical in enumerate(chosen):
            seq = self._state[physical]
            final = physical[-1]
            state_sequences[row] = seq
            next_sequences[row, :-1] = seq[1:]
            next_sequences[row, -1] = self._next_state[final]
            current_states[row] = self._state[final]
            actions[row] = self._action[final]
            rewards[row, 0] = self._reward[final]
            dones[row, 0] = self._done[final]
        return {
            "state_sequence": state_sequences,
            "next_state_sequence": next_sequences,
            "current_state": current_states,
            "action": actions,
            "reward": rewards,
            "done": dones,
            "scenario_category": np.asarray([wanted] * batch_size, dtype=str),
        }

    def coverage(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for logical in range(self._size):
            category = str(self._scenario_category[self._physical(logical)])
            result[category] = result.get(category, 0) + 1
        return result

    def scale_rewards(self, factor: float) -> None:
        """Scale every retained reward, preserving circular-buffer ordering."""
        if not math.isfinite(factor) or factor <= 0.0:
            raise ValueError("reward scaling factor must be finite and positive")
        if self._size == 0 or factor == 1.0:
            return
        indices = np.asarray(
            [self._physical(logical) for logical in range(self._size)], dtype=np.int64
        )
        self._reward[indices] *= np.float32(factor)

    def save_npz(self, path: str | Path) -> Path:
        output = Path(path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        order = [self._physical(i) for i in range(self._size)]
        np.savez_compressed(
            output,
            state=self._state[order],
            action=self._action[order],
            reward=self._reward[order],
            next_state=self._next_state[order],
            done=self._done[order],
            episode_id=self._episode_id[order],
            step_index=self._step_index[order],
            scenario_category=np.asarray(self._scenario_category[order], dtype=str),
            scenario_id=np.asarray(self._scenario_id[order], dtype=str),
            outcome=np.asarray(self._outcome[order], dtype=str),
        )
        return output

    def load_npz(self, path: str | Path) -> int:
        """Restore transitions from a replay snapshot in logical order.

        If the snapshot contains more transitions than this buffer's capacity,
        only the newest ``capacity`` transitions are retained. Episode ids and
        step indices are preserved so recurrent-window validation remains safe.
        """
        source = Path(path).expanduser().resolve()
        with np.load(source, allow_pickle=False) as data:
            required = (
                "state", "action", "reward", "next_state", "done",
                "episode_id", "step_index", "scenario_category",
                "scenario_id", "outcome",
            )
            missing = [name for name in required if name not in data]
            if missing:
                raise ValueError(f"replay snapshot missing fields: {missing}")

            # Materialize every compressed member exactly once. Indexing an
            # NpzFile member inside the transition loop decompresses the full
            # member again and made a 20k-transition resume appear hung.
            arrays = {name: np.asarray(data[name]) for name in required}
            n = int(arrays["state"].shape[0])
            inconsistent = {
                name: int(array.shape[0])
                for name, array in arrays.items()
                if int(array.shape[0]) != n
            }
            if inconsistent:
                raise ValueError(
                    f"replay snapshot field lengths differ from state={n}: {inconsistent}"
                )
            start = max(0, n - self.capacity)
            count = n - start
            if arrays["state"].shape[1:] != (OBSERVATION_DIM,):
                raise ValueError(f"invalid replay state shape={arrays['state'].shape}")
            if arrays["action"].shape[1:] != (ACTION_DIM,):
                raise ValueError(f"invalid replay action shape={arrays['action'].shape}")
            if arrays["next_state"].shape[1:] != (OBSERVATION_DIM,):
                raise ValueError(
                    f"invalid replay next_state shape={arrays['next_state'].shape}"
                )

            self._state[:count] = arrays["state"][start:].astype(np.float32, copy=False)
            self._action[:count] = arrays["action"][start:].astype(np.float32, copy=False)
            self._reward[:count] = arrays["reward"][start:].astype(np.float32, copy=False)
            self._next_state[:count] = arrays["next_state"][start:].astype(
                np.float32, copy=False
            )
            self._done[:count] = arrays["done"][start:].astype(np.float32, copy=False)
            self._episode_id[:count] = arrays["episode_id"][start:].astype(
                np.int64, copy=False
            )
            self._step_index[:count] = arrays["step_index"][start:].astype(
                np.int64, copy=False
            )
            self._scenario_category[:count] = arrays["scenario_category"][start:].astype(str)
            self._scenario_id[:count] = arrays["scenario_id"][start:].astype(str)
            self._outcome[:count] = arrays["outcome"][start:].astype(str)
            self._transition_id[:count] = [
                f"{episode}:{step}:{scenario}"
                for episode, step, scenario in zip(
                    self._episode_id[:count], self._step_index[:count],
                    self._scenario_id[:count],
                )
            ]
            self._size = count
            self._write = count % self.capacity
            self._valid_window_cache.clear()
        return self._size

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


@dataclass(frozen=True)
class MixedReplayDraw:
    batch: dict[str, np.ndarray]
    draws: tuple[dict[str, Any], ...]
    target_online_count: int
    online_count: int
    frozen_count: int
    online_eligible_count: int


def fixed_online_quota(batch_size: int, online_fraction: float, update_index: int) -> int:
    """Alternate integral quotas so cumulative draws match the specified ratio."""
    if batch_size <= 0 or update_index <= 0:
        raise ValueError("batch size and update index must be positive")
    fraction = Fraction(str(online_fraction))
    if fraction < 0 or fraction > 1:
        raise ValueError("online replay fraction must lie in [0, 1]")
    n, d = fraction.numerator * batch_size, fraction.denominator
    return (update_index * n // d) - ((update_index - 1) * n // d)


def sample_fixed_mix(*, frozen: Any, online: Any, batch_size: int,
                     history_length: int, online_fraction: float,
                     update_index: int, seed: int, experiment_id: str) -> MixedReplayDraw:
    target_online = fixed_online_quota(batch_size, online_fraction, update_index)
    eligible = online.valid_window_count(history_length)
    # Cap live draws at the number of real windows available during warm-up.
    online_count = min(target_online, eligible)
    frozen_count = batch_size - online_count
    batches: list[dict[str, np.ndarray]] = []
    draws: list[dict[str, Any]] = []
    update_id = f"mixed-c6-{update_index:09d}"
    if frozen_count:
        result = frozen.selector.sample_batch(
            experiment_id=experiment_id, training_update_id=update_id,
            batch_size=frozen_count, stage_sampler_config=frozen.sampler_config,
            replay_snapshot_id=frozen.snapshot_id, rng_state=seed + update_index)
        batches.append(frozen.materialize(result.transition_ids))
        draws.extend(dict(item) for item in result.batch_draws)
    if online_count:
        online_batch = online.sample(online_count, history_length)
        batches.append(online_batch)
        for transition_id, episode_id, scenario_id in zip(
            online_batch["draw_final_transition_ids"], online_batch["draw_episode_ids"],
            online_batch["draw_scenario_ids"],
        ):
            draws.append({"transition_id": str(transition_id), "replay_source": "ONLINE_TRAINING",
                          "episode_id": int(episode_id), "scenario_source_id": str(scenario_id)})
    fields = ("state_sequence", "next_state_sequence", "current_state", "action", "reward", "done")
    batch = {field: np.concatenate([part[field] for part in batches], axis=0) for field in fields}
    return MixedReplayDraw(batch, tuple(draws), target_online, online_count, frozen_count, eligible)
