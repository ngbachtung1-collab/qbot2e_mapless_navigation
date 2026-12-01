"""Online sequence storage and deterministic frozen replay selection."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Any, Iterable, Optional

import numpy as np

from core.reward import recorded_threshold_reward
from core.scenario_manager import ScenarioSpec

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


EXPERT_COUNT = 5998
AUTONOMOUS_COUNT = 2968
H9_EXPERT_COUNT = 5910
H9_AUTONOMOUS_COUNT = 2968


class FrozenC6ReplayError(ValueError):
    """The frozen handoff cannot safely provide a native H9 batch."""


@dataclass(frozen=True)
class FrozenTransition:
    transition_id: str
    replay_source: str
    state_sequence: np.ndarray
    next_state_sequence: np.ndarray
    action: np.ndarray
    reward: float
    done: float
    scenario_instance_id: str
    configuration_hash: str
    primary_family: str
    source_level_a_sha256: str


def natural_frozen_source_weights(expert_count: int = H9_EXPERT_COUNT, autonomous_count: int = H9_AUTONOMOUS_COUNT) -> dict[str, float]:
    """Use the source-true H9-eligible composition and no online rows."""
    total = expert_count + autonomous_count
    return {
        "EXPERT": expert_count / total,
        "FREE_EXPLORE": autonomous_count / total,
        "ONLINE_TRAINING": 0.0,
    }


def natural_frozen_sampler_config(expert_count: int = H9_EXPERT_COUNT, autonomous_count: int = H9_AUTONOMOUS_COUNT) -> dict[str, Any]:
    return {
        "replacement": True,
        "on_missing_stratum": "FAIL_CLOSED",
        "source_weights": natural_frozen_source_weights(expert_count, autonomous_count),
    }


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    try:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise FrozenC6ReplayError(f"{path}:{line_number} is not a JSON object")
                yield value
    except OSError as exc:
        raise FrozenC6ReplayError(f"cannot read {path}: {exc}") from exc


def _array(value: Any, *, shape: tuple[int, ...], field: str, transition_id: str) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise FrozenC6ReplayError(f"{transition_id}: invalid {field}") from exc
    if result.shape != shape or not np.isfinite(result).all():
        raise FrozenC6ReplayError(
            f"{transition_id}: {field} must be finite with shape {shape}, got {result.shape}"
        )
    return result


def _certified_training_scenarios(root: Path, scenario_ids: set[str]) -> dict[str, dict[str, str]]:
    """Resolve historical source IDs to approved TRAIN_POOL rows and certified worlds."""
    scenario_root = root / "dataset" / "scenario_design"
    approved: dict[str, set[tuple[str, str]]] = {sid: set() for sid in scenario_ids}
    holdout: set[str] = set()
    for path in scenario_root.rglob("*.jsonl"):
        try:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(row, dict):
                        continue
                    sid = row.get("scenario_instance_id")
                    if sid not in approved or row.get("approval_state") != "APPROVED" or row.get("reviewer_status") != "APPROVED":
                        continue
                    if row.get("partition") == "TRAIN_POOL":
                        conf, family = row.get("configuration_hash"), row.get("primary_family")
                        if isinstance(conf, str) and conf and isinstance(family, str) and family:
                            approved[sid].add((conf, family))
                    elif row.get("partition") in {"WITHIN_FAMILY_HOLDOUT", "STRUCTURAL_HOLDOUT", "STRESS_EVAL"}:
                        holdout.add(sid)
        except OSError:
            continue
    certificates: dict[str, set[str]] = {sid: set() for sid in scenario_ids}
    for path in scenario_root.rglob("materialization_index.json"):
        try:
            index = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for entry in index.get("entries", []):
            sid = entry.get("scenario_instance_id")
            if sid not in certificates or entry.get("status") != "GAZEBO_CERTIFIED":
                continue
            manifest_text, expected_hash = entry.get("manifest_path"), entry.get("generated_world_sha256")
            if not isinstance(manifest_text, str) or not isinstance(expected_hash, str):
                continue
            world = Path(manifest_text).expanduser().resolve().parent / "world.sdf"
            try:
                actual_hash = hashlib.sha256(world.read_bytes()).hexdigest()
            except OSError:
                continue
            if actual_hash == expected_hash:
                certificates[sid].add(str(entry.get("configuration_hash", "")))
    result = {}
    for sid in sorted(scenario_ids):
        if sid in holdout or len(approved[sid]) != 1:
            raise FrozenC6ReplayError(f"source scenario lacks unique approved TRAIN_POOL identity: {sid}")
        conf, family = next(iter(approved[sid]))
        if conf not in certificates[sid]:
            raise FrozenC6ReplayError(f"source scenario lacks a verified certified world: {sid}")
        result[sid] = {"configuration_hash": conf, "primary_family": family, "partition": "TRAIN_POOL"}
    return result


class FrozenC6H9Replay:
    """Immutable C6 source records exposed through deterministic replay draws."""

    def __init__(
        self,
        entries: dict[str, FrozenTransition],
        snapshot_id: str,
        h9_exclusions: Counter[str],
    ) -> None:
        if not entries:
            raise FrozenC6ReplayError("frozen C6 replay is empty")
        self._entries = dict(entries)
        counts = Counter(item.replay_source for item in entries.values())
        self.sampler_config = natural_frozen_sampler_config(counts["EXPERT"], counts["FREE_EXPLORE"])
        self.h9_exclusions = dict(h9_exclusions)
        source_entries = [
            {
                "transition_id": item.transition_id,
                "replay_source": item.replay_source,
                "partition": "TRAIN_POOL",
                "history_status": "SOURCE_TRUE",
                "scenario_instance_id": item.scenario_instance_id,
                "configuration_hash": item.configuration_hash,
                "primary_family": item.primary_family,
                "source_level_a_sha256": item.source_level_a_sha256,
            }
            for item in self._entries.values()
        ]
        self.snapshot_id = snapshot_id
        self.selector = SourceAwareReplay(source_entries, snapshot_id)

    @classmethod
    def from_handoff(
        cls,
        *,
        project_root: Path,
        exact_inclusion_path: Path,
        derived_reward_path: Path,
        history_length: int = 9,
        reward_version: str = "SIMPLE_STATIC_V1",
    ) -> "FrozenC6H9Replay":
        if history_length != 9:
            raise FrozenC6ReplayError("this frozen materializer is H9-only")
        root = project_root.resolve()
        index = exact_inclusion_path.resolve()
        if not index.is_file():
            raise FrozenC6ReplayError(f"missing exact inclusion index: {index}")
        reward_path = derived_reward_path.resolve()
        if not reward_path.is_file():
            raise FrozenC6ReplayError(f"missing derived rewards: {reward_path}")
        schemas = {"SIMPLE_STATIC_V1": "c6-simple-static-reward-derived-1.0",
                   "sim09_threshold_laser_v2": "c6-threshold-laser-reward-derived-1.0",
                   "sim09_threshold_laser_v3": "c6-threshold-laser-reward-derived-1.0",
                   "sim09_threshold_laser_v4": "c6-threshold-laser-reward-derived-1.0",
                   "sim09_threshold_laser_v5": "c6-threshold-laser-reward-derived-1.0",
                   "sim09_threshold_laser_v6": "c6-threshold-laser-reward-derived-1.0",
                   "sim09_threshold_laser_v7": "c6-threshold-laser-reward-derived-1.0",
                   "sim09_threshold_laser_v8": "c6-threshold-laser-reward-derived-1.0",
                   "sim09_threshold_laser_v9": "c6-threshold-laser-reward-derived-1.0", "sim09_threshold_laser_v10": "c6-threshold-laser-reward-derived-1.0", "sim09_threshold_laser_v11": "c6-threshold-laser-reward-derived-1.0"}
        if reward_version not in schemas:
            raise FrozenC6ReplayError(f"unsupported frozen reward version: {reward_version}")
        manifest_path = index.parent / "handoff_manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        if reward_version in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"}:
            threshold, penalty = ({"sim09_threshold_laser_v2": (0.30, 1.0), "sim09_threshold_laser_v3": (0.40, 5.0), "sim09_threshold_laser_v4": (0.30, 3.0), "sim09_threshold_laser_v5": (0.30, 0.5), "sim09_threshold_laser_v6": (0.30, 0.25), "sim09_threshold_laser_v7": (0.40, 0.5), "sim09_threshold_laser_v8": (0.40, 0.5), "sim09_threshold_laser_v9": (0.30, 0.2), "sim09_threshold_laser_v10": (0.40, 0.2), "sim09_threshold_laser_v11": (0.40, 0.2)}[reward_version])
            if (manifest.get("status") != "FROZEN_THRESHOLD_LASER_MEMBERSHIP_VERIFIED"
                    or manifest.get("reward_version") != reward_version
                    or manifest.get("laser_threshold_m") != threshold
                    or (reward_version in {"sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"} and manifest.get("laser_maximum_penalty") != penalty)):
                raise FrozenC6ReplayError("threshold-laser replay requires a matching verified reward handoff")
            for path, key in ((index, "exact_inclusion_sha256"), (reward_path, "reward_relabel_sha256")):
                if hashlib.sha256(path.read_bytes()).hexdigest() != manifest.get(key):
                    raise FrozenC6ReplayError(f"frozen handoff hash mismatch: {path}")

        references = list(_read_jsonl(index))
        scenario_ids = {ref.get("scenario_instance_id") for ref in references}
        if not scenario_ids or not all(isinstance(sid, str) and sid for sid in scenario_ids):
            raise FrozenC6ReplayError("frozen C6 reference lacks scenario identity")
        certified_scenarios = _certified_training_scenarios(root, scenario_ids)

        # Relabels are deliberately external to immutable Level-A collection
        # rows.  A keyed, complete join prevents an old reward or terminal mask
        # from silently entering the optimizer.
        derived: dict[tuple[str, str], dict[str, Any]] = {}
        for label in _read_jsonl(reward_path):
            if label.get("schema_version") != schemas[reward_version]:
                raise FrozenC6ReplayError(f"derived reward schema does not match {reward_version}")
            if label.get("reward_version") != reward_version:
                raise FrozenC6ReplayError(f"derived reward version does not match {reward_version}")
            key = (label.get("source_level_a_path"), label.get("source_ledger_row_id"))
            if not all(isinstance(value, str) and value for value in key):
                raise FrozenC6ReplayError("derived reward lacks immutable Level-A identity")
            if key in derived:
                raise FrozenC6ReplayError(f"duplicate derived reward identity: {key}")
            reward = label.get("new_training_reward")
            done = label.get("td3_bootstrap_terminal")
            if not isinstance(reward, (int, float)) or not np.isfinite(reward):
                raise FrozenC6ReplayError(f"{key}: invalid derived training reward")
            if not isinstance(done, bool):
                raise FrozenC6ReplayError(f"{key}: derived TD3 terminal mask must be boolean")
            derived[key] = label

        source_rows: dict[Path, dict[str, dict[str, Any]]] = {}
        entries: dict[str, FrozenTransition] = {}
        origin_counts: Counter[str] = Counter()
        h9_eligible_counts: Counter[str] = Counter()
        h9_exclusions: Counter[str] = Counter()
        for ref in references:
            origin = ref.get("origin")
            replay_source = {
                "EXPERT_KEYBOARD": "EXPERT",
                "AUTONOMOUS_EXPLORATION": "FREE_EXPLORE",
            }.get(origin)
            if replay_source is None:
                raise FrozenC6ReplayError(f"unsupported C6 origin: {origin!r}")
            rel_path = ref.get("source_level_a_path")
            ledger_id = ref.get("source_ledger_row_id")
            claimed_sha = ref.get("level_a_row_sha256")
            if not isinstance(rel_path, str) or not isinstance(ledger_id, str) or not isinstance(claimed_sha, str):
                raise FrozenC6ReplayError("C6 inclusion reference lacks immutable Level-A identity")
            label_key = (rel_path, ledger_id)
            label = derived.pop(label_key, None)
            if label is None:
                raise FrozenC6ReplayError(f"missing derived SIMPLE_STATIC_V1 reward: {label_key}")
            if label.get("source_level_a_sha256") != claimed_sha:
                raise FrozenC6ReplayError(f"derived reward hash mismatch: {label_key}")
            source_path = (root / rel_path).resolve()
            # A recorder session label can be reused in a different retained
            # source file.  C6 identity is therefore (source path, row ID),
            # never the bare recorder row ID alone.
            transition_id = f"{rel_path}::{ledger_id}"
            if root not in source_path.parents:
                raise FrozenC6ReplayError(f"source path escapes project root: {rel_path}")
            if source_path not in source_rows:
                source_rows[source_path] = {
                    str(row.get("ledger_row_id")): row for row in _read_jsonl(source_path)
                }
            row = source_rows[source_path].get(ledger_id)
            if row is None:
                raise FrozenC6ReplayError(f"missing source Level-A row: {ledger_id}")
            if row.get("ledger_row_sha256") != claimed_sha:
                raise FrozenC6ReplayError(f"Level-A hash mismatch: {ledger_id}")
            hash_input = dict(row)
            hash_input.pop("ledger_row_sha256", None)
            actual_sha = hashlib.sha256(json.dumps(hash_input, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            if actual_sha != claimed_sha:
                raise FrozenC6ReplayError(f"Level-A contents do not match stored hash: {ledger_id}")
            if reward_version in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"}:
                components = row.get("reward_components") or {}
                distance = components.get("laser_minimum_range_m")
                if (components.get("laser_valid") is not True or not isinstance(distance, (int, float))
                        or not np.isfinite(distance) or distance <= 0
                        or label.get("laser_threshold_m") != threshold
                        or (reward_version in {"sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"} and label.get("laser_maximum_penalty") != penalty)
                        or label.get("laser_minimum_range_m") != distance):
                    raise FrozenC6ReplayError(f"{ledger_id}: invalid threshold-laser source or label")
                try:
                    _, expected_reward = recorded_threshold_reward(
                        goal=float(components["goal"]), collision=float(components["collision"]),
                        progress=float(components["progress"]), distance=distance,
                        threshold=threshold, penalty=penalty, reward_version=reward_version,
                        terminal_reason=row.get("terminal_reason"))
                except (KeyError, TypeError, ValueError) as exc:
                    raise FrozenC6ReplayError(f"{ledger_id}: missing reward component") from exc
                if (not np.isfinite(expected_reward)
                        or not np.isclose(label["new_training_reward"], expected_reward, rtol=0, atol=1e-8)
                        or label["td3_bootstrap_terminal"] != bool(row.get("terminated"))):
                    raise FrozenC6ReplayError(f"{ledger_id}: threshold-laser reward or terminal mismatch")
            scenario_id = ref["scenario_instance_id"]
            authority = certified_scenarios[scenario_id]
            if (row.get("scenario_instance_id") != scenario_id
                    or row.get("configuration_hash") != authority["configuration_hash"]
                    or row.get("scenario_family_id") != authority["primary_family"]):
                raise FrozenC6ReplayError(f"source scenario provenance mismatch: {ledger_id}")
            history = row.get("history_source_ref")
            if not isinstance(history, dict) or history.get("status") != "SOURCE_TRUE":
                raise FrozenC6ReplayError(f"{ledger_id}: SOURCE_TRUE history is required")
            state_all = history.get("history_t_observations")
            next_all = history.get("history_tp1_observations")
            if not isinstance(state_all, list) or not isinstance(next_all, list):
                raise FrozenC6ReplayError(f"{ledger_id}: stored history arrays are required")
            if len(state_all) < history_length or len(next_all) < history_length:
                # Native OnlineSequenceReplayBuffer excludes the same early
                # post-reset rows: it never invents padding before a complete
                # contiguous H9 window exists.
                h9_exclusions[origin] += 1
                origin_counts[origin] += 1
                continue
            state = _array(state_all[-history_length:], shape=(history_length, OBSERVATION_DIM), field="history_t", transition_id=ledger_id)
            next_state = _array(next_all[-history_length:], shape=(history_length, OBSERVATION_DIM), field="history_tp1", transition_id=ledger_id)
            observation_t = _array(row.get("observation_t"), shape=(OBSERVATION_DIM,), field="observation_t", transition_id=ledger_id)
            observation_tp1 = _array(row.get("observation_tp1"), shape=(OBSERVATION_DIM,), field="observation_tp1", transition_id=ledger_id)
            if not np.array_equal(state[-1], observation_t) or not np.array_equal(next_state[-1], observation_tp1):
                raise FrozenC6ReplayError(f"{ledger_id}: stored history endpoint does not match Level-A observation")
            action = _array(row.get("normalized_action_executed"), shape=(2,), field="normalized_action_executed", transition_id=ledger_id)
            reward = label["new_training_reward"]
            done = label["td3_bootstrap_terminal"]
            if transition_id in entries:
                raise FrozenC6ReplayError(f"duplicate frozen transition ID: {transition_id}")
            entries[transition_id] = FrozenTransition(
                transition_id=transition_id,
                replay_source=replay_source,
                state_sequence=state,
                next_state_sequence=next_state,
                action=action,
                reward=float(reward),
                done=float(done),
                scenario_instance_id=scenario_id,
                configuration_hash=authority["configuration_hash"],
                primary_family=authority["primary_family"],
                source_level_a_sha256=claimed_sha,
            )
            origin_counts[origin] += 1
            h9_eligible_counts[origin] += 1
        if derived:
            raise FrozenC6ReplayError(
                f"derived reward file contains {len(derived)} labels absent from the C6 inclusion index"
            )
        expected_counts = Counter({"EXPERT_KEYBOARD": EXPERT_COUNT, "AUTONOMOUS_EXPLORATION": AUTONOMOUS_COUNT})
        expected_h9 = Counter({"EXPERT_KEYBOARD": H9_EXPERT_COUNT, "AUTONOMOUS_EXPLORATION": H9_AUTONOMOUS_COUNT})
        if manifest.get("status") in {"FROZEN_COMBINED_MEMBERSHIP_VERIFIED",
                                      "FROZEN_THRESHOLD_LASER_MEMBERSHIP_VERIFIED"}:
            for path, key in ((index, "exact_inclusion_sha256"), (reward_path, "reward_relabel_sha256")):
                if hashlib.sha256(path.read_bytes()).hexdigest() != manifest.get(key):
                    raise FrozenC6ReplayError(f"frozen handoff hash mismatch: {path}")
            expected_counts = Counter({"EXPERT_KEYBOARD": manifest["combined_expert"], "AUTONOMOUS_EXPLORATION": manifest["autonomous"]})
            expected_h9 = Counter({"EXPERT_KEYBOARD": manifest["h9_eligible"]["expert"], "AUTONOMOUS_EXPLORATION": manifest["h9_eligible"]["autonomous"]})
        if origin_counts != expected_counts:
            raise FrozenC6ReplayError(f"unexpected frozen C6 bank counts: {dict(origin_counts)}")
        if h9_eligible_counts != expected_h9:
            raise FrozenC6ReplayError(
                f"unexpected source-true H9 eligibility counts: {dict(h9_eligible_counts)}"
            )
        return cls(
            entries,
            snapshot_id=f"C6_H9_{reward_version}:{index.name}:{reward_path.name}",
            h9_exclusions=h9_exclusions,
        )

    def materialize(self, transition_ids: tuple[str, ...]) -> dict[str, np.ndarray]:
        if not transition_ids:
            raise FrozenC6ReplayError("cannot materialize an empty batch")
        try:
            selected = [self._entries[item] for item in transition_ids]
        except KeyError as exc:
            raise FrozenC6ReplayError(f"unknown frozen transition: {exc.args[0]}") from exc
        return {
            "state_sequence": np.stack([item.state_sequence for item in selected]),
            "next_state_sequence": np.stack([item.next_state_sequence for item in selected]),
            "current_state": np.stack([item.state_sequence[-1] for item in selected]),
            "action": np.stack([item.action for item in selected]),
            "reward": np.asarray([[item.reward] for item in selected], dtype=np.float32),
            "done": np.asarray([[item.done] for item in selected], dtype=np.float32),
        }


@dataclass
class EpisodeRecord:
    episode_id: int
    scenario: ScenarioSpec
    transitions: list[Transition] = field(default_factory=list)
    outcome: str = "running"

    @property
    def length(self) -> int:
        return len(self.transitions)


class EpisodeReplayBuffer:
    """Replay storage that never forms recurrent sequences across episodes."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._episodes: list[EpisodeRecord] = []
        self._transition_count = 0

    @property
    def transition_count(self) -> int:
        return self._transition_count

    @property
    def episode_count(self) -> int:
        return len(self._episodes)

    def add_episode(self, episode: EpisodeRecord) -> None:
        for transition in episode.transitions:
            transition.validate()
            if transition.episode_id != episode.episode_id:
                raise ValueError("transition episode_id does not match episode")
            if transition.scenario_id != episode.scenario.scenario_id:
                raise ValueError("transition scenario_id does not match episode")

        self._episodes.append(episode)
        self._transition_count += len(episode.transitions)

        while self._transition_count > self.capacity and self._episodes:
            removed = self._episodes.pop(0)
            self._transition_count -= len(removed.transitions)

    def coverage(self) -> dict[str, dict[str, int]]:
        report: dict[str, dict[str, int]] = {}
        for episode in self._episodes:
            category = episode.scenario.category
            row = report.setdefault(
                category,
                {
                    "episodes": 0,
                    "transitions": 0,
                    "success": 0,
                    "collision": 0,
                    "timeout": 0,
                    "invalid": 0,
                },
            )
            row["episodes"] += 1
            row["transitions"] += len(episode.transitions)
            if episode.outcome in row:
                row[episode.outcome] += 1
        return report

    def _valid_windows(self, history_length: int) -> list[tuple[int, int]]:
        if history_length <= 0:
            raise ValueError("history_length must be positive")
        windows: list[tuple[int, int]] = []
        for episode_index, episode in enumerate(self._episodes):
            # Window ends at transition i. Need H state observations before a_i.
            for i in range(history_length - 1, len(episode.transitions)):
                windows.append((episode_index, i))
        return windows

    def sample_contiguous(
        self,
        *,
        batch_size: int,
        history_length: int,
        rng: Optional[random.Random] = None,
    ) -> dict[str, np.ndarray]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        windows = self._valid_windows(history_length)
        if len(windows) < batch_size:
            raise ValueError(
                f"need {batch_size} valid recurrent windows, have {len(windows)}"
            )
        rng = rng or random.Random()
        chosen = rng.sample(windows, batch_size)

        state_sequences: list[np.ndarray] = []
        next_sequences: list[np.ndarray] = []
        current_states: list[np.ndarray] = []
        actions: list[np.ndarray] = []
        rewards: list[float] = []
        dones: list[float] = []
        episode_ids: list[int] = []
        scenario_ids: list[str] = []
        categories: list[str] = []

        for episode_index, end_index in chosen:
            episode = self._episodes[episode_index]
            start_index = end_index - history_length + 1
            window = episode.transitions[start_index : end_index + 1]
            state_sequence = np.stack([t.state for t in window], axis=0)
            final_transition = window[-1]
            next_sequence = np.concatenate(
                [state_sequence[1:], final_transition.next_state[None, :]],
                axis=0,
            )

            state_sequences.append(state_sequence)
            next_sequences.append(next_sequence)
            current_states.append(final_transition.state)
            actions.append(final_transition.action)
            rewards.append(float(final_transition.reward))
            dones.append(float(final_transition.done))
            episode_ids.append(final_transition.episode_id)
            scenario_ids.append(final_transition.scenario_id)
            categories.append(final_transition.scenario_category)

        return {
            "state_sequence": np.asarray(state_sequences, dtype=np.float32),
            "next_state_sequence": np.asarray(next_sequences, dtype=np.float32),
            "current_state": np.asarray(current_states, dtype=np.float32),
            "action": np.asarray(actions, dtype=np.float32),
            "reward": np.asarray(rewards, dtype=np.float32)[:, None],
            "done": np.asarray(dones, dtype=np.float32)[:, None],
            "episode_id": np.asarray(episode_ids, dtype=np.int64),
            "scenario_id": np.asarray(scenario_ids, dtype=str),
            "scenario_category": np.asarray(categories, dtype=str),
        }

    def save_npz(self, path: str | Path) -> Path:
        output = Path(path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)

        transitions = [
            transition
            for episode in self._episodes
            for transition in episode.transitions
        ]
        if not transitions:
            np.savez_compressed(
                output,
                state=np.empty((0, OBSERVATION_DIM), dtype=np.float32),
                action=np.empty((0, ACTION_DIM), dtype=np.float32),
                reward=np.empty((0,), dtype=np.float32),
                next_state=np.empty((0, OBSERVATION_DIM), dtype=np.float32),
                done=np.empty((0,), dtype=np.uint8),
                episode_id=np.empty((0,), dtype=np.int64),
                scenario_id=np.empty((0,), dtype=str),
                scenario_category=np.empty((0,), dtype=str),
                step_index=np.empty((0,), dtype=np.int64),
                outcome=np.empty((0,), dtype=str),
            )
            return output

        np.savez_compressed(
            output,
            state=np.stack([t.state for t in transitions]).astype(np.float32),
            action=np.stack([t.action for t in transitions]).astype(np.float32),
            reward=np.asarray([t.reward for t in transitions], dtype=np.float32),
            next_state=np.stack([t.next_state for t in transitions]).astype(
                np.float32
            ),
            done=np.asarray([t.done for t in transitions], dtype=np.uint8),
            episode_id=np.asarray([t.episode_id for t in transitions], dtype=np.int64),
            scenario_id=np.asarray([t.scenario_id for t in transitions], dtype=str),
            scenario_category=np.asarray(
                [t.scenario_category for t in transitions], dtype=str
            ),
            step_index=np.asarray([t.step_index for t in transitions], dtype=np.int64),
            outcome=np.asarray([t.outcome for t in transitions], dtype=str),
        )
        return output

if __name__ == "tld3_training_core":
    # Legacy installed import and pickle lookups resolve to the owning objects.
    import yaml
    from core.replay_buffer import ACTION_DIM, OBSERVATION_DIM, Transition, EpisodeRecord, EpisodeReplayBuffer
    from core.scenario_manager import (BoxFootprint, ObstaclePose, DynamicPath, ScenarioSpec,
                                       ScenarioSampler, sample_randomized_spawn, nearest_dynamic_distance)
    from core.reward import (RewardConfig, RewardResult, static_proximity_reward, goal_component,
                             collision_component, progress_component, compute_reward)
    from core.gazebo_interface import (circle_intersects_oriented_box, contact_collision_reason,
                                       contact_matches_collision_geometry)
