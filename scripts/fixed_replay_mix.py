"""Mix audited frozen and live recurrent replay without changing TD3 updates."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from frozen_c6_h9_replay import natural_frozen_sampler_config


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
