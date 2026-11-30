"""Training Manager adapter that delegates all learning to native TLD3Agent.

It is intentionally usable only with a declared immutable replay snapshot.
The adapter owns draw provenance; :class:`TLD3Agent` continues to own TD3
math, optimizer state, target updates, and network parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from tld3_td3 import TLD3Agent, UpdateMetrics
from training_manager_replay import BatchResult, SourceAwareReplay


@dataclass(frozen=True)
class TrainingUpdateResult:
    draws: BatchResult
    metrics: UpdateMetrics


class TrainingManager:
    def __init__(self, agent: TLD3Agent, replay: SourceAwareReplay,
                 materialize: Callable[[tuple[str, ...]], dict[str, np.ndarray]]) -> None:
        self.agent = agent
        self.replay = replay
        self._materialize = materialize

    def update_from_snapshot(self, *, experiment_id: str, training_update_id: str,
                             batch_size: int, stage_sampler_config: dict,
                             replay_snapshot_id: str, rng_state: int) -> TrainingUpdateResult:
        draws = self.replay.sample_batch(
            experiment_id=experiment_id,
            training_update_id=training_update_id,
            batch_size=batch_size,
            stage_sampler_config=stage_sampler_config,
            replay_snapshot_id=replay_snapshot_id,
            rng_state=rng_state,
        )
        batch = self._materialize(draws.transition_ids)
        metrics = self.agent.update(batch)
        return TrainingUpdateResult(draws=draws, metrics=metrics)
