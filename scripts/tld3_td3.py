"""Online recurrent replay and TD3/TLD3 optimizer used by simulation_08.

The actor consumes H contiguous 22-D observations. The critics deliberately use
only the current 22-D observation plus normalized action, matching the project
baseline fixed in simulation_06.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional
import json
import math
import os
import random
import tempfile

import numpy as np
import torch
from torch import Tensor, nn

from tld3_networks import NetworkDimensions, TLD3Actor, TwinCritic
from tld3_training_core import ACTION_DIM, OBSERVATION_DIM, Transition


@dataclass(frozen=True)
class TD3Config:
    history_length: int = 6
    replay_capacity: int = 100_000
    batch_size: int = 128
    warmup_transitions: int = 5_000
    gamma: float = 0.99
    tau: float = 0.005
    actor_learning_rate: float = 3.0e-4
    critic_learning_rate: float = 3.0e-4
    policy_delay: int = 2
    updates_per_environment_step: int = 1
    exploration_noise_std: float = 0.15
    target_policy_noise_std: float = 0.20
    target_noise_clip: float = 0.50
    gradient_clip_norm: float = 10.0
    actor_saturation_penalty: float = 0.02
    actor_saturation_margin: float = 0.05
    maximum_linear_speed_mps: float = 0.50
    maximum_angular_speed_radps: float = 1.57

    def validate(self) -> None:
        if self.history_length <= 0:
            raise ValueError("history_length must be positive")
        if self.replay_capacity <= self.history_length:
            raise ValueError("replay_capacity must exceed history_length")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.warmup_transitions < self.batch_size:
            raise ValueError("warmup_transitions must be >= batch_size")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must lie in [0, 1]")
        if not 0.0 < self.tau <= 1.0:
            raise ValueError("tau must lie in (0, 1]")
        if self.actor_learning_rate <= 0.0 or self.critic_learning_rate <= 0.0:
            raise ValueError("learning rates must be positive")
        if self.policy_delay <= 0 or self.updates_per_environment_step <= 0:
            raise ValueError("policy_delay and updates_per_environment_step must be positive")
        if self.exploration_noise_std < 0.0 or self.target_policy_noise_std < 0.0:
            raise ValueError("noise standard deviations must be non-negative")
        if self.target_noise_clip < 0.0:
            raise ValueError("target_noise_clip must be non-negative")
        if self.gradient_clip_norm <= 0.0:
            raise ValueError("gradient_clip_norm must be positive")
        if self.actor_saturation_penalty < 0.0:
            raise ValueError("actor_saturation_penalty must be non-negative")
        if not 0.0 < self.actor_saturation_margin < 0.5:
            raise ValueError("actor_saturation_margin must lie in (0, 0.5)")


@dataclass(frozen=True)
class UpdateMetrics:
    critic_update: int
    actor_update: int
    critic1_loss: float
    critic2_loss: float
    actor_loss: Optional[float]
    actor_policy_loss: Optional[float]
    actor_saturation_loss: Optional[float]
    action_saturation_fraction: Optional[float]
    target_q_mean: float
    q1_mean: float
    q2_mean: float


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


class TLD3Agent:
    """TD3 optimizer around the simulation_06 recurrent actor and twin critics."""

    def __init__(self, config: TD3Config, *, device: str = "auto", seed: int = 0) -> None:
        config.validate()
        self.config = config
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        actor_kwargs = dict(
            maximum_linear_speed_mps=config.maximum_linear_speed_mps,
            maximum_angular_speed_radps=config.maximum_angular_speed_radps,
        )
        self.actor = TLD3Actor(**actor_kwargs).to(self.device)
        self.actor_target = TLD3Actor(**actor_kwargs).to(self.device)
        self.critics = TwinCritic().to(self.device)
        self.critics_target = TwinCritic().to(self.device)

        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critics_target.load_state_dict(self.critics.state_dict())
        self.actor_target.eval()
        self.critics_target.eval()

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_learning_rate
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critics.parameters(), lr=config.critic_learning_rate
        )
        self.critic_updates = 0
        self.actor_updates = 0

    @torch.no_grad()
    def action(self, state_sequence: np.ndarray, *, exploration: bool, rng: np.random.Generator) -> np.ndarray:
        return self.action_with_trace(state_sequence, exploration=exploration, rng=rng)["executed_action"]

    @torch.no_grad()
    def action_with_trace(self, state_sequence: np.ndarray, *, exploration: bool, rng: np.random.Generator) -> dict[str, np.ndarray]:
        sequence = np.asarray(state_sequence, dtype=np.float32)
        if sequence.shape != (self.config.history_length, OBSERVATION_DIM):
            raise ValueError(
                f"expected actor sequence {(self.config.history_length, OBSERVATION_DIM)}, got {sequence.shape}"
            )
        tensor = torch.from_numpy(sequence).unsqueeze(0).to(self.device)
        proposal = self.actor(tensor)[0].detach().cpu().numpy().astype(np.float32)
        noise = np.zeros((ACTION_DIM,), dtype=np.float32)
        if exploration and self.config.exploration_noise_std > 0.0:
            noise = rng.normal(
                loc=0.0,
                scale=self.config.exploration_noise_std,
                size=(ACTION_DIM,),
            ).astype(np.float32)
        normalized = proposal + noise
        normalized[0] = np.clip(normalized[0], 0.0, 1.0)
        normalized[1] = np.clip(normalized[1], -1.0, 1.0)
        return {"actor_proposal": proposal, "exploration_noise": noise, "executed_action": normalized}

    @staticmethod
    def _action_saturation_loss(action: Tensor, margin: float) -> tuple[Tensor, Tensor]:
        """Penalize actor outputs inside a small band next to action limits.

        The raw penalty is reported separately from the policy objective so a
        saturated sigmoid/tanh policy cannot hide behind a seemingly improving
        ``-Q`` loss.
        """
        linear_limit_distance = torch.minimum(action[:, 0], 1.0 - action[:, 0])
        angular_limit_distance = 1.0 - action[:, 1].abs()
        distances = torch.stack((linear_limit_distance, angular_limit_distance), dim=1)
        violation = torch.relu(margin - distances) / margin
        loss = violation.square().mean()
        fraction = (distances <= margin).to(action.dtype).mean()
        return loss, fraction

    def update(self, batch: dict[str, np.ndarray]) -> UpdateMetrics:
        cfg = self.config
        state_sequence = torch.as_tensor(batch["state_sequence"], device=self.device)
        next_sequence = torch.as_tensor(batch["next_state_sequence"], device=self.device)
        current_state = torch.as_tensor(batch["current_state"], device=self.device)
        action = torch.as_tensor(batch["action"], device=self.device)
        reward = torch.as_tensor(batch["reward"], device=self.device)
        done = torch.as_tensor(batch["done"], device=self.device)
        next_current_state = next_sequence[:, -1, :]

        with torch.no_grad():
            next_action = self.actor_target(next_sequence)
            noise = torch.randn_like(next_action) * cfg.target_policy_noise_std
            noise = noise.clamp(-cfg.target_noise_clip, cfg.target_noise_clip)
            next_action = next_action + noise
            next_action[:, 0].clamp_(0.0, 1.0)
            next_action[:, 1].clamp_(-1.0, 1.0)

            target_q1, target_q2 = self.critics_target(next_current_state, next_action)
            target_q = torch.minimum(target_q1, target_q2)
            bellman_target = reward + cfg.gamma * (1.0 - done) * target_q

        q1, q2 = self.critics(current_state, action)
        critic1_loss = nn.functional.mse_loss(q1, bellman_target)
        critic2_loss = nn.functional.mse_loss(q2, bellman_target)
        critic_loss = critic1_loss + critic2_loss

        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critics.parameters(), cfg.gradient_clip_norm)
        self.critic_optimizer.step()
        self.critic_updates += 1

        actor_loss_value: Optional[float] = None
        actor_policy_loss_value: Optional[float] = None
        actor_saturation_loss_value: Optional[float] = None
        action_saturation_fraction_value: Optional[float] = None
        if self.critic_updates % cfg.policy_delay == 0:
            predicted_action = self.actor(state_sequence)
            # Freeze critic parameters for this backward pass while retaining the
            # derivative dQ/da needed to train the actor.
            for parameter in self.critics.parameters():
                parameter.requires_grad_(False)
            actor_q1 = self.critics.q1(current_state, predicted_action)
            actor_policy_loss = -actor_q1.mean()
            actor_saturation_loss, action_saturation_fraction = (
                self._action_saturation_loss(
                    predicted_action, cfg.actor_saturation_margin
                )
            )
            actor_loss = (
                actor_policy_loss
                + cfg.actor_saturation_penalty * actor_saturation_loss
            )
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.gradient_clip_norm)
            self.actor_optimizer.step()
            for parameter in self.critics.parameters():
                parameter.requires_grad_(True)
            self.actor_updates += 1
            actor_loss_value = float(actor_loss.detach().cpu())
            actor_policy_loss_value = float(actor_policy_loss.detach().cpu())
            actor_saturation_loss_value = float(actor_saturation_loss.detach().cpu())
            action_saturation_fraction_value = float(
                action_saturation_fraction.detach().cpu()
            )
            self._soft_update(self.actor, self.actor_target, cfg.tau)
            self._soft_update(self.critics, self.critics_target, cfg.tau)

        return UpdateMetrics(
            critic_update=self.critic_updates,
            actor_update=self.actor_updates,
            critic1_loss=float(critic1_loss.detach().cpu()),
            critic2_loss=float(critic2_loss.detach().cpu()),
            actor_loss=actor_loss_value,
            actor_policy_loss=actor_policy_loss_value,
            actor_saturation_loss=actor_saturation_loss_value,
            action_saturation_fraction=action_saturation_fraction_value,
            target_q_mean=float(bellman_target.mean().detach().cpu()),
            q1_mean=float(q1.mean().detach().cpu()),
            q2_mean=float(q2.mean().detach().cpu()),
        )

    @torch.no_grad()
    def diagnostic_loss(self, batch: dict[str, np.ndarray]) -> UpdateMetrics:
        """Forward-only deterministic loss snapshot for one scenario category.

        Target-policy smoothing noise is intentionally omitted here so movement
        in a diagnostic curve reflects network/data changes rather than newly
        sampled target noise. No parameter or optimizer state is modified.
        """
        cfg = self.config
        state_sequence = torch.as_tensor(batch["state_sequence"], device=self.device)
        next_sequence = torch.as_tensor(batch["next_state_sequence"], device=self.device)
        current_state = torch.as_tensor(batch["current_state"], device=self.device)
        action = torch.as_tensor(batch["action"], device=self.device)
        reward = torch.as_tensor(batch["reward"], device=self.device)
        done = torch.as_tensor(batch["done"], device=self.device)
        next_current_state = next_sequence[:, -1, :]

        next_action = self.actor_target(next_sequence)
        target_q1, target_q2 = self.critics_target(next_current_state, next_action)
        target_q = torch.minimum(target_q1, target_q2)
        bellman_target = reward + cfg.gamma * (1.0 - done) * target_q
        q1, q2 = self.critics(current_state, action)
        critic1_loss = nn.functional.mse_loss(q1, bellman_target)
        critic2_loss = nn.functional.mse_loss(q2, bellman_target)
        predicted_action = self.actor(state_sequence)
        actor_q1 = self.critics.q1(current_state, predicted_action)
        actor_policy_loss = -actor_q1.mean()
        actor_saturation_loss, action_saturation_fraction = self._action_saturation_loss(
            predicted_action, cfg.actor_saturation_margin
        )
        actor_loss = (
            actor_policy_loss + cfg.actor_saturation_penalty * actor_saturation_loss
        )
        return UpdateMetrics(
            critic_update=self.critic_updates,
            actor_update=self.actor_updates,
            critic1_loss=float(critic1_loss.detach().cpu()),
            critic2_loss=float(critic2_loss.detach().cpu()),
            actor_loss=float(actor_loss.detach().cpu()),
            actor_policy_loss=float(actor_policy_loss.detach().cpu()),
            actor_saturation_loss=float(actor_saturation_loss.detach().cpu()),
            action_saturation_fraction=float(action_saturation_fraction.detach().cpu()),
            target_q_mean=float(bellman_target.mean().detach().cpu()),
            q1_mean=float(q1.mean().detach().cpu()),
            q2_mean=float(q2.mean().detach().cpu()),
        )

    @staticmethod
    @torch.no_grad()
    def _soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
        for source_parameter, target_parameter in zip(
            source.parameters(), target.parameters(), strict=True
        ):
            target_parameter.mul_(1.0 - tau)
            target_parameter.add_(source_parameter, alpha=tau)

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        environment_steps: int,
        episode_id: int,
        extra: Optional[dict[str, Any]] = None,
    ) -> Path:
        output = Path(path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "qbot2e_tld3_checkpoint_v1",
            "config": asdict(self.config),
            "network_dimensions": asdict(
                NetworkDimensions(history_length=self.config.history_length)
            ),
            "environment_steps": int(environment_steps),
            "episode_id": int(episode_id),
            "critic_updates": int(self.critic_updates),
            "actor_updates": int(self.actor_updates),
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critics": self.critics.state_dict(),
            "critics_target": self.critics_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "extra": extra or {},
        }
        # Never expose a partially written checkpoint and never truncate the
        # previous checkpoint if serialization fails.
        temporary_fd, temporary_name = tempfile.mkstemp(
            prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
        )
        os.close(temporary_fd)
        temporary = Path(temporary_name)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
        return output

    @staticmethod
    def _migrate_legacy_actor_state(
        actor: TLD3Actor, legacy: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """Embed a 128-wide actor in the new 256-wide actor exactly."""
        migrated = {name: value.clone() for name, value in actor.state_dict().items()}
        expected = {
            "fc1.weight": (128, 128),
            "fc1.bias": (128,),
            "fc2.weight": (128, 128),
            "fc2.bias": (128,),
            "output_layer.weight": (2, 128),
            "output_layer.bias": (2,),
        }
        for name, shape in expected.items():
            if name not in legacy or tuple(legacy[name].shape) != shape:
                raise ValueError(
                    f"unsupported legacy actor tensor {name}: "
                    f"shape={tuple(legacy[name].shape) if name in legacy else 'missing'}, "
                    f"expected={shape}"
                )
        for name, value in legacy.items():
            if name.startswith("lstm."):
                if name not in migrated or migrated[name].shape != value.shape:
                    raise ValueError(f"legacy actor LSTM tensor mismatch: {name}")
                migrated[name].copy_(value)

        migrated["fc1.weight"][:128].copy_(legacy["fc1.weight"])
        migrated["fc1.bias"][:128].copy_(legacy["fc1.bias"])
        # The preserved 128-wide path must not initially depend on new fc1
        # units. Extra fc2 units remain trainable but initially have zero
        # influence on the action output.
        migrated["fc2.weight"][:128].zero_()
        migrated["fc2.weight"][:128, :128].copy_(legacy["fc2.weight"])
        migrated["fc2.bias"][:128].copy_(legacy["fc2.bias"])
        migrated["output_layer.weight"].zero_()
        migrated["output_layer.weight"][:, :128].copy_(
            legacy["output_layer.weight"]
        )
        migrated["output_layer.bias"].copy_(legacy["output_layer.bias"])
        return migrated

    @staticmethod
    def _migrate_legacy_critics_state(
        critics: TwinCritic, legacy: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """Embed each old 128-wide critic in the new two-layer 512 network."""
        migrated = {
            name: value.clone() for name, value in critics.state_dict().items()
        }
        for prefix in ("q1.", "q2."):
            expected = {
                f"{prefix}state_layer.weight": (128, OBSERVATION_DIM),
                f"{prefix}state_layer.bias": (128,),
                f"{prefix}joint_layer.weight": (128, 128 + ACTION_DIM),
                f"{prefix}joint_layer.bias": (128,),
                f"{prefix}q_layer.weight": (1, 128),
                f"{prefix}q_layer.bias": (1,),
            }
            for name, shape in expected.items():
                if name not in legacy or tuple(legacy[name].shape) != shape:
                    raise ValueError(
                        f"unsupported legacy critic tensor {name}: "
                        f"shape={tuple(legacy[name].shape) if name in legacy else 'missing'}, "
                        f"expected={shape}"
                    )

            state_weight = migrated[f"{prefix}state_layer.weight"]
            state_bias = migrated[f"{prefix}state_layer.bias"]
            state_weight[:128].copy_(legacy[f"{prefix}state_layer.weight"])
            state_bias[:128].copy_(legacy[f"{prefix}state_layer.bias"])

            joint1_weight = migrated[f"{prefix}joint_layer1.weight"]
            joint1_bias = migrated[f"{prefix}joint_layer1.bias"]
            joint1_weight[:128].zero_()
            old_joint = legacy[f"{prefix}joint_layer.weight"]
            joint1_weight[:128, :128].copy_(old_joint[:, :128])
            joint1_weight[:128, 512 : 512 + ACTION_DIM].copy_(
                old_joint[:, 128 : 128 + ACTION_DIM]
            )
            joint1_bias[:128].copy_(legacy[f"{prefix}joint_layer.bias"])

            joint2_weight = migrated[f"{prefix}joint_layer2.weight"]
            joint2_bias = migrated[f"{prefix}joint_layer2.bias"]
            joint2_weight.zero_()
            joint2_weight[:128, :128].copy_(
                torch.eye(128, dtype=joint2_weight.dtype, device=joint2_weight.device)
            )
            joint2_bias.zero_()

            q_weight = migrated[f"{prefix}q_layer.weight"]
            q_weight.zero_()
            q_weight[:, :128].copy_(legacy[f"{prefix}q_layer.weight"])
            migrated[f"{prefix}q_layer.bias"].copy_(legacy[f"{prefix}q_layer.bias"])
        return migrated

    def load_checkpoint(
        self,
        path: str | Path,
        *,
        load_optimizers: bool = True,
        migrate_legacy_architecture: bool = False,
    ) -> dict[str, Any]:
        source = Path(path).expanduser().resolve()
        payload = torch.load(source, map_location=self.device, weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError(
                f"checkpoint payload must be a dict, got {type(payload).__name__}"
            )
        if payload.get("format") != "qbot2e_tld3_checkpoint_v1":
            raise ValueError(f"unsupported checkpoint format={payload.get('format')!r}")
        required = ("actor", "actor_target", "critics", "critics_target")
        missing = [name for name in required if name not in payload]
        if missing:
            raise ValueError(f"checkpoint is missing model states: {missing}")
        if load_optimizers:
            optimizer_missing = [
                name
                for name in ("actor_optimizer", "critic_optimizer")
                if name not in payload
            ]
            if optimizer_missing:
                raise ValueError(
                    f"checkpoint is missing optimizer states: {optimizer_missing}"
                )
        architecture_migrated = False
        try:
            self.actor.load_state_dict(payload["actor"])
            self.actor_target.load_state_dict(payload["actor_target"])
            self.critics.load_state_dict(payload["critics"])
            self.critics_target.load_state_dict(payload["critics_target"])
        except RuntimeError:
            if not migrate_legacy_architecture:
                raise
            self.actor.load_state_dict(
                self._migrate_legacy_actor_state(self.actor, payload["actor"])
            )
            self.actor_target.load_state_dict(
                self._migrate_legacy_actor_state(
                    self.actor_target, payload["actor_target"]
                )
            )
            self.critics.load_state_dict(
                self._migrate_legacy_critics_state(self.critics, payload["critics"])
            )
            self.critics_target.load_state_dict(
                self._migrate_legacy_critics_state(
                    self.critics_target, payload["critics_target"]
                )
            )
            architecture_migrated = True
        if load_optimizers and not architecture_migrated:
            self.actor_optimizer.load_state_dict(payload["actor_optimizer"])
            self.critic_optimizer.load_state_dict(payload["critic_optimizer"])
        self.critic_updates = int(payload.get("critic_updates", 0))
        self.actor_updates = int(payload.get("actor_updates", 0))
        payload["architecture_migrated"] = architecture_migrated
        payload["optimizer_state_loaded"] = bool(
            load_optimizers and not architecture_migrated
        )
        return payload

    def config_json(self) -> str:
        return json.dumps(asdict(self.config), sort_keys=True)
