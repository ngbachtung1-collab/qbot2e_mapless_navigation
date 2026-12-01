#!/usr/bin/env python3
"""Offline functional test for simulation_08 TD3/TLD3 optimizer."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.networks import TLD3Actor
from core.replay_buffer import OnlineSequenceReplayBuffer
from core.td3 import TD3Config, TLD3Agent
from core.replay_buffer import Transition


class LegacyCritic(nn.Module):
    """The pre-migration 128 -> 128 -> Q critic used by the saved checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.state_layer = nn.Linear(22, 128)
        self.joint_layer = nn.Linear(130, 128)
        self.q_layer = nn.Linear(128, 1)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        state_features = torch.relu(self.state_layer(state))
        joint = torch.cat((state_features, action), dim=-1)
        return self.q_layer(torch.relu(self.joint_layer(joint)))


class LegacyTwinCritic(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q1 = LegacyCritic()
        self.q2 = LegacyCritic()


def make_transition(episode: int, step: int, done: bool = False) -> Transition:
    rng = np.random.default_rng(episode * 10_000 + step)
    state = rng.uniform(-1.0, 1.0, size=(22,)).astype(np.float32)
    next_state = (state + rng.normal(0.0, 0.02, size=(22,))).astype(np.float32)
    action = np.asarray(
        [rng.uniform(0.0, 1.0), rng.uniform(-1.0, 1.0)], dtype=np.float32
    )
    reward = float(rng.normal(0.1, 0.5))
    return Transition(
        state=state,
        action=action,
        reward=reward,
        next_state=next_state,
        done=done,
        outcome="timeout" if done else "running",
        episode_id=episode,
        scenario_id=f"synthetic_{episode}",
        scenario_category="open_space" if episode % 2 == 0 else "frontal_block",
        step_index=step,
    )


def main() -> None:
    cfg = TD3Config(
        replay_capacity=500,
        batch_size=32,
        warmup_transitions=64,
        actor_learning_rate=3.0e-4,
        critic_learning_rate=3.0e-4,
    )
    replay = OnlineSequenceReplayBuffer(cfg.replay_capacity, seed=7)
    for episode in range(1, 11):
        for step in range(40):
            replay.add(make_transition(episode, step, done=(step == 39)))

    assert len(replay) == 400
    assert replay.valid_window_count(cfg.history_length) > cfg.batch_size
    batch = replay.sample(cfg.batch_size, cfg.history_length)
    assert batch["state_sequence"].shape == (32, 6, 22)
    assert batch["next_state_sequence"].shape == (32, 6, 22)
    assert batch["current_state"].shape == (32, 22)
    assert batch["action"].shape == (32, 2)
    assert batch["reward"].shape == (32, 1)
    assert batch["done"].shape == (32, 1)

    agent = TLD3Agent(cfg, device="cpu", seed=7)
    centered_loss, centered_fraction = agent._action_saturation_loss(
        torch.tensor([[0.5, 0.0]], dtype=torch.float32),
        cfg.actor_saturation_margin,
    )
    edge_loss, edge_fraction = agent._action_saturation_loss(
        torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        cfg.actor_saturation_margin,
    )
    assert float(centered_loss) == 0.0 and float(centered_fraction) == 0.0
    assert float(edge_loss) == 1.0 and float(edge_fraction) == 1.0
    before = [p.detach().clone() for p in agent.actor.parameters()]
    metrics = None
    for _ in range(8):
        metrics = agent.update(replay.sample(cfg.batch_size, cfg.history_length))
    assert metrics is not None
    assert metrics.critic_update == 8
    assert metrics.actor_update == 4
    assert np.isfinite(metrics.critic1_loss)
    assert np.isfinite(metrics.critic2_loss)
    assert metrics.actor_loss is not None and np.isfinite(metrics.actor_loss)
    assert metrics.actor_policy_loss is not None and np.isfinite(metrics.actor_policy_loss)
    assert metrics.actor_saturation_loss is not None and np.isfinite(metrics.actor_saturation_loss)
    assert metrics.action_saturation_fraction is not None
    assert 0.0 <= metrics.action_saturation_fraction <= 1.0
    actor_changed = any(not torch.equal(a, b) for a, b in zip(before, agent.actor.parameters()))
    assert actor_changed, "actor parameters did not change"

    # Verify fixed-capacity eviction and episode-boundary safety after wraparound.
    for episode in range(11, 21):
        for step in range(30):
            replay.add(make_transition(episode, step, done=(step == 29)))
    assert len(replay) == cfg.replay_capacity
    wrapped = replay.sample(cfg.batch_size, cfg.history_length)
    assert wrapped["state_sequence"].shape == (32, 6, 22)

    # Check action contract.
    seq = wrapped["state_sequence"][0]
    action = agent.action(seq, exploration=False, rng=np.random.default_rng(1))
    assert 0.0 <= float(action[0]) <= 1.0
    assert -1.0 <= float(action[1]) <= 1.0

    with tempfile.TemporaryDirectory() as temp:
        checkpoint = Path(temp) / "smoke.pt"
        replay_file = Path(temp) / "replay.npz"
        agent.save_checkpoint(checkpoint, environment_steps=1234, episode_id=42)
        replay.save_npz(replay_file)
        assert checkpoint.exists() and checkpoint.stat().st_size > 0
        assert replay_file.exists() and replay_file.stat().st_size > 0
        restored = OnlineSequenceReplayBuffer(cfg.replay_capacity, seed=7)
        assert restored.load_npz(replay_file) == len(replay)
        restored.scale_rewards(2.0)

        # Widened-network checkpoint migration preserves the legacy actor and
        # critic outputs exactly at load time while using fresh optimizer state.
        legacy_actor = TLD3Actor(hidden_dim=128)
        legacy_actor_target = TLD3Actor(hidden_dim=128)
        legacy_actor_target.load_state_dict(legacy_actor.state_dict())
        legacy_critics = LegacyTwinCritic()
        legacy_critics_target = LegacyTwinCritic()
        legacy_critics_target.load_state_dict(legacy_critics.state_dict())
        probe_sequence = torch.rand(5, cfg.history_length, 22)
        probe_state = probe_sequence[:, -1]
        with torch.no_grad():
            legacy_action = legacy_actor(probe_sequence)
            legacy_q1 = legacy_critics.q1(probe_state, legacy_action)
            legacy_q2 = legacy_critics.q2(probe_state, legacy_action)
        legacy_checkpoint = Path(temp) / "legacy_128.pt"
        torch.save(
            {
                "format": "qbot2e_tld3_checkpoint_v1",
                "config": {},
                "environment_steps": 200_000,
                "episode_id": 123,
                "critic_updates": 10,
                "actor_updates": 5,
                "actor": legacy_actor.state_dict(),
                "actor_target": legacy_actor_target.state_dict(),
                "critics": legacy_critics.state_dict(),
                "critics_target": legacy_critics_target.state_dict(),
                "extra": {},
            },
            legacy_checkpoint,
        )
        migrated_agent = TLD3Agent(cfg, device="cpu", seed=99)
        migrated_payload = migrated_agent.load_checkpoint(
            legacy_checkpoint,
            load_optimizers=False,
            migrate_legacy_architecture=True,
        )
        with torch.no_grad():
            migrated_action = migrated_agent.actor(probe_sequence)
            migrated_q1, migrated_q2 = migrated_agent.critics(
                probe_state, migrated_action
            )
        assert migrated_payload["architecture_migrated"] is True
        assert migrated_payload["optimizer_state_loaded"] is False
        assert torch.allclose(migrated_action, legacy_action, atol=1.0e-7)
        assert torch.allclose(migrated_q1, legacy_q1, atol=1.0e-7)
        assert torch.allclose(migrated_q2, legacy_q2, atol=1.0e-7)

    print("[simulation_08][smoke][PASS]")
    print(f"replay={len(replay)}, valid_windows={replay.valid_window_count(cfg.history_length)}")
    print(
        f"critic_updates={agent.critic_updates}, actor_updates={agent.actor_updates}, "
        f"Lq1={metrics.critic1_loss:.6f}, Lq2={metrics.critic2_loss:.6f}, La={metrics.actor_loss:.6f}"
    )
    print(f"action_norm=[{action[0]:.4f}, {action[1]:.4f}]")
    print(f"coverage={replay.coverage()}")


if __name__ == "__main__":
    main()
