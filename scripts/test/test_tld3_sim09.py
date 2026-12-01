#!/usr/bin/env python3
"""Offline structural smoke test for simulation_09 recurrent TD3/replay/metrics."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import random
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.metrics import CsvSink
from core.replay_buffer import OnlineSequenceReplayBuffer
from core.td3 import TD3Config, TLD3Agent
from core.scenario_manager import ScenarioSampler, sample_randomized_spawn
from core.replay_buffer import Transition


def main() -> None:
    scenario_file = Path(__file__).resolve().parents[2] / "params" / "qbot2e_scenarios.yaml"
    sampler = ScenarioSampler(scenario_file, seed=90)
    spawn_rng = random.Random(91)
    spawns: list[tuple[float, float]] = []
    attempts = 0
    while len(spawns) < 300 and attempts < 3000:
        attempts += 1
        scenario = sampler.sample_training(max_curriculum_level=4)
        sampled_spawn = sample_randomized_spawn(
            scenario=scenario,
            rng=spawn_rng,
            position_jitter_m=0.30,
            minimum_offset_m=0.05,
            sample_attempts=200,
            robot_radius_m=0.175,
            world_half_extent_m=2.50,
            obstacle_size_x_m=1.00,
            obstacle_size_y_m=0.40,
        )
        if sampled_spawn is None:
            continue
        spawn_x, spawn_y, clearance = sampled_spawn
        assert math.hypot(spawn_x, spawn_y) >= 0.05
        assert ScenarioSampler._clearance_is_in_class(
            clearance, scenario.starting_clearance_class
        )
        spawns.append((round(spawn_x, 6), round(spawn_y, 6)))
    assert len(spawns) == 300
    assert len(set(spawns)) > 290

    cfg = TD3Config(
        history_length=9,
        replay_capacity=5000,
        batch_size=64,
        warmup_transitions=512,
    )
    agent = TLD3Agent(cfg, device="cpu", seed=9)
    replay = OnlineSequenceReplayBuffer(cfg.replay_capacity, seed=9)
    rng = np.random.default_rng(9)

    for episode_id in range(1, 13):
        state = rng.normal(size=(22,)).astype(np.float32)
        for step in range(70):
            next_state = (state + 0.02 * rng.normal(size=(22,))).astype(np.float32)
            action = np.asarray(
                [rng.uniform(0.0, 1.0), rng.uniform(-1.0, 1.0)], dtype=np.float32
            )
            done = step == 69
            replay.add(
                Transition(
                    state=state,
                    action=action,
                    reward=float(rng.normal(scale=0.2)),
                    next_state=next_state,
                    done=done,
                    outcome="timeout" if done else "running",
                    episode_id=episode_id,
                    scenario_id=f"smoke_{episode_id}",
                    scenario_category="open_space" if episode_id % 2 else "frontal_block",
                    step_index=step,
                )
            )
            state = next_state

    valid = replay.valid_window_count(cfg.history_length)
    if valid < cfg.batch_size:
        raise RuntimeError(f"insufficient valid H=9 windows: {valid}")

    metrics = None
    for _ in range(4):
        metrics = agent.update(replay.sample(cfg.batch_size, cfg.history_length))
    assert metrics is not None
    assert metrics.actor_saturation_loss is not None
    assert metrics.action_saturation_fraction is not None

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "replay.npz"
        replay.save_npz(path)
        restored = OnlineSequenceReplayBuffer(cfg.replay_capacity, seed=9)
        restored_count = restored.load_npz(path)
        if restored_count != len(replay):
            raise RuntimeError("replay restore count mismatch")
        csv_path = Path(directory) / "metric.csv"
        sink = CsvSink(csv_path, ("critic_update", "loss"))
        sink.write({"critic_update": metrics.critic_update, "loss": metrics.critic1_loss})
        sink.close()
        if not csv_path.exists() or csv_path.stat().st_size == 0:
            raise RuntimeError("CSV metric write failed")

        # Resume must preserve legacy metrics while adding new reward/loss fields.
        legacy_path = Path(directory) / "legacy_metric.csv"
        legacy = CsvSink(legacy_path, ("episode", "return"))
        legacy.write({"episode": 1, "return": -5.0})
        legacy.close()
        upgraded = CsvSink(legacy_path, ("episode", "return", "real_return"))
        upgraded.write({"episode": 2, "return": -10.0, "real_return": -5.0})
        upgraded.close()
        header = legacy_path.read_text(encoding="utf-8").splitlines()[0]
        if header != "episode,return,real_return":
            raise RuntimeError(f"CSV header migration failed: {header}")

        # A reward-schema replacement must retain retired columns and their
        # historical values while appending the new fields. This mirrors the
        # large trajectory.csv used by resumed simulation_09 training.
        trajectory_path = Path(directory) / "trajectory.csv"
        old_trajectory = CsvSink(
            trajectory_path,
            ("episode", "stall_penalty", "clearance_penalty"),
        )
        old_trajectory.write(
            {"episode": 1, "stall_penalty": 0.1, "clearance_penalty": 0.2}
        )
        old_trajectory.close()
        new_trajectory = CsvSink(
            trajectory_path,
            ("episode", "static_proximity_reward", "nearest_obstacle_distance_m"),
            preserve_unknown_fields=True,
        )
        new_trajectory.write(
            {
                "episode": 2,
                "static_proximity_reward": -0.05,
                "nearest_obstacle_distance_m": 0.5,
            }
        )
        new_trajectory.close()
        with trajectory_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert list(rows[0]) == [
            "episode",
            "stall_penalty",
            "clearance_penalty",
            "static_proximity_reward",
            "nearest_obstacle_distance_m",
        ]
        assert rows[0]["stall_penalty"] == "0.1"
        assert rows[0]["clearance_penalty"] == "0.2"
        assert rows[1]["stall_penalty"] == ""
        assert rows[1]["static_proximity_reward"] == "-0.05"

    print("[simulation_09][smoke][PASS]")
    print(f"randomized_spawns={len(spawns)}, unique={len(set(spawns))}")
    print(f"replay={len(replay)}, valid_H9_windows={valid}")
    print(
        f"critic_updates={agent.critic_updates}, actor_updates={agent.actor_updates}, "
        f"Lq1={metrics.critic1_loss:.6f}, Lq2={metrics.critic2_loss:.6f}"
    )


if __name__ == "__main__":
    main()
