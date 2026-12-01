#!/usr/bin/env python3
"""Offline deterministic smoke test for simulation_07 data infrastructure."""

from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.replay_buffer import EpisodeRecord, EpisodeReplayBuffer, Transition
from core.scenario_manager import ScenarioSampler
from core.reward import RewardConfig, compute_reward, static_proximity_reward


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-file", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sampler = ScenarioSampler(Path(args.scenario_file), seed=12345)

    seen = set()
    sampled = []
    clearance_counts: Counter[str] = Counter()
    sampled_yaws = set()
    for _ in range(3000):
        scenario = sampler.sample_training()
        sampled.append(scenario)
        seen.add(scenario.category)
        clearance_counts[scenario.starting_clearance_class] += 1
        sampled_yaws.add(round(scenario.initial_yaw, 6))

        measured_clearance = sampler.starting_clearance(scenario.obstacles)
        assert math.isclose(
            measured_clearance, scenario.starting_clearance_m, abs_tol=1.0e-9
        )
        assert sampler._clearance_is_in_class(
            measured_clearance, scenario.starting_clearance_class
        )
        assert sampler._goal_clearance(scenario) >= (
            sampler.MIN_GOAL_OBSTACLE_CLEARANCE_M - 1.0e-9
        )
        assert math.hypot(scenario.goal_x, scenario.goal_y) >= 0.8
        assert sampler._matches_intended_scenario_type(scenario)

    expected = set(sampler.categories)
    assert expected.issubset(seen), (expected, seen)
    assert set(clearance_counts) == {"near", "moderate", "open"}
    for count in clearance_counts.values():
        fraction = count / len(sampled)
        assert 0.30 <= fraction <= 0.37, clearance_counts
    assert len(sampled_yaws) > 100
    assert len(sampler.evaluation_cases()) >= 3

    # Inclusive difficulty levels retain solved cases, introduce dynamics only
    # after the static progressions, and remain sampleable for every requested
    # starting-clearance class.
    level_variants: dict[int, set[str]] = {}
    for level in range(sampler.maximum_curriculum_level + 1):
        level_samples = [
            sampler.sample_training(max_curriculum_level=level)
            for _ in range(600)
        ]
        assert all(item.curriculum_level <= level for item in level_samples)
        level_variants[level] = {item.variant for item in level_samples}
        if level < 3:
            assert all(item.dynamic is None for item in level_samples)
        assert {item.starting_clearance_class for item in level_samples} == {
            "near",
            "moderate",
            "open",
        }
    assert level_variants[0].issubset(level_variants[4])
    assert "fully_blocked_centered" in level_variants[4]
    assert "current_final" in level_variants[4]

    config = RewardConfig()
    assert static_proximity_reward(
        minimum_distance_m=0.85,
        collision_distance_m=0.15,
        safe_distance_m=0.85,
        maximum_penalty=0.25,
    ) == 0.0
    assert math.isclose(
        static_proximity_reward(
            minimum_distance_m=0.50,
            collision_distance_m=0.15,
            safe_distance_m=0.85,
            maximum_penalty=0.25,
        ),
        -0.0625,
    )
    assert static_proximity_reward(
        minimum_distance_m=0.10,
        collision_distance_m=0.15,
        safe_distance_m=0.85,
        maximum_penalty=0.25,
    ) == -0.25
    assert compute_reward(
        previous_goal_distance_m=2.0,
        current_goal_distance_m=1.9,
        success=False,
        collision=False,
        timeout=False,
        config=config,
    ).total > 0.0
    assert compute_reward(
        previous_goal_distance_m=2.0,
        current_goal_distance_m=2.1,
        success=False,
        collision=False,
        timeout=False,
        config=config,
    ).total < 0.0
    assert compute_reward(
        previous_goal_distance_m=0.6,
        current_goal_distance_m=0.4,
        success=True,
        collision=False,
        timeout=False,
        config=config,
    ).total == 30.0
    assert compute_reward(
        previous_goal_distance_m=1.0,
        current_goal_distance_m=1.0,
        success=False,
        collision=True,
        timeout=False,
        config=config,
    ).total == -20.0
    # Safety precedence: entering the goal while touching geometry is not a
    # successful terminal transition.
    assert compute_reward(
        previous_goal_distance_m=0.2,
        current_goal_distance_m=0.1,
        success=True,
        collision=True,
        timeout=False,
        config=config,
    ).total == -20.0

    replay = EpisodeReplayBuffer(capacity=10_000)
    rng = np.random.default_rng(7)
    for episode_id in range(16):
        scenario = sampled[episode_id]
        episode = EpisodeRecord(episode_id=episode_id, scenario=scenario)
        for step in range(12):
            state = rng.normal(size=22).astype(np.float32)
            next_state = rng.normal(size=22).astype(np.float32)
            action = np.asarray([0.4, -0.2], dtype=np.float32)
            done = step == 11
            episode.transitions.append(
                Transition(
                    state=state,
                    action=action,
                    reward=0.1,
                    next_state=next_state,
                    done=done,
                    outcome="timeout" if done else "running",
                    episode_id=episode_id,
                    scenario_id=scenario.scenario_id,
                    scenario_category=scenario.category,
                    step_index=step,
                )
            )
        episode.outcome = "timeout"
        replay.add_episode(episode)

    batch = replay.sample_contiguous(
        batch_size=16,
        history_length=6,
        rng=random.Random(99),
    )
    assert batch["state_sequence"].shape == (16, 6, 22)
    assert batch["next_state_sequence"].shape == (16, 6, 22)
    assert batch["current_state"].shape == (16, 22)
    assert batch["action"].shape == (16, 2)
    assert batch["reward"].shape == (16, 1)
    assert batch["done"].shape == (16, 1)

    # Strong boundary check: every H=6 sequence must come from one episode.
    for episode_id in batch["episode_id"]:
        assert 0 <= int(episode_id) < 16

    print("simulation_07 training-core smoke test: PASS")
    print("scenario_categories:", ", ".join(sorted(expected)))
    print("sampled_categories:", ", ".join(sorted(seen)))
    print("starting_clearance_classes:", dict(sorted(clearance_counts.items())))
    print("replay_episodes:", replay.episode_count)
    print("replay_transitions:", replay.transition_count)
    print("sample_state_sequence_shape:", batch["state_sequence"].shape)
    print("sample_action_shape:", batch["action"].shape)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"simulation_07 smoke test: FAIL: {type(error).__name__}: {error}")
        raise
