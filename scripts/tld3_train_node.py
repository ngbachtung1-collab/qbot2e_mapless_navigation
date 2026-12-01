#!/usr/bin/env python3
"""Live TLD3/TD3 training node for simulation_08.

The node keeps the simulation_07 episode/reset/reward machinery, but replaces
its warm-up-only policy with a two-phase behavior policy:

1. replay prefill with structured exploration and no gradient descent;
2. online TD3 updates using recurrent actor histories and twin critics.

Training and data collection occur inside the same ROS process so the replay
buffer can be updated on every environment transition without crossing episode
boundaries.
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import sys
import time
import traceback
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException

from qbot2e_sim.msg import QbotObservation
from core.episode_manager import TLD3EpisodeManager, clamp
from core.replay_buffer import OnlineSequenceReplayBuffer
from core.td3 import TD3Config, TLD3Agent, UpdateMetrics
from core.reward import RewardConfig, compute_reward
from core.replay_buffer import EpisodeRecord, Transition
from core.scenario_manager import ScenarioSpec


class TLD3TrainingNode(TLD3EpisodeManager):
    """Environment runner + online recurrent replay + TD3/TLD3 optimizer."""

    def __init__(self) -> None:
        super().__init__(node_name="qbot_tld3_trainer", training_enabled=True)

        # Training parameters. These are project baseline presets, not claims that
        # the cited paper used the same values unless stated in simulation_08.md.
        self.declare_parameter("batch_size", 128)
        self.declare_parameter("warmup_transitions", 5000)
        self.declare_parameter("discount_factor", 0.99)
        self.declare_parameter("soft_update_tau", 0.005)
        self.declare_parameter("actor_learning_rate", 0.0003)
        self.declare_parameter("critic_learning_rate", 0.0003)
        self.declare_parameter("policy_delay", 2)
        self.declare_parameter("updates_per_environment_step", 1)
        self.declare_parameter("exploration_noise_std", 0.15)
        self.declare_parameter("target_policy_noise_std", 0.20)
        self.declare_parameter("target_noise_clip", 0.50)
        self.declare_parameter("gradient_clip_norm", 10.0)
        self.declare_parameter("training_seed", 20260809)
        self.declare_parameter("device", "auto")
        self.declare_parameter("checkpoint_every_episodes", 10)
        self.declare_parameter("checkpoint_path", "~/.ros/qbot2e_tld3/simulation_08_latest.pt")
        self.declare_parameter("training_replay_path", "~/.ros/qbot2e_tld3/simulation_08_replay.npz")
        self.declare_parameter("training_log_every_updates", 100)
        self.declare_parameter("action_log_every_steps", 100)

        # Curriculum: stage 0 is easy and is also used for replay prefill.
        self.declare_parameter("curriculum_enabled", True)
        self.declare_parameter("curriculum_stage1_end_step", 5000)
        self.declare_parameter("curriculum_stage2_end_step", 20000)

        cfg = TD3Config(
            history_length=self._history_length,
            replay_capacity=int(self.get_parameter("replay_capacity").value),
            batch_size=int(self.get_parameter("batch_size").value),
            warmup_transitions=int(self.get_parameter("warmup_transitions").value),
            gamma=float(self.get_parameter("discount_factor").value),
            tau=float(self.get_parameter("soft_update_tau").value),
            actor_learning_rate=float(self.get_parameter("actor_learning_rate").value),
            critic_learning_rate=float(self.get_parameter("critic_learning_rate").value),
            policy_delay=int(self.get_parameter("policy_delay").value),
            updates_per_environment_step=int(
                self.get_parameter("updates_per_environment_step").value
            ),
            exploration_noise_std=float(self.get_parameter("exploration_noise_std").value),
            target_policy_noise_std=float(
                self.get_parameter("target_policy_noise_std").value
            ),
            target_noise_clip=float(self.get_parameter("target_noise_clip").value),
            gradient_clip_norm=float(self.get_parameter("gradient_clip_norm").value),
            maximum_linear_speed_mps=self._v_max,
            maximum_angular_speed_radps=self._w_max,
        )
        cfg.validate()
        self._td3_config = cfg
        self._training_seed = int(self.get_parameter("training_seed").value)
        self._device_name = str(self.get_parameter("device").value)
        self._agent = TLD3Agent(
            cfg,
            device=self._device_name,
            seed=self._training_seed,
        )
        self._online_replay = OnlineSequenceReplayBuffer(
            cfg.replay_capacity,
            seed=self._training_seed,
        )
        self._policy_rng = np.random.default_rng(self._training_seed)
        self._history: deque[np.ndarray] = deque(maxlen=cfg.history_length)

        self._checkpoint_every = int(self.get_parameter("checkpoint_every_episodes").value)
        self._checkpoint_path = str(self.get_parameter("checkpoint_path").value)
        self._training_replay_path = str(self.get_parameter("training_replay_path").value)
        self._training_log_every = max(
            1, int(self.get_parameter("training_log_every_updates").value)
        )
        self._action_log_every = max(
            1, int(self.get_parameter("action_log_every_steps").value)
        )
        self._curriculum_enabled = bool(self.get_parameter("curriculum_enabled").value)
        self._stage1_end = int(self.get_parameter("curriculum_stage1_end_step").value)
        self._stage2_end = int(self.get_parameter("curriculum_stage2_end_step").value)
        if self._stage1_end < 0 or self._stage2_end < self._stage1_end:
            raise ValueError("curriculum boundaries must satisfy 0 <= stage1 <= stage2")

        self._total_environment_steps = 0
        self._training_started = False
        self._last_metrics: Optional[UpdateMetrics] = None
        self._episode_outcomes: dict[str, dict[str, int]] = {}
        self._actor_action_count = 0

        self._log(
            "info",
            "startup",
            "simulation-08",
            "ready",
            (
                f"device={self._agent.device}, batch={cfg.batch_size}, warmup={cfg.warmup_transitions}, "
                f"gamma={cfg.gamma}, tau={cfg.tau}, policy_delay={cfg.policy_delay}, "
                f"updates_per_step={cfg.updates_per_environment_step}"
            ),
        )
        self._log(
            "info",
            "training",
            "replay",
            "prefill",
            (
                f"No gradient updates until replay contains {cfg.warmup_transitions} transitions; "
                "the environment continues collecting easy-but-randomized experience."
            ),
        )

    # ------------------------------------------------------------------
    # Curriculum
    # ------------------------------------------------------------------
    def _allowed_categories(self) -> tuple[str, ...]:
        all_categories = self._scenario_sampler.categories
        if not self._curriculum_enabled:
            return all_categories
        if self._total_environment_steps < self._stage1_end:
            preferred = ("open_space", "frontal_block", "left_block", "right_block")
        elif self._total_environment_steps < self._stage2_end:
            preferred = (
                "open_space",
                "frontal_block",
                "left_block",
                "right_block",
                "narrow_gate",
                "slalom",
            )
        else:
            return all_categories
        return tuple(category for category in preferred if category in all_categories)

    def _curriculum_stage(self) -> str:
        if not self._curriculum_enabled:
            return "mixed"
        if self._total_environment_steps < self._stage1_end:
            return "stage-0-easy"
        if self._total_environment_steps < self._stage2_end:
            return "stage-1-static-mixed"
        return "stage-2-full-mixed"

    def _sample_training_scenario(self) -> ScenarioSpec:
        allowed = set(self._allowed_categories())
        if not allowed:
            raise RuntimeError("curriculum has no categories available in scenario file")
        for _ in range(200):
            scenario = self._scenario_sampler.sample_training()
            if scenario.category in allowed:
                self._log(
                    "info",
                    "curriculum",
                    self._curriculum_stage(),
                    "sampled",
                    f"environment_steps={self._total_environment_steps}, category={scenario.category}",
                )
                return scenario
        raise RuntimeError(f"failed to sample one of curriculum categories {sorted(allowed)}")

    # ------------------------------------------------------------------
    # Episode lifecycle
    # ------------------------------------------------------------------
    def _activate_episode(self) -> None:
        super()._activate_episode()
        self._history.clear()

    def _finish_episode(self, outcome: str) -> None:
        assert self._current_episode is not None
        self._publish_stop(f"episode terminal: {outcome}")
        self._episode_active = False
        self._current_episode.outcome = outcome
        length = self._current_episode.length
        total_reward = sum(t.reward for t in self._current_episode.transitions)
        category = self._current_episode.scenario.category
        row = self._episode_outcomes.setdefault(
            category, {"episodes": 0, "success": 0, "collision": 0, "timeout": 0}
        )
        row["episodes"] += 1
        if outcome in row:
            row[outcome] += 1

        self._log(
            "info",
            "episode",
            "lifecycle",
            "finished",
            (
                f"episode={self._current_episode.episode_id}, category={category}, outcome={outcome}, "
                f"steps={length}, return={total_reward:.3f}, global_steps={self._total_environment_steps}, "
                f"replay={len(self._online_replay)}, critic_updates={self._agent.critic_updates}, "
                f"actor_updates={self._agent.actor_updates}"
            ),
        )
        self._log_training_coverage()

        if self._checkpoint_every > 0 and self._episode_id % self._checkpoint_every == 0:
            self._save_training_state()

        self._current_episode = None
        self._current_scenario = None
        self._history.clear()
        self._next_episode_due = time.monotonic() + 0.5

    # ------------------------------------------------------------------
    # Observation -> transition -> replay -> optimization -> next action
    # ------------------------------------------------------------------
    def _on_observation(self, message: QbotObservation) -> None:
        now = time.monotonic()
        vector = np.asarray(message.vector, dtype=np.float32)
        if vector.shape != (22,) or not np.isfinite(vector).all():
            raise ValueError(f"invalid observation vector shape={vector.shape}")

        self._latest_observation = message
        self._latest_observation_receipt = now
        if not self._episode_active or self._current_episode is None:
            return

        current_goal_distance = float(message.goal_distance_m)
        if not math.isfinite(current_goal_distance):
            raise ValueError("goal distance is non-finite")

        # First state of an episode establishes the initial policy action.
        if self._previous_state is None or self._previous_action is None:
            self._history.clear()
            self._history.append(vector.copy())
            self._previous_state = vector.copy()
            self._previous_goal_distance = current_goal_distance
            self._previous_dynamic_distance = self._current_dynamic_distance()
            self._previous_action = self._choose_training_action(message)
            return

        assert self._previous_goal_distance is not None
        step_index = len(self._current_episode.transitions)
        collision_reason = self._collision_reason_now()
        collision = collision_reason is not None
        self._last_collision_reason = collision_reason
        success = current_goal_distance <= self._goal_threshold and not collision
        timeout = (step_index + 1) >= self._max_steps and not success and not collision
        done = success or collision or timeout
        outcome = (
            "success"
            if success
            else "collision"
            if collision
            else "timeout"
            if timeout
            else "running"
        )

        current_dynamic_distance = self._current_dynamic_distance()
        reward = compute_reward(
            previous_goal_distance_m=self._previous_goal_distance,
            current_goal_distance_m=current_goal_distance,
            success=success,
            collision=collision,
            timeout=timeout,
            config=self._reward_config,
            previous_dynamic_distance_m=self._previous_dynamic_distance,
            current_dynamic_distance_m=current_dynamic_distance,
        )

        transition = Transition(
            state=self._previous_state.copy(),
            action=self._previous_action.copy(),
            reward=reward.total,
            next_state=vector.copy(),
            done=done,
            outcome=outcome,
            episode_id=self._current_episode.episode_id,
            scenario_id=self._current_episode.scenario.scenario_id,
            scenario_category=self._current_episode.scenario.category,
            step_index=step_index,
        )
        transition.validate()
        self._current_episode.transitions.append(transition)
        self._online_replay.add(transition)
        self._total_environment_steps += 1

        if step_index == 0 or (step_index + 1) % 25 == 0 or done:
            self._log(
                "info",
                "replay",
                "transition",
                "stored",
                (
                    f"episode={transition.episode_id}, step={step_index + 1}, "
                    f"global_step={self._total_environment_steps}, category={transition.scenario_category}, "
                    f"reward={reward.total:.3f}, replay={len(self._online_replay)}, done={done}, outcome={outcome}"
                ),
            )

        self._train_after_environment_step()

        if done:
            self._finish_episode(outcome)
            return

        self._history.append(vector.copy())
        self._previous_state = vector.copy()
        self._previous_goal_distance = current_goal_distance
        self._previous_dynamic_distance = current_dynamic_distance
        self._previous_action = self._choose_training_action(message)

    def _train_after_environment_step(self) -> None:
        cfg = self._td3_config
        if len(self._online_replay) < cfg.warmup_transitions:
            if len(self._online_replay) % 500 == 0:
                self._log(
                    "info",
                    "training",
                    "replay",
                    "warming",
                    f"collected={len(self._online_replay)}/{cfg.warmup_transitions}; optimizer=disabled",
                )
            return

        if not self._training_started:
            valid = self._online_replay.valid_window_count(cfg.history_length)
            if valid < cfg.batch_size:
                self._log(
                    "warning",
                    "training",
                    "replay",
                    "waiting",
                    f"warmup reached but only {valid} valid H={cfg.history_length} windows; need batch={cfg.batch_size}",
                )
                return
            self._training_started = True
            self._log(
                "info",
                "training",
                "optimizer",
                "enabled",
                (
                    f"replay={len(self._online_replay)}, valid_windows={valid}; "
                    "critic and delayed actor updates begin now"
                ),
            )

        for _ in range(cfg.updates_per_environment_step):
            batch = self._online_replay.sample(cfg.batch_size, cfg.history_length)
            metrics = self._agent.update(batch)
            self._last_metrics = metrics
            if metrics.critic_update == 1 or metrics.critic_update % self._training_log_every == 0:
                actor_text = "n/a" if metrics.actor_loss is None else f"{metrics.actor_loss:.5f}"
                self._log(
                    "info",
                    "training",
                    "td3",
                    "update",
                    (
                        f"critic_update={metrics.critic_update}, actor_update={metrics.actor_update}, "
                        f"Lq1={metrics.critic1_loss:.5f}, Lq2={metrics.critic2_loss:.5f}, "
                        f"La={actor_text}, y_mean={metrics.target_q_mean:.4f}, "
                        f"q1_mean={metrics.q1_mean:.4f}, q2_mean={metrics.q2_mean:.4f}"
                    ),
                )

    # ------------------------------------------------------------------
    # Behavior policy
    # ------------------------------------------------------------------
    def _choose_training_action(self, observation: QbotObservation) -> np.ndarray:
        cfg = self._td3_config
        # Before replay warm-up is complete, and while a new episode has fewer
        # than H observations, use the structured exploration policy inherited
        # from simulation_07. This is data generation, not supervised labels.
        if len(self._online_replay) < cfg.warmup_transitions or len(self._history) < cfg.history_length:
            return super()._choose_and_publish_action(observation)

        sequence = np.stack(tuple(self._history), axis=0).astype(np.float32)
        action = self._agent.action(sequence, exploration=True, rng=self._policy_rng)
        command = Twist()
        command.linear.x = float(action[0] * self._v_max)
        command.angular.z = float(action[1] * self._w_max)
        self._command_publisher.publish(command)
        self._actor_action_count += 1
        if self._actor_action_count == 1 or self._actor_action_count % self._action_log_every == 0:
            self._log(
                "info",
                "policy",
                "actor",
                "exploration-action",
                (
                    f"count={self._actor_action_count}, normalized=(v={action[0]:.4f},omega={action[1]:.4f}), "
                    f"physical=(v={command.linear.x:.4f}m/s,omega={command.angular.z:.4f}rad/s)"
                ),
            )
        return action

    # ------------------------------------------------------------------
    # Minimal training diagnostics / persistence. Full analytics is simulation_09.
    # ------------------------------------------------------------------
    def _log_training_coverage(self) -> None:
        transition_coverage = self._online_replay.coverage()
        transition_text = " | ".join(
            f"{category}:T{transition_coverage[category]}"
            for category in sorted(transition_coverage)
        )
        episode_text = " | ".join(
            (
                f"{category}:E{row['episodes']}/S{row['success']}/"
                f"C{row['collision']}/TO{row['timeout']}"
            )
            for category, row in sorted(self._episode_outcomes.items())
        )
        self._log(
            "info",
            "sampling",
            "coverage",
            "report",
            f"replay[{transition_text or 'empty'}] episodes[{episode_text or 'empty'}]",
        )

    def _save_training_state(self) -> None:
        coverage = self._online_replay.coverage()
        checkpoint = self._agent.save_checkpoint(
            self._checkpoint_path,
            environment_steps=self._total_environment_steps,
            episode_id=self._episode_id,
            extra={
                "curriculum_stage": self._curriculum_stage(),
                "replay_size": len(self._online_replay),
                "coverage": coverage,
            },
        )
        replay = self._online_replay.save_npz(self._training_replay_path)
        self._log(
            "info",
            "training",
            "checkpoint",
            "saved",
            f"checkpoint={checkpoint}, replay={replay}",
        )

    def shutdown(self) -> None:
        self._episode_active = False
        if rclpy.ok():
            self._publish_stop("TLD3 trainer shutdown")
        try:
            self._save_training_state()
        except Exception as error:
            print(
                f"[shutdown][simulation-08][save-error] {type(error).__name__}: {error}",
                file=sys.stderr,
                flush=True,
            )
        self._pose_executor.shutdown(wait=False, cancel_futures=True)


def main(args: Optional[list[str]] = None) -> None:
    print("[process][simulation-08][starting] TLD3 trainer entered main().", flush=True)
    node: Optional[TLD3TrainingNode] = None
    initialized = False
    exit_code = 0
    try:
        rclpy.init(args=args)
        initialized = True
        node = TLD3TrainingNode()
        node._log("info", "process", "executor", "spinning", "Entering rclpy.spin().")
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        print("[shutdown][simulation-08][requested] executor shutdown received.", flush=True)
    except Exception as error:
        exit_code = 1
        trace = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        if node is not None and rclpy.ok():
            node.get_logger().fatal(
                f"[process][simulation-08][fatal] {type(error).__name__}: {error}\n{trace}"
            )
        else:
            print(
                f"[process][simulation-08][fatal] {type(error).__name__}: {error}\n{trace}",
                file=sys.stderr,
                flush=True,
            )
    finally:
        if node is not None:
            try:
                node.shutdown()
                node.destroy_node()
            except Exception as error:
                print(
                    f"[shutdown][simulation-08][destroy-error] {type(error).__name__}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
                exit_code = 1
        if initialized and rclpy.ok():
            rclpy.shutdown()
        print(f"[shutdown][simulation-08][complete] exit_code={exit_code}", flush=True)
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
