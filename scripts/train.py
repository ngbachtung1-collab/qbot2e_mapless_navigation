#!/usr/bin/env python3
"""Cumulative TLD3/TD3 trainer for simulation_09.

Simulation_09 keeps the strict fresh-post-reset odometry gate from simulation_08,
preserves approximately 0.6 s of recurrent history at 15 Hz, keeps a small
constant per-step cost, adds a finite training budget, and records CSV metrics for
graphical analysis.
"""

from __future__ import annotations

if __name__ == "__main__" and __file__.endswith("/tld3_train_node_sim09.py"):
    from train import main
    main()
    raise SystemExit

from collections import deque
from dataclasses import asdict
import hashlib
import math
import os
import shutil
import tempfile
import json
from pathlib import Path
import sys
import time
import traceback
from typing import Optional
import uuid

import numpy as np
import torch
import rclpy
from geometry_msgs.msg import Twist
from std_msgs.msg import String
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from core.observation import LaserBuffer
from core import project_root as resolve_project_root

from qbot2e_sim.msg import QbotObservation
from core.episode_manager import TLD3EpisodeManager
from core.metrics import CsvSink, safe_mean
from core.replay_buffer import OnlineSequenceReplayBuffer
from core.td3 import TD3Config, TLD3Agent, UpdateMetrics
from core.reward import static_proximity_reward
from core.scenario_manager import ScenarioSpec
from core.replay_buffer import Transition
from core.gazebo_interface import contact_matches_collision_geometry
from core.reward import evaluate_sim09_step
from core.dataset import AppendOnlyLedger
from core.scenario_manager import (
    ScenarioManifestBindingError,
    load_source_scenario_bindings,
    require_binding,
)
from core.td3 import inspect_checkpoint
from core.replay_buffer import (
    FrozenC6H9Replay,
    natural_frozen_sampler_config,
)
from core.training import TrainingManager
from core.replay_buffer import sample_fixed_mix
from core.scenario_manager import ApprovedPoolSampler
from core.episode_manager import EpisodeQuarantine
from core.episode_manager import save_unverified_episode
from core.episode_manager import TerminalTrainerClient
from core.episode_manager import TerminalRosHandshakeMixin
from core.gazebo_interface import resolve_pose_source_lineage
from core.gazebo_interface import DynamicPoseBuffer, publish_dynamic_velocity

try:
    from gz.msgs.twist_pb2 import Twist as GazeboTwist
except ModuleNotFoundError:
    from gz.msgs10.twist_pb2 import Twist as GazeboTwist


EPISODE_FIELDS = (
    "episode",
    "global_environment_steps",
    "scenario_id",
    "category",
    "variant",
    "curriculum_level",
    "outcome",
    "steps",
    "return",
    "real_return",
    "elapsed_s",
    "initial_goal_distance_m",
    "final_goal_distance_m",
    "goal_progress_m",
    "mean_command_v_mps",
    "mean_abs_command_omega_radps",
    "mean_measured_v_mps",
    "mean_abs_measured_omega_radps",
    "replay_size",
    "critic_updates",
    "actor_updates",
    "goal_x",
    "goal_y",
    "world_spawn_x",
    "world_spawn_y",
    "initial_yaw",
    "dynamic",
    "obstacle_1_x",
    "obstacle_1_y",
    "obstacle_1_yaw",
    "obstacle_2_x",
    "obstacle_2_y",
    "obstacle_2_yaw",
    "obstacle_3_x",
    "obstacle_3_y",
    "obstacle_3_yaw",
    "terminal_confirmation_status",
    "obstacle_count",
    "obstacle_4_x",
    "obstacle_4_y",
    "obstacle_4_yaw",
    "obstacle_schedule_stage_at_start",
)

UPDATE_FIELDS = (
    "optimizer_replay_source",
    "global_environment_steps",
    "episode",
    "critic_update",
    "actor_update",
    "critic1_loss",
    "critic2_loss",
    "actor_loss",
    "actor_policy_loss",
    "actor_saturation_loss",
    "action_saturation_fraction",
    "target_q_mean",
    "q1_mean",
    "q2_mean",
)

TRAJECTORY_FIELDS = (
    "episode",
    "scenario_id",
    "category",
    "episode_step",
    "global_environment_steps",
    "x_m",
    "y_m",
    "yaw_rad",
    "goal_x",
    "goal_y",
    "goal_distance_m",
    "reward",
    "real_reward",
    "environment_reward",
    "progress_reward",
    "dynamic_reward",
    "terminal_reward",
    "time_penalty",
    "static_proximity_reward",
    "nearest_obstacle_distance_m",
    "laser_minimum_range_m", "laser_stamp_ns", "laser_status", "laser_valid", "laser_threshold_m", "distance_reward",
    "observation_source_stamp_ns", "configuration_hash", "reward_version",
    "goal_reward", "collision_reward", "terminated", "truncated",
    "reward_scale",
    "outcome",
    "command_v_mps",
    "command_omega_radps",
    "measured_v_mps",
    "measured_omega_radps",
    "admission_status_at_recording",
)


class TLD3Simulation09TrainingNode(TerminalRosHandshakeMixin, TLD3EpisodeManager):
    """End-to-end environment runner, online replay, TD3 optimizer, and metrics recorder."""

    def __init__(self) -> None:
        super().__init__(
            node_name="qbot_tld3_trainer",
            training_enabled=True,
            runtime_label="simulation-09",
        )

        # TD3 optimizer.
        self.declare_parameter("batch_size", 128)
        self.declare_parameter("warmup_transitions", 5000)
        self.declare_parameter("discount_factor", 0.9)
        self.declare_parameter("soft_update_tau", 0.005)
        self.declare_parameter("actor_learning_rate", 0.0003)
        self.declare_parameter("critic_learning_rate", 0.0003)
        self.declare_parameter("policy_delay", 2)
        self.declare_parameter("updates_per_environment_step", 1)
        self.declare_parameter("exploration_noise_std", 0.15)
        self.declare_parameter("target_policy_noise_std", 0.20)
        self.declare_parameter("target_noise_clip", 0.50)
        self.declare_parameter("gradient_clip_norm", 10.0)
        self.declare_parameter("actor_saturation_penalty", 0.02)
        self.declare_parameter("actor_saturation_margin", 0.05)
        self.declare_parameter("training_seed", 20260809)
        self.declare_parameter("device", "auto")
        # Transport limits are software retry/synchronization windows, not
        # changes to the physical goal threshold.
        self.declare_parameter("terminal_handshake_timeout_s", 5.0)
        self.declare_parameter("terminal_goal_max_skew_s", 0.2)
        self.declare_parameter("terminal_goal_pose_tolerance_m", 1.0e-8)
        self.declare_parameter("allow_legacy_pose_transfer", False)

        # Project-level training budget and reward correction.
        self.declare_parameter("maximum_environment_steps", 500000)
        self.declare_parameter("step_penalty", 0.0)
        self.declare_parameter("reward_scale", 1.0)
        self.declare_parameter("depth_near_range_m", 0.15)
        self.declare_parameter("depth_far_range_m", 6.00)
        self.declare_parameter("static_collision_distance_m", 0.15)
        self.declare_parameter("static_safe_distance_m", 0.85)
        self.declare_parameter("static_proximity_max_penalty", 0.0)
        self.declare_parameter("reward_scan_topic", "/qbot2e/reward_scan")
        self.declare_parameter("reward_scan_tolerance_s", 0.15)
        self._laser_buffer = LaserBuffer(float(self.get_parameter("reward_scan_tolerance_s").value))
        self._laser_subscription = self.create_subscription(LaserScan, str(self.get_parameter("reward_scan_topic").value), self._on_reward_scan, qos_profile_sensor_data)

        # Curriculum.
        self.declare_parameter("curriculum_enabled", False)
        self.declare_parameter("curriculum_level0_end_step", 5000)
        self.declare_parameter("curriculum_level1_end_step", 20000)
        self.declare_parameter("curriculum_level2_end_step", 50000)
        self.declare_parameter("curriculum_level3_end_step", 100000)

        # Persistence / metrics.
        self.declare_parameter("checkpoint_every_episodes", 10)
        self.declare_parameter(
            "checkpoint_path", "~/.ros/qbot2e_tld3/sim09_threshold_laser_v9/simulation_09_latest.pt"
        )
        self.declare_parameter(
            "training_replay_path", "~/.ros/qbot2e_tld3/sim09_threshold_laser_v9/simulation_09_replay.npz"
        )
        self.declare_parameter(
            "metrics_directory", "~/.ros/qbot2e_tld3/sim09_threshold_laser_v9"
        )
        self.declare_parameter("training_log_every_updates", 100)
        self.declare_parameter("action_log_every_steps", 100)
        self.declare_parameter("metrics_csv_every_updates", 10)
        self.declare_parameter("persist_training_state", True)
        self.declare_parameter("allow_checkpoint_overwrite_on_fresh_run", False)
        # Additive unified-dataset Level-A ledger. Disabled by default so an
        # existing training invocation retains its historical persistence mode.
        self.declare_parameter("unified_ledger_enabled", False)
        self.declare_parameter("unified_ledger_path", "")
        self.declare_parameter("approved_scenario_manifest", "")

        # Optional resume. Disabled by default so a new run is reproducible.
        self.declare_parameter("resume_training", False)
        self.declare_parameter("clear_metrics_on_fresh_run", False)
        self.declare_parameter(
            "resume_checkpoint_path", "~/.ros/qbot2e_tld3/sim09_threshold_laser_v9/simulation_09_latest.pt"
        )
        self.declare_parameter(
            "resume_replay_path", "~/.ros/qbot2e_tld3/sim09_threshold_laser_v9/simulation_09_replay.npz"
        )
        self.declare_parameter("resume_replay_mode", "fresh")
        self.declare_parameter("approved_pool_recovery_selection_path", "")
        self.declare_parameter("approved_pool_transfer_mode", False)

        # Frozen source-true data is mixed with live, approved-pool H9 windows.
        self.declare_parameter("frozen_c6_replay_enabled", False)
        self.declare_parameter("frozen_c6_exact_inclusion_path", "")
        self.declare_parameter("frozen_c6_simple_reward_path", "")
        self.declare_parameter("frozen_c6_project_root", "")
        self.declare_parameter("online_replay_fraction", 0.60)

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
            actor_saturation_penalty=float(
                self.get_parameter("actor_saturation_penalty").value
            ),
            actor_saturation_margin=float(
                self.get_parameter("actor_saturation_margin").value
            ),
            maximum_linear_speed_mps=self._v_max,
            maximum_angular_speed_radps=self._w_max,
        )
        cfg.validate()
        self._td3_config = cfg
        self._training_seed = int(self.get_parameter("training_seed").value)
        self._agent = TLD3Agent(
            cfg,
            device=str(self.get_parameter("device").value),
            seed=self._training_seed,
        )
        self._online_replay = OnlineSequenceReplayBuffer(
            cfg.replay_capacity,
            seed=self._training_seed,
        )
        self._frozen_c6_replay: Optional[FrozenC6H9Replay] = None
        self._frozen_c6_manager: Optional[TrainingManager] = None
        self._frozen_c6_sampler_config: Optional[dict[str, object]] = None
        self._frozen_c6_update_id = 0
        self._online_replay_fraction = float(self.get_parameter("online_replay_fraction").value)
        if not math.isfinite(self._online_replay_fraction) or not 0.0 <= self._online_replay_fraction <= 1.0:
            raise ValueError("online_replay_fraction must be between 0 and 1")
        if bool(self.get_parameter("frozen_c6_replay_enabled").value):
            index_text = str(self.get_parameter("frozen_c6_exact_inclusion_path").value).strip()
            reward_text = str(self.get_parameter("frozen_c6_simple_reward_path").value).strip()
            root_text = str(self.get_parameter("frozen_c6_project_root").value).strip()
            if not index_text:
                raise ValueError("frozen_c6_replay_enabled=true requires frozen_c6_exact_inclusion_path")
            if not reward_text:
                raise ValueError("frozen_c6_replay_enabled=true requires frozen_c6_simple_reward_path")
            project_root = (
                Path(root_text).expanduser()
                if root_text
                else resolve_project_root(__file__)
            )
            self._frozen_c6_replay = FrozenC6H9Replay.from_handoff(
                project_root=project_root,
                exact_inclusion_path=Path(index_text).expanduser(),
                derived_reward_path=Path(reward_text).expanduser(),
                history_length=cfg.history_length,
                reward_version=self._reward_config.reward_mode,
            )
            self._frozen_c6_manager = TrainingManager(
                self._agent,
                self._frozen_c6_replay.selector,
                self._frozen_c6_replay.materialize,
            )
            self._frozen_c6_sampler_config = self._frozen_c6_replay.sampler_config
        self._policy_rng = np.random.default_rng(self._training_seed)
        self._history: deque[np.ndarray] = deque(maxlen=cfg.history_length)
        self._history_source_stamps_ns: deque[int] = deque(maxlen=cfg.history_length)
        self._previous_observation_stamp_ns: Optional[int] = None

        self._maximum_environment_steps = int(
            self.get_parameter("maximum_environment_steps").value
        )
        self._step_penalty = float(self.get_parameter("step_penalty").value)
        self._reward_scale = float(self.get_parameter("reward_scale").value)
        self._depth_near_range = float(
            self.get_parameter("depth_near_range_m").value
        )
        self._depth_far_range = float(
            self.get_parameter("depth_far_range_m").value
        )
        self._static_collision_distance = float(
            self.get_parameter("static_collision_distance_m").value
        )
        self._static_safe_distance = float(
            self.get_parameter("static_safe_distance_m").value
        )
        self._static_proximity_max_penalty = float(
            self.get_parameter("static_proximity_max_penalty").value
        )

        if self._maximum_environment_steps < 0:
            raise ValueError("maximum_environment_steps must be >= 0")
        if self._step_penalty < 0.0:
            raise ValueError("step_penalty must be >= 0")
        if not math.isfinite(self._reward_scale) or self._reward_scale <= 0.0:
            raise ValueError("reward_scale must be finite and positive")
        if not 0.0 <= self._depth_near_range < self._depth_far_range:
            raise ValueError("require 0 <= depth_near_range_m < depth_far_range_m")
        # Validate the complete proximity configuration once at startup.
        static_proximity_reward(
            minimum_distance_m=self._static_safe_distance,
            collision_distance_m=self._static_collision_distance,
            safe_distance_m=self._static_safe_distance,
            maximum_penalty=self._static_proximity_max_penalty,
        )

        self._checkpoint_every = int(self.get_parameter("checkpoint_every_episodes").value)
        self._persist_training_state = bool(self.get_parameter("persist_training_state").value)
        self._checkpoint_path = str(self.get_parameter("checkpoint_path").value)
        self._training_replay_path = str(self.get_parameter("training_replay_path").value)
        checkpoint_target = Path(self._checkpoint_path).expanduser().resolve()
        resume_requested = bool(self.get_parameter("resume_training").value)
        allow_fresh_overwrite = bool(
            self.get_parameter("allow_checkpoint_overwrite_on_fresh_run").value
        )
        if (
            self._persist_training_state
            and not resume_requested
            and checkpoint_target.exists()
            and not allow_fresh_overwrite
        ):
            raise FileExistsError(
                "fresh Sim09 run refuses to overwrite existing checkpoint: "
                f"{checkpoint_target}; choose a new checkpoint_path or explicitly set "
                "allow_checkpoint_overwrite_on_fresh_run=true"
            )
        self._training_log_every = max(
            1, int(self.get_parameter("training_log_every_updates").value)
        )
        self._action_log_every = max(
            1, int(self.get_parameter("action_log_every_steps").value)
        )
        self._metrics_csv_every = max(
            1, int(self.get_parameter("metrics_csv_every_updates").value)
        )
        self._curriculum_enabled = bool(self.get_parameter("curriculum_enabled").value)
        from core.scenario_manager import ApprovedPoolSampler
        if self._curriculum_enabled and isinstance(self._scenario_sampler, ApprovedPoolSampler):
            raise ValueError("APPROVED_POOL_CURRICULUM_BLOCKED: no validated difficulty mapping. "
                             "Use curriculum_enabled=false only for an explicit unranked rotation test.")
        if (self._frozen_c6_replay is not None and self._online_replay_fraction > 0
                and not isinstance(self._scenario_sampler, ApprovedPoolSampler)):
            raise ValueError("mixed replay requires the approved scenario pool for live transition provenance")
        self._curriculum_boundaries = tuple(
            int(self.get_parameter(name).value)
            for name in (
                "curriculum_level0_end_step",
                "curriculum_level1_end_step",
                "curriculum_level2_end_step",
                "curriculum_level3_end_step",
            )
        )
        if any(value < 0 for value in self._curriculum_boundaries) or any(
            right < left
            for left, right in zip(
                self._curriculum_boundaries,
                self._curriculum_boundaries[1:],
            )
        ):
            raise ValueError("curriculum boundaries must be non-negative and ordered")

        metrics_dir = Path(str(self.get_parameter("metrics_directory").value)).expanduser().resolve()
        if not resume_requested and metrics_dir.exists() and any(metrics_dir.iterdir()):
            raise ValueError("fresh training requires an empty metrics directory; existing results are preserved")
        metrics_dir.mkdir(parents=True, exist_ok=True)
        self._episode_sink = CsvSink(metrics_dir / "episode_metrics.csv", EPISODE_FIELDS)
        self._update_sink = CsvSink(metrics_dir / "update_metrics.csv", UPDATE_FIELDS)
        # Reward semantics changed after the checkpoint. Preserve retired
        # trajectory columns for historical rows and append the new proximity
        # fields; new rows leave the retired columns empty.
        self._trajectory_sink = CsvSink(
            metrics_dir / "trajectory.csv",
            TRAJECTORY_FIELDS,
            preserve_unknown_fields=True,
        )
        self._metrics_dir = metrics_dir
        self._ledger: Optional[AppendOnlyLedger] = None
        self._replay_draw_ledger: Optional[AppendOnlyLedger] = None
        self._mixed_draw_ledger: Optional[AppendOnlyLedger] = None
        self._source_mix_sink: Optional[CsvSink] = None
        self._episode_selections: dict[int, dict[str, object]] = {}
        self._approved_scenario_bindings: dict[str, dict[str, str]] | None = None
        self._ledger_run_id = f"sim09-{uuid.uuid4()}"
        self._terminal_timeout_s = float(self.get_parameter("terminal_handshake_timeout_s").value)
        self._terminal_goal_max_skew_s = float(self.get_parameter("terminal_goal_max_skew_s").value)
        self._terminal_goal_pose_tolerance = float(self.get_parameter("terminal_goal_pose_tolerance_m").value)
        if (not math.isfinite(self._terminal_timeout_s) or self._terminal_timeout_s <= 0 or
                not math.isfinite(self._terminal_goal_max_skew_s) or self._terminal_goal_max_skew_s < 0 or
                not math.isfinite(self._terminal_goal_pose_tolerance) or self._terminal_goal_pose_tolerance < 0):
            raise ValueError("invalid terminal handshake timing or goal pose tolerance")
        self._terminal_client: Optional[TerminalTrainerClient] = None
        self._terminal_quarantine: Optional[EpisodeQuarantine] = None
        self._terminal_pending_outcome: Optional[str] = None
        self._terminal_goal_wait_deadline: Optional[float] = None
        self._terminal_inspection_saved = False
        self._terminal_failed = False
        self._pose_transfer_lineage = None
        self._terminal_audit = AppendOnlyLedger(metrics_dir / "terminal_handshakes.jsonl")
        terminal_qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
        self._terminal_publisher = self.create_publisher(
            String, "/qbot2e/terminal_authority/commands", terminal_qos)
        self._terminal_subscription = self.create_subscription(
            String, "/qbot2e/terminal_authority/events", self._on_terminal_authority_event, terminal_qos)
        self._terminal_timer = self.create_timer(
            0.1, self._terminal_handshake_tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        selection_path = metrics_dir / "scenario_selections.jsonl"
        if resume_requested and selection_path.exists():
            for line in selection_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                selection = json.loads(line)
                episode = int(selection["episode"])
                previous = self._episode_selections.get(episode)
                if previous is not None and previous != selection:
                    raise ValueError(f"ambiguous scenario provenance for episode {episode}")
                self._episode_selections[episode] = selection
        if self._frozen_c6_replay is not None:
            self._mixed_draw_ledger = AppendOnlyLedger(metrics_dir / "optimizer_draws.jsonl")
            self._source_mix_sink = CsvSink(metrics_dir / "source_mix.csv", (
                "critic_update", "batch_size", "expert_draws", "free_explore_draws",
                "online_training_draws", "target_online_draws", "online_eligible_windows", "warmup_fallback"))
        if bool(self.get_parameter("unified_ledger_enabled").value):
            manifest_text = str(self.get_parameter("approved_scenario_manifest").value).strip()
            if not manifest_text:
                raise ValueError(
                    "unified ledger requires approved_scenario_manifest; "
                    "Sim09 generated scenarios must be mapped to immutable S8 IDs first"
                )
            try:
                self._approved_scenario_bindings = load_source_scenario_bindings(
                    Path(manifest_text).expanduser()
                )
            except (OSError, ScenarioManifestBindingError) as exc:
                raise ValueError(f"invalid approved_scenario_manifest: {exc}") from exc
            if self._fixed_s8_runtime is not None:
                selected = require_binding(
                    self._approved_scenario_bindings,
                    self._fixed_s8_runtime.source_scenario_id,
                )
                if (
                    selected["scenario_instance_id"] != self._fixed_s8_runtime.scenario_instance_id
                    or selected["configuration_hash"] != self._fixed_s8_runtime.configuration_hash
                ):
                    raise ValueError(
                        "unified ledger manifest identity differs from selected fixed S8 world"
                    )
            configured_path = str(self.get_parameter("unified_ledger_path").value).strip()
            ledger_path = Path(configured_path).expanduser() if configured_path else metrics_dir / "unified_level_a.jsonl"
            self._ledger = AppendOnlyLedger(ledger_path)
            self._replay_draw_ledger = AppendOnlyLedger(metrics_dir / "replay_minibatch_draws.jsonl")

        self._total_environment_steps = 0
        self._training_started = False
        self._training_complete = False
        self._last_metrics: Optional[UpdateMetrics] = None
        self._episode_outcomes: dict[str, dict[str, int]] = {}
        self._actor_action_count = 0

        # Episode diagnostics.
        self._episode_initial_goal_distance: Optional[float] = None
        self._episode_final_goal_distance: Optional[float] = None
        self._episode_command_v: list[float] = []
        self._episode_command_abs_w: list[float] = []
        self._episode_measured_v: list[float] = []
        self._episode_measured_abs_w: list[float] = []
        self._episode_real_return = 0.0
        self._latest_command_v = 0.0
        self._latest_command_w = 0.0
        self._previous_action_provenance: Optional[dict[str, object]] = None
        # Monotonic instant immediately before the command that produced
        # ``_previous_action`` is published.  This is intentionally distinct
        # from the observation header clock used for sensor provenance.
        self._previous_action_control_tick_start_ns: Optional[int] = None
        self._previous_measured_v_mps: Optional[float] = None
        self._previous_measured_w_radps: Optional[float] = None

        if resume_requested:
            self._resume_training_state()
        self._write_run_manifest(resume_requested)
        self._write_terminal_contract()
        AppendOnlyLedger(metrics_dir / "pose_source_history.jsonl").append({
            "ledger_row_id": f"{self._ledger_run_id}:pose-source",
            "schema_version": "sim09-pose-source-provenance-1.0",
            "run_id": self._ledger_run_id,
            "live_observation_pose_source": "GAZEBO_WORLD" if self._use_gazebo_world_pose else "ODOMETRY",
            "checkpoint_transfer_lineage": self._pose_transfer_lineage,
            "historical_frozen_observations": "UNCHANGED",
            "observation_pose_sync_contract": "DEPTH_BRACKETED_GAZEBO_POSE_V1",
        })

        self._log(
            "info",
            "startup",
            "simulation-09",
            "ready",
            (
                f"device={self._agent.device}, control={self._control_rate:.1f}Hz, "
                f"H={cfg.history_length} (~{cfg.history_length / self._control_rate:.3f}s), "
                f"batch={cfg.batch_size}, warmup={cfg.warmup_transitions}, "
                f"replay_capacity={cfg.replay_capacity}, max_env_steps={self._maximum_environment_steps}, "
                f"reward={self._reward_config.reward_mode}(goal={self._reward_config.goal_reward:.1f}, "
                f"collision={self._reward_config.collision_reward:.1f}, progress={self._reward_config.progress_gain:.1f}), "
                f"reward_scale={self._reward_scale:.3f}, saturation_weight={cfg.actor_saturation_penalty:.4f}, "
                f"online_replay_fraction={self._online_replay_fraction:.3f}, "
                f"step_penalty={self._step_penalty:.4f}, metrics={self._metrics_dir}"
                f", unified_ledger={'enabled' if self._ledger is not None else 'disabled'}"
            ),
        )
        self._log(
            "info",
            "episode",
            "reset-gate",
            "strict",
            (
                "Episode activation still requires fresh post-reset odometry/observation and odom near the "
                "reset pose; stale pre-reset odometry is never accepted."
            ),
        )

    # ------------------------------------------------------------------
    # Curriculum
    # ------------------------------------------------------------------
    def _write_terminal_contract(self) -> None:
        """Persist the handshake contract without rewriting historical labels."""
        path = self._metrics_dir / "terminal_handshake_contract.json"
        contract = {
            "schema_version": "sim09-terminal-handshake-contract-1.0",
            "goal_threshold_m": self._goal_threshold,
            "goal_rule": "ROBOT_CENTER_TO_GOAL_CENTER",
            "live_observation_pose_source": "GAZEBO_WORLD" if self._use_gazebo_world_pose else "ODOMETRY",
            "goal_source": "GAZEBO_POSE_AND_SYNCHRONIZED_TRAINER_OBSERVATION",
            "goal_pose_tolerance_m": self._terminal_goal_pose_tolerance,
            "maximum_goal_timestamp_skew_s": self._terminal_goal_max_skew_s,
            "handshake_timeout_s": self._terminal_timeout_s,
            "authority_liveness": "FRESH_GAZEBO_POSE_HEARTBEAT_REQUIRED",
            "collision_and_timeout_evidence": "EXISTING_TRAINER_HANDLER",
            "terminal_precedence": "COLLISION>GOAL>TIMEOUT",
            "live_replay_admission": "CONFIRMED_EPISODES_ONLY",
            "historical_replay_handshake_status": "NOT_RETROACTIVELY_CERTIFIED",
        }
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != contract:
                raise ValueError("terminal handshake contract differs from existing run metadata")
        else:
            path.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _write_run_manifest(self, resume_requested: bool) -> None:
        def file_hash(value: str) -> str | None:
            return hashlib.sha256(Path(value).expanduser().read_bytes()).hexdigest() if value else None

        frozen_index = str(self.get_parameter("frozen_c6_exact_inclusion_path").value).strip()
        reward_labels = str(self.get_parameter("frozen_c6_simple_reward_path").value).strip()
        catalog = str(self.get_parameter("approved_pool_manifest").value).strip()
        materialization = str(self.get_parameter("approved_pool_materialization_index").value).strip()
        manifest = {
            "schema_version": "sim09-training-run-manifest-1.0",
            "reward_version": self._reward_config.reward_mode,
            "reward_goal": self._reward_config.goal_reward,
            "reward_collision": self._reward_config.collision_reward,
            "reward_progress_gain": self._reward_config.progress_gain,
            "laser_critical_distance_m": self._reward_config.laser_critical_distance_m,
            "laser_safe_distance_m": self._reward_config.laser_safe_distance_m,
            "laser_maximum_penalty": self._reward_config.laser_maximum_penalty,
            "goal_threshold_m": self._goal_threshold,
            "robot_radius_m": self._robot_radius,
            "world_half_extent_m": self._world_half_extent,
            "static_collision_distance_m": self._static_collision_distance,
            "observation_dimension": 22,
            "td3_config": asdict(self._td3_config),
            "training_seed": self._training_seed, "scenario_seed": self._scenario_seed,
            "scenario_manifest_sha256": file_hash(catalog),
            "scenario_materialization_index_sha256": file_hash(materialization),
            "approved_pool_transfer_mode": bool(
                self.get_parameter("approved_pool_transfer_mode").value
            ),
            "frozen_inclusion_sha256": file_hash(frozen_index),
            "derived_reward_sha256": file_hash(reward_labels),
            "online_replay_fraction": self._online_replay_fraction if self._frozen_c6_replay is not None else 1.0,
            "replay_mix_contract": "FIXED_ONLINE_FRACTION_V1" if self._frozen_c6_replay is not None else "ONLINE_SIM09",
            "draw_provenance_lookup": {
                "frozen": "exact_inclusion.jsonl and its source Level-A rows",
                "online": "scenario_selections.jsonl joined by episode ID",
            },
            # The run contract is immutable; the active schedule stage is
            # recorded per episode and must not change this resume identity.
            "curriculum_status": ("user-selected-obstacle-count-schedule"
                                  if getattr(self._scenario_sampler, "obstacle_schedule_enabled", False)
                                  else self._curriculum_stage()),
            "validation_policy": "CHECKPOINT_BOUND_HELDOUT_EVALUATION",
        }
        if getattr(self._scenario_sampler, "obstacle_schedule_enabled", False):
            manifest["obstacle_count_schedule"] = {
                "environment_transition_boundaries": [3000, 23000],
                "eligible_obstacle_counts": [[1], [1, 2], [1, 2, 3, 4]],
                "boundary_behavior": "TRUNCATE_EPISODE_WITH_BOOTSTRAP",
            }
        path = self._metrics_dir / "run_manifest.json"
        if resume_requested:
            if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("resume run manifest is missing or differs from the active training contract")
        else:
            if path.exists():
                raise ValueError("run manifest already exists; use a fresh metrics directory")
            path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _curriculum_level(self) -> int:
        if not self._curriculum_enabled:
            return self._scenario_sampler.maximum_curriculum_level
        for level, end_step in enumerate(self._curriculum_boundaries):
            if self._total_environment_steps < end_step:
                return level
        return len(self._curriculum_boundaries)

    def _curriculum_stage(self) -> str:
        from core.scenario_manager import ApprovedPoolSampler
        if isinstance(self._scenario_sampler, ApprovedPoolSampler):
            if self._scenario_sampler.obstacle_schedule_enabled:
                stage = self._scenario_sampler.obstacle_schedule_stage(self._total_environment_steps)
                return ("obstacle-count-1", "obstacle-count-1-2", "obstacle-count-1-2-3-4")[stage]
            return "unranked-approved-pool-promotion-blocked"
        level = self._curriculum_level()
        return f"level-{level}-inclusive"

    def _sample_training_scenario(self) -> ScenarioSpec:
        from core.scenario_manager import ApprovedPoolSampler
        if isinstance(self._scenario_sampler, ApprovedPoolSampler):
            if self._curriculum_enabled:
                raise ValueError("Approved pool has no validated difficulty mapping; promotion is blocked. "
                                 "Explicitly disable curriculum only for unranked pool rotation.")
            if self._scenario_sampler.obstacle_schedule_enabled:
                return self._scenario_sampler.sample_training(environment_steps=self._total_environment_steps)
            return self._scenario_sampler.sample_training()
        max_level = self._curriculum_level()
        scenario = self._scenario_sampler.sample_training(
            max_curriculum_level=max_level
        )
        self._log(
            "info",
            "curriculum",
            self._curriculum_stage(),
            "sampled",
            (
                f"environment_steps={self._total_environment_steps}, "
                f"category={scenario.category}, variant={scenario.variant}, "
                f"scenario_level={scenario.curriculum_level}, max_level={max_level}"
            ),
        )
        return scenario

    # ------------------------------------------------------------------
    # Episode lifecycle and diagnostics
    # ------------------------------------------------------------------
    def _terminal_fail(self, reason: str) -> None:
        if self._terminal_failed:
            return
        self._terminal_failed = True
        self._episode_active = False
        self._reset_pending = False
        self._next_episode_due = math.inf
        self._training_complete = True
        if self._terminal_client is not None:
            self._terminal_client.fail(reason)
        try:
            if rclpy.ok():
                self._publish_stop(f"terminal unverified: {reason}")
        except Exception:
            pass
        episode = self._current_episode
        transitions = () if episode is None else tuple(episode.transitions)
        client = self._terminal_client
        metadata = {
            "schema_version": "sim09-unverified-episode-1.0",
            "run_id": self._ledger_run_id,
            "episode_id": self._episode_id,
            "scenario_instance_id": None if client is None else client.arm.get("scenario_instance_id"),
            "source_scenario_id": None if episode is None else episode.scenario.scenario_id,
            "reason": reason,
            "candidate": None if client is None else client.candidate,
            "gazebo_goal_signal": None if client is None else client.goal_signal,
            "gazebo_goal_confirmation": None if client is None else client.goal_confirmation_evidence,
            "latest_gazebo_pose": None if client is None else client.latest_gazebo_pose,
            "trainer_terminal_goal_distance_m": self._episode_final_goal_distance,
            "transition_records_are_training_eligible": False,
        }
        try:
            path = save_unverified_episode(self._metrics_dir / "unverified_episodes",
                                           metadata=metadata, transitions=transitions)
            self._terminal_inspection_saved = True
            self._terminal_audit.append({
                "ledger_row_id": f"{self._ledger_run_id}:episode:{self._episode_id}:unverified",
                **metadata, "inspection_directory": str(path), "transition_count": len(transitions),
            })
            self._log("error", "terminal", "handshake", "unverified",
                      f"episode={self._episode_id}; reason={reason}; inspection={path}")
            if rclpy.ok():
                self._publish_episode_status(f"episode_unverified episode={self._episode_id} reason={reason}")
        except Exception as exc:
            self._log("error", "terminal", "inspection", "write-failed",
                      f"{type(exc).__name__}: {exc}; episode remains stopped in memory")

    def _admit_confirmed_episode(self) -> None:
        client, quarantine = self._terminal_client, self._terminal_quarantine
        if (client is None or quarantine is None or client.gate is None or
                client.admitted_outcome is None or self._terminal_pending_outcome is None):
            raise RuntimeError("confirmed terminal is missing episode state")
        expected = {"GOAL": "success", "COLLISION": "collision", "TIMEOUT": "timeout"}
        if expected[client.admitted_outcome] != self._terminal_pending_outcome:
            raise ValueError("confirmed terminal outcome differs from trainer outcome")
        transitions = quarantine.admit(client.gate)
        if not self._handler_pilot_is_noncollecting():
            for transition in transitions:
                self._online_replay.add(transition)
        self._terminal_audit.append({
            "ledger_row_id": f"{self._ledger_run_id}:episode:{self._episode_id}:confirmed",
            "schema_version": "sim09-terminal-handshake-1.0", "status": "CONFIRMED",
            "run_id": self._ledger_run_id, "episode_id": self._episode_id,
            "scenario_instance_id": client.arm["scenario_instance_id"],
            "candidate": client.candidate, "notice": asdict(client.gate.notice),
            "receipt": asdict(client.gate.receipt),
            "gazebo_goal_evidence": client.goal_confirmation_evidence,
            "replay_admitted": not self._handler_pilot_is_noncollecting(),
            "transition_count": len(transitions),
        })
        outcome = self._terminal_pending_outcome
        self._terminal_pending_outcome = None
        self._terminal_goal_wait_deadline = None
        self._finish_episode(outcome)
        self._terminal_client = None
        self._terminal_quarantine = None

    def _collision_reason_now(self) -> Optional[str]:
        # The moving-box contact was already matched to its source-stamped
        # Gazebo pose on receipt. Do not discard it using the original static
        # box location while waiting for terminal confirmation.
        buffer = getattr(self, "_training_dynamic_pose_buffer", None)
        reason = getattr(self, "_contact_collision_reason", None)
        if (buffer is not None and reason is not None and
                contact_matches_collision_geometry(reason, f"obstacle:{buffer.obstacle_name}")):
            return reason
        return super()._collision_reason_now()

    def _resolve_pending_dynamic_contact(self) -> bool:
        """Wait briefly for out-of-order Gazebo pose evidence while stopped."""
        pending = getattr(self, "_pending_dynamic_contact", None)
        if pending is None:
            return True
        if time.monotonic() > self._pending_dynamic_contact_deadline:
            self._terminal_fail("moving-box contact pose evidence timed out")
            return False
        stamp = int(pending.header.stamp.sec) * 1_000_000_000 + int(pending.header.stamp.nanosec)
        buffer = self._training_dynamic_pose_buffer
        if buffer is None or buffer.match(stamp) is None:
            return False
        self._pending_dynamic_contact = None
        super()._on_contact(pending)
        return True

    def _housekeeping_guarded(self) -> None:
        try:
            if not self._resolve_pending_dynamic_contact():
                return
            super()._housekeeping_guarded()
        except Exception as error:
            self._terminal_fail(f"dynamic contact resolution failure: {type(error).__name__}: {error}")

    def _on_gazebo_pose_info(self, message) -> None:
        super()._on_gazebo_pose_info(message)
        buffer = getattr(self, "_training_dynamic_pose_buffer", None)
        if buffer is not None:
            try:
                buffer.add(message)
            except Exception as error:
                self._terminal_fail(f"dynamic Gazebo pose failure: {type(error).__name__}: {error}")

    def _prepare_training_dynamic(self, minimum_stamp_ns: int) -> None:
        """Arm the same certified motion and pose buffer used by expert recording."""
        self._training_dynamic_pose_buffer = None
        self._pending_dynamic_contact = None
        self._pending_dynamic_contact_deadline = None
        self._training_dynamic_publisher = None
        self._training_dynamic_motion = None
        self._training_dynamic_started = False
        runtime = self._fixed_s8_runtime
        motion = None if runtime is None else runtime.dynamic_motion
        if motion is None:
            return
        if (motion.get("schema_version") != "expert-dynamic-box-motion-1.0"
                or motion.get("trigger") != "FIRST_ACCEPTED_EXPERT_TICK"
                or motion.get("motion_end") != "EPISODE_END"):
            raise ValueError("unsupported moving-box motion contract")
        name = motion.get("obstacle_id")
        obstacles = [o for o in runtime.spec.obstacles if o.name == name]
        if len(obstacles) != 1 or len(obstacles[0].footprint) != 1:
            raise ValueError("moving scene requires one matching box")
        box = obstacles[0].footprint[0]
        if any(abs(value) > 1e-12 for value in (box.x, box.y, box.yaw)):
            raise ValueError("moving scene requires centred box geometry")
        publisher = self._gz_transport_node.advertise(f"/model/{name}/cmd_vel", GazeboTwist)
        if not publisher.valid():
            raise RuntimeError("moving-box velocity publisher unavailable")
        buffer = DynamicPoseBuffer(robot_name=self._robot_entity_name, obstacle_name=name,
                                   robot_radius_m=self._robot_radius,
                                   box_size_x_m=box.size_x, box_size_y_m=box.size_y)
        buffer.reset(minimum_stamp_ns=minimum_stamp_ns)
        self._training_dynamic_motion = motion
        self._training_dynamic_publisher = publisher
        self._training_dynamic_pose_buffer = buffer

    def _start_training_dynamic(self) -> None:
        motion = getattr(self, "_training_dynamic_motion", None)
        if motion is not None and not self._training_dynamic_started:
            # Treat a failed publish as an uncertain command: terminal cleanup
            # must still try to send zero velocity.
            self._training_dynamic_started = True
            publish_dynamic_velocity(self._training_dynamic_publisher, GazeboTwist,
                                     motion["velocity_world_mps"])

    def _publish_stop(self, reason: str) -> None:
        super()._publish_stop(reason)
        if getattr(self, "_training_dynamic_started", False):
            publish_dynamic_velocity(self._training_dynamic_publisher, GazeboTwist, (0., 0., 0.))
            self._training_dynamic_started = False

    def _activate_episode(self) -> None:
        latest = self._latest_observation
        stamp = 0 if latest is None else (int(latest.header.stamp.sec) * 1000000000 + int(latest.header.stamp.nanosec))
        self._laser_buffer.reset(minimum_stamp_ns=stamp)
        self._prepare_training_dynamic(stamp)
        super()._activate_episode()
        if self._approved_pool_selection is not None:
            provenance = {**self._approved_pool_selection, "episode": self._episode_id,
                          "family": self._current_scenario.category,
                          "source_scenario_id": self._current_scenario.scenario_id,
                          "world_sha256": self._fixed_s8_runtime.world_sha256,
                          "curriculum_status": self._curriculum_stage()}
            previous = self._episode_selections.get(self._episode_id)
            if previous is not None and previous != provenance:
                raise ValueError(f"ambiguous scenario provenance for episode {self._episode_id}")
            self._episode_selections[self._episode_id] = provenance
            destination = Path(str(self.get_parameter("metrics_directory").value)).expanduser()
            with (destination / "scenario_selections.jsonl").open("a") as stream:
                stream.write(json.dumps(provenance, sort_keys=True) + "\n")
        self._history.clear()
        self._history_source_stamps_ns.clear()
        self._previous_observation_stamp_ns = None
        self._episode_initial_goal_distance = None
        self._episode_final_goal_distance = None
        self._episode_command_v.clear()
        self._episode_command_abs_w.clear()
        self._episode_measured_v.clear()
        self._episode_measured_abs_w.clear()
        self._episode_real_return = 0.0
        self._latest_command_v = 0.0
        self._latest_command_w = 0.0
        if self._fixed_s8_runtime is None or self._physical_scenario is None:
            raise RuntimeError("terminal confirmation requires a certified scenario and physical goal")
        self._terminal_quarantine = EpisodeQuarantine(self._episode_id)
        self._terminal_pending_outcome = None
        self._terminal_goal_wait_deadline = None
        self._terminal_inspection_saved = False
        arm = {
            "run_id": self._ledger_run_id, "arm_id": uuid.uuid4().hex,
            "episode_id": self._episode_id,
            "scenario_instance_id": self._fixed_s8_runtime.scenario_instance_id,
            "robot_entity": self._robot_entity_name, "goal_entity": self._goal_marker_entity,
            "goal_x": float(self._physical_scenario.goal_x),
            "goal_y": float(self._physical_scenario.goal_y),
            "goal_threshold_m": self._goal_threshold,
            "goal_pose_tolerance_m": self._terminal_goal_pose_tolerance,
            "max_goal_skew_ns": int(self._terminal_goal_max_skew_s * 1_000_000_000),
            "handshake_timeout_s": self._terminal_timeout_s,
        }
        self._terminal_client = TerminalTrainerClient(arm, now=time.monotonic())
        self._send_terminal_command(self._terminal_client.outgoing(now=time.monotonic()))

    def _finish_episode(self, outcome: str) -> None:
        assert self._current_episode is not None
        scenario = self._current_episode.scenario
        self._publish_stop(f"episode terminal: {outcome}")
        self._episode_active = False
        self._current_episode.outcome = outcome
        length = self._current_episode.length
        total_reward = sum(t.reward for t in self._current_episode.transitions)
        real_return = self._episode_real_return
        category = scenario.category
        row = self._episode_outcomes.setdefault(
            category, {"episodes": 0, "success": 0, "collision": 0, "timeout": 0}
        )
        row["episodes"] += 1
        if outcome in row:
            row[outcome] += 1

        initial_distance = float(self._episode_initial_goal_distance or 0.0)
        final_distance = float(self._episode_final_goal_distance or initial_distance)
        elapsed = max(0.0, time.monotonic() - self._episode_started_at)
        obstacles = {obstacle.name: obstacle for obstacle in scenario.obstacles}

        metric_row = {
            "episode": self._current_episode.episode_id,
            "global_environment_steps": self._total_environment_steps,
            "scenario_id": scenario.scenario_id,
            "category": category,
            "variant": scenario.variant,
            "curriculum_level": scenario.curriculum_level,
            "outcome": outcome,
            "steps": length,
            "return": f"{total_reward:.8f}",
            "real_return": f"{real_return:.8f}",
            "elapsed_s": f"{elapsed:.6f}",
            "initial_goal_distance_m": f"{initial_distance:.6f}",
            "final_goal_distance_m": f"{final_distance:.6f}",
            "goal_progress_m": f"{initial_distance - final_distance:.6f}",
            "mean_command_v_mps": f"{safe_mean(self._episode_command_v):.6f}",
            "mean_abs_command_omega_radps": f"{safe_mean(self._episode_command_abs_w):.6f}",
            "mean_measured_v_mps": f"{safe_mean(self._episode_measured_v):.6f}",
            "mean_abs_measured_omega_radps": f"{safe_mean(self._episode_measured_abs_w):.6f}",
            "replay_size": len(self._online_replay),
            "critic_updates": self._agent.critic_updates,
            "actor_updates": self._agent.actor_updates,
            "goal_x": f"{scenario.goal_x:.6f}",
            "goal_y": f"{scenario.goal_y:.6f}",
            "world_spawn_x": f"{self._spawn_x:.6f}",
            "world_spawn_y": f"{self._spawn_y:.6f}",
            "initial_yaw": f"{scenario.initial_yaw:.9f}",
            "dynamic": int(scenario.dynamic is not None or bool(
                getattr(self._fixed_s8_runtime, "dynamic_motion", None))),
            "terminal_confirmation_status": "CONFIRMED",
            "obstacle_count": len(scenario.obstacles),
            "obstacle_schedule_stage_at_start": self._episode_selections.get(
                self._current_episode.episode_id, {}).get("curriculum_status", ""),
        }
        ordered_obstacles = list(scenario.obstacles)
        for index, name in enumerate(("obstacle_1", "obstacle_2", "obstacle_3", "obstacle_4")):
            obstacle = ordered_obstacles[index] if index < len(ordered_obstacles) else None
            metric_row[f"{name}_x"] = "" if obstacle is None else f"{obstacle.x:.6f}"
            metric_row[f"{name}_y"] = "" if obstacle is None else f"{obstacle.y:.6f}"
            metric_row[f"{name}_yaw"] = "" if obstacle is None else f"{obstacle.yaw:.9f}"
        self._episode_sink.write(metric_row)

        self._log(
            "info",
            "episode",
            "lifecycle",
            "finished",
            (
                f"episode={self._current_episode.episode_id}, category={category}, outcome={outcome}, "
                f"steps={length}, return={total_reward:.3f}, real_return={real_return:.3f}, "
                f"global_steps={self._total_environment_steps}, "
                f"replay={len(self._online_replay)}, critic_updates={self._agent.critic_updates}, "
                f"actor_updates={self._agent.actor_updates}, goal_progress={initial_distance-final_distance:.3f}m"
            ),
        )
        self._emit_episode_feedback(outcome)
        self._log_training_coverage()

        if self._checkpoint_every > 0 and self._episode_id % self._checkpoint_every == 0:
            self._save_training_state()

        reached_step_budget = (
            self._maximum_environment_steps > 0
            and self._total_environment_steps >= self._maximum_environment_steps
        )
        reached_episode_budget = self._maximum_episodes > 0 and self._episode_id >= self._maximum_episodes
        if reached_step_budget or reached_episode_budget:
            self._training_complete = True
            # Reuse the parent's maximum-episode gate to prevent another reset.
            self._maximum_episodes = self._episode_id
            self._save_training_state()
            reason = "environment-step budget" if reached_step_budget else "episode budget"
            self._log(
                "info",
                "training",
                "budget",
                "complete",
                (
                    f"reason={reason}; episode={self._episode_id}, "
                    f"environment_steps={self._total_environment_steps}. Robot remains stopped; "
                    "press Ctrl+C after recording the final log/plots."
                ),
            )

        self._current_episode = None
        self._current_scenario = None
        self._physical_scenario = None
        self._history.clear()
        self._next_episode_due = time.monotonic() + self._inter_episode_delay

    def _handler_pilot_is_noncollecting(self) -> bool:
        """PILOT proves wiring only; it must never feed TD3 or collection artifacts."""
        return (
            self._handler_reset_authority is not None
            and self._handler_scenario_purpose == "PILOT"
        )

    # ------------------------------------------------------------------
    # Observation -> transition -> replay -> optimization -> action
    # ------------------------------------------------------------------
    def _on_reward_scan(self, message: LaserScan) -> None:
        self._laser_buffer.add(message)

    def _on_observation_guarded(self, message: QbotObservation) -> None:
        try:
            self._on_observation(message)
        except Exception as error:
            self._log_exception("observation-callback", error)
            self._terminal_fail(f"observation failure: {type(error).__name__}: {error}")

    def _on_observation(self, message: QbotObservation) -> None:
        now = time.monotonic()
        source_stamp_ns = int(message.header.stamp.sec) * 1_000_000_000 + int(message.header.stamp.nanosec)
        vector = np.asarray(message.vector, dtype=np.float32)
        if vector.shape != (22,) or not np.isfinite(vector).all():
            raise ValueError(f"invalid observation vector shape={vector.shape}")

        self._latest_observation = message
        self._latest_observation_receipt = now
        # Preserve the base Episode Handler readiness side effect even though
        # Sim09 owns the transition/reward portion of this callback.
        self._record_handler_observation(message, now)
        if not self._episode_active or self._current_episode is None:
            return
        if getattr(self, "_pending_dynamic_contact", None) is not None:
            if not self._resolve_pending_dynamic_contact():
                return

        if self._previous_observation_stamp_ns is not None and source_stamp_ns < self._previous_observation_stamp_ns:
            self._laser_buffer.reset()
            self._terminal_fail("observation clock moved backwards during an episode")
            return
        laser = self._laser_buffer.match(source_stamp_ns) if self._reward_config.reward_mode in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"} else None
        if self._reward_config.reward_mode in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"} and laser is None:
            # Never advance a transition on stale evidence. If an action is
            # already in flight, stop and quarantine it rather than mislabel it.
            if self._previous_action is not None:
                evidence = self._laser_buffer.diagnostic(source_stamp_ns)
                evidence["previous_observation_stamp_ns"] = self._previous_observation_stamp_ns
                self._terminal_fail("missing or stale reward laser scan: " + json.dumps(evidence, sort_keys=True))
            return
        current_goal_distance = float(message.goal_distance_m)
        if not math.isfinite(current_goal_distance):
            raise ValueError("goal distance is non-finite")

        client = self._terminal_client
        if client is None or client.state != "ACTIVE":
            return
        dynamic_buffer = getattr(self, "_training_dynamic_pose_buffer", None)
        if dynamic_buffer is not None and dynamic_buffer.match(source_stamp_ns) is None:
            # Independent transports may arrive in either order. Never execute
            # a new action or admit a transition without matching pose evidence.
            if self._previous_action is not None:
                self._terminal_fail("missing synchronized moving-box pose")
            return
        if getattr(self, "_use_gazebo_world_pose", False) and self._episode_local_pose() is None:
            raise ValueError("fresh Gazebo robot pose is unavailable for the active episode")
        if self._terminal_goal_wait_deadline is not None and client.goal_signal is not None:
            goal_stamp = int(client.goal_signal["source_stamp_ns"])
            max_skew_ns = int(self._terminal_goal_max_skew_s * 1_000_000_000)
            if (abs(source_stamp_ns - goal_stamp) > max_skew_ns and
                    self._collision_reason_now() is None):
                # Stay stopped until renewed pose evidence matches a camera
                # frame, or the original fixed handshake deadline expires.
                return
            if current_goal_distance > self._goal_threshold and self._collision_reason_now() is None:
                if source_stamp_ns == goal_stamp:
                    self._terminal_fail("Gazebo goal and trainer goal distance disagree")
                return
            if self._previous_state is None or self._previous_action is None:
                self._terminal_fail("Gazebo goal observed before an action transition")
                return

        if self._previous_state is None or self._previous_action is None:
            self._history.clear()
            self._history.append(vector.copy())
            self._history_source_stamps_ns.clear()
            self._history_source_stamps_ns.append(source_stamp_ns)
            self._previous_state = vector.copy()
            self._previous_observation_stamp_ns = source_stamp_ns
            self._previous_goal_distance = current_goal_distance
            self._previous_dynamic_distance = self._current_dynamic_distance()
            self._previous_measured_v_mps = float(message.linear_velocity_mps)
            self._previous_measured_w_radps = float(message.angular_velocity_radps)
            self._episode_initial_goal_distance = current_goal_distance
            self._episode_final_goal_distance = current_goal_distance
            self._previous_action = self._choose_training_action(message)
            return

        assert self._previous_goal_distance is not None
        step_index = len(self._current_episode.transitions)
        collision_reason = (self._contact_collision_reason
                            if self._reward_config.reward_mode in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"}
                            else self._collision_reason_now())
        collision = collision_reason is not None
        self._last_collision_reason = collision_reason
        # End an episode exactly at a schedule boundary.  This is a truncation,
        # so the TD3 bootstrap mask stays nonterminal unless goal/contact also
        # occurred; the following episode draws from the next allowed pool.
        schedule_boundary = (getattr(getattr(self, "_scenario_sampler", None), "obstacle_schedule_enabled", False)
                             and self._scenario_sampler.schedule_boundary_after_next_transition(
                                 self._total_environment_steps))
        episode_step_limit = (step_index + 1) >= self._max_steps or schedule_boundary
        environment_step_limit = (
            self._maximum_environment_steps > 0
            and (self._total_environment_steps + 1) >= self._maximum_environment_steps
        )
        current_dynamic_distance = self._current_dynamic_distance()
        evaluation = evaluate_sim09_step(
            previous_goal_distance_m=self._previous_goal_distance,
            current_goal_distance_m=current_goal_distance, collision=collision,
            goal_threshold_m=self._goal_threshold,
            episode_step_limit=episode_step_limit, environment_step_limit=environment_step_limit,
            reward_config=self._reward_config,
            previous_dynamic_distance_m=self._previous_dynamic_distance,
            current_dynamic_distance_m=current_dynamic_distance,
            step_penalty=self._step_penalty, reward_scale=self._reward_scale,
            nearest_depth_normalized=float(min(message.depth_sectors)),
            depth_near_range_m=self._depth_near_range, depth_far_range_m=self._depth_far_range,
            static_collision_distance_m=self._static_collision_distance,
            static_safe_distance_m=self._static_safe_distance,
            static_proximity_max_penalty=self._static_proximity_max_penalty,
            nearest_laser_distance_m=laser.minimum_range_m if laser else None,
            laser_stamp_ns=laser.stamp_ns if laser else 0,
            laser_status=laser.status if laser else "invalid",
        )
        success, timeout, episode_done, outcome = (
            evaluation.success, evaluation.timeout, evaluation.done, evaluation.outcome
        )
        time_cost, proximity_reward = evaluation.time_penalty, evaluation.static_proximity_reward
        real_reward, total_reward = evaluation.real_reward, evaluation.training_reward
        nearest_obstacle_distance = evaluation.nearest_obstacle_distance_m

        transition = Transition(
            state=self._previous_state.copy(),
            action=self._previous_action.copy(),
            reward=total_reward,
            next_state=vector.copy(),
            done=evaluation.bootstrap_terminal,
            outcome=outcome,
            episode_id=self._current_episode.episode_id,
            scenario_id=self._current_episode.scenario.scenario_id,
            scenario_category=self._current_episode.scenario.category,
            step_index=step_index,
        )
        transition.validate()
        if self._terminal_quarantine is None:
            raise RuntimeError("episode has no terminal quarantine")
        self._terminal_quarantine.stage(transition)
        self._current_episode.transitions.append(transition)
        replay_eligible = not self._handler_pilot_is_noncollecting()
        self._total_environment_steps += 1
        self._episode_real_return += real_reward
        self._episode_final_goal_distance = current_goal_distance
        self._episode_measured_v.append(float(message.linear_velocity_mps))
        self._episode_measured_abs_w.append(abs(float(message.angular_velocity_radps)))
        if replay_eligible:
            self._write_trajectory_row(
                message=message,
                transition=transition,
                training_reward=total_reward,
                real_reward=real_reward,
                environment_reward=evaluation.environment_reward,
                progress_reward=evaluation.progress_reward,
                dynamic_reward=evaluation.dynamic_reward,
                terminal_reward=evaluation.terminal_reward,
                time_penalty=time_cost,
                static_proximity=proximity_reward,
                nearest_obstacle_distance=nearest_obstacle_distance,
                evaluation=evaluation,
            )
            self._append_unified_ledger_row(
                transition=transition,
                message=message,
                training_reward=total_reward,
                real_reward=real_reward,
                environment_reward=evaluation.environment_reward,
                control_tick_start_ns=self._previous_action_control_tick_start_ns,
                control_tick_end_ns=time.monotonic_ns(),
                observation_t_source_stamp_ns=self._previous_observation_stamp_ns,
                observation_tp1_source_stamp_ns=source_stamp_ns,
                evaluation=evaluation,
            )

        # Near the goal, log every transition so visual contact can be checked
        # against the actual center-to-center odometry distance used by the
        # success test.  Away from the goal, keep the original sparse logging.
        near_goal_diagnostic = current_goal_distance <= max(0.35, self._goal_threshold + 0.10)
        if (
            step_index == 0
            or (step_index + 1) % 25 == 0
            or episode_done
            or (near_goal_diagnostic and (step_index + 1) % 5 == 0)
        ):
            self._log(
                "info",
                "replay",
                "transition",
                "quarantined",
                (
                    f"episode={transition.episode_id}, step={step_index + 1}, "
                    f"global_step={self._total_environment_steps}, category={transition.scenario_category}, "
                    f"goal_d={current_goal_distance:.3f}m, reward={total_reward:.3f}, "
                    f"real={real_reward:.3f} "
                    f"(progress={evaluation.progress_reward:.3f}, dynamic={evaluation.dynamic_reward:.3f}, "
                    f"time=-{time_cost:.3f}, proximity={proximity_reward:.3f}, "
                    f"nearest_obstacle={nearest_obstacle_distance:.3f}m"
                    + f"), replay={len(self._online_replay)}, bootstrap_terminal={evaluation.bootstrap_terminal}, outcome={outcome}"
                    + (
                        f", collision_reason={collision_reason}"
                        if collision_reason is not None
                        else ""
                    )
                    + (
                        ", timeout_reason=environment_step_budget"
                        if timeout and environment_step_limit
                        else ", timeout_reason=obstacle_schedule_boundary"
                        if timeout and schedule_boundary
                        else ", timeout_reason=episode_step_limit"
                        if timeout
                        else ""
                    )
                ),
            )

        if replay_eligible:
            self._train_after_environment_step()
        else:
            self._log(
                "info", "replay", "transition", "pilot-not-stored",
                f"episode={transition.episode_id}, step={step_index + 1}; PILOT is replay-ineligible",
            )

        if episode_done:
            self._publish_stop(f"episode terminal candidate: {outcome}; awaiting confirmation")
            self._episode_active = False
            self._next_episode_due = math.inf
            self._terminal_pending_outcome = outcome
            self._terminal_goal_wait_deadline = None
            terminal_type = {"success": "GOAL", "collision": "COLLISION", "timeout": "TIMEOUT"}[outcome]
            evidence_ref = (
                f"handler-collision:{collision_reason}" if collision else
                f"trainer-observation:{source_stamp_ns}" if success else
                f"trainer-step-limit:{step_index + 1}"
            )
            client.begin_terminal(event_id=uuid.uuid4().hex, outcome=terminal_type,
                                  evidence_ref=evidence_ref, observation_stamp_ns=source_stamp_ns,
                                  now=time.monotonic())
            self._send_terminal_command(client.outgoing(now=time.monotonic()))
            return

        self._history.append(vector.copy())
        self._history_source_stamps_ns.append(source_stamp_ns)
        self._previous_state = vector.copy()
        self._previous_observation_stamp_ns = source_stamp_ns
        self._previous_goal_distance = current_goal_distance
        self._previous_dynamic_distance = current_dynamic_distance
        self._previous_measured_v_mps = float(message.linear_velocity_mps)
        self._previous_measured_w_radps = float(message.angular_velocity_radps)
        self._previous_action = self._choose_training_action(message)

    def _write_trajectory_row(
        self,
        *,
        message: QbotObservation,
        transition: Transition,
        training_reward: float,
        real_reward: float,
        environment_reward: float,
        progress_reward: float,
        dynamic_reward: float,
        terminal_reward: float,
        time_penalty: float,
        static_proximity: float,
        nearest_obstacle_distance: float,
        evaluation,
    ) -> None:
        scenario = self._current_episode.scenario if self._current_episode is not None else None
        if scenario is None:
            return
        local_pose = self._episode_local_pose()
        local_x = None if local_pose is None else local_pose[0]
        local_y = None if local_pose is None else local_pose[1]
        local_yaw = None if local_pose is None else local_pose[2]
        self._trajectory_sink.write(
            {
                "episode": transition.episode_id,
                "scenario_id": transition.scenario_id,
                "category": transition.scenario_category,
                "episode_step": transition.step_index + 1,
                "global_environment_steps": self._total_environment_steps,
                "x_m": "" if local_x is None else f"{local_x:.6f}",
                "y_m": "" if local_y is None else f"{local_y:.6f}",
                "yaw_rad": "" if local_yaw is None else f"{local_yaw:.9f}",
                "goal_x": f"{scenario.goal_x:.6f}",
                "goal_y": f"{scenario.goal_y:.6f}",
                "goal_distance_m": f"{message.goal_distance_m:.6f}",
                "reward": f"{training_reward:.8f}",
                "real_reward": f"{real_reward:.8f}",
                "environment_reward": f"{environment_reward:.8f}",
                "progress_reward": f"{progress_reward:.8f}",
                "dynamic_reward": f"{dynamic_reward:.8f}",
                "terminal_reward": f"{terminal_reward:.8f}",
                "time_penalty": f"{time_penalty:.8f}",
                "static_proximity_reward": f"{static_proximity:.8f}",
                "nearest_obstacle_distance_m": f"{nearest_obstacle_distance:.8f}",
                "laser_minimum_range_m": evaluation.nearest_obstacle_distance_m,
                "laser_stamp_ns": evaluation.laser_stamp_ns,
                "laser_valid": evaluation.laser_status in ("hit", "no_hit"),
                "laser_threshold_m": self._reward_config.laser_critical_distance_m,
                "distance_reward": evaluation.static_proximity_reward,
                "observation_source_stamp_ns": int(message.header.stamp.sec) * 1000000000 + int(message.header.stamp.nanosec),
                "configuration_hash": getattr(self._fixed_s8_runtime, "configuration_hash", ""),
                "laser_status": evaluation.laser_status,
                "reward_version": evaluation.reward_version,
                "goal_reward": evaluation.goal_reward,
                "collision_reward": evaluation.collision_reward,
                "terminated": evaluation.bootstrap_terminal,
                "truncated": evaluation.timeout,
                "reward_scale": f"{self._reward_scale:.8f}",
                "outcome": transition.outcome,
                "command_v_mps": f"{self._latest_command_v:.6f}",
                "command_omega_radps": f"{self._latest_command_w:.6f}",
                "measured_v_mps": f"{message.linear_velocity_mps:.6f}",
                "measured_omega_radps": f"{message.angular_velocity_radps:.6f}",
                "admission_status_at_recording": "QUARANTINED_PENDING_TERMINAL",
            }
        )

    def _append_unified_ledger_row(
        self,
        *,
        transition: Transition,
        message: QbotObservation,
        training_reward: float,
        real_reward: float,
        environment_reward: float,
        control_tick_start_ns: Optional[int],
        control_tick_end_ns: int,
        observation_t_source_stamp_ns: Optional[int],
        observation_tp1_source_stamp_ns: int,
        evaluation,
    ) -> None:
        """Persist an additive Level-A source row without changing replay.

        Raw depth, source-time headers, actor pre-noise proposals and historical
        slot references are not available in this callback.  They are recorded
        explicitly as unavailable rather than inferred from sectors or commands.
        """
        if self._ledger is None:
            return
        if self._approved_scenario_bindings is None:
            raise RuntimeError("unified ledger callback reached without approved scenario bindings")
        try:
            approved_identity = require_binding(
                self._approved_scenario_bindings, transition.scenario_id
            )
        except ScenarioManifestBindingError as exc:
            raise RuntimeError(str(exc)) from exc
        scenario = self._current_episode.scenario if self._current_episode is not None else None
        if scenario is None:
            return
        dt_ns = None if observation_t_source_stamp_ns is None else observation_tp1_source_stamp_ns - observation_t_source_stamp_ns
        dt_s = None if dt_ns is None or dt_ns <= 0 else dt_ns / 1_000_000_000.0
        linear_acceleration = None if dt_s is None or self._previous_measured_v_mps is None else (float(message.linear_velocity_mps) - self._previous_measured_v_mps) / dt_s
        angular_acceleration = None if dt_s is None or self._previous_measured_w_radps is None else (float(message.angular_velocity_radps) - self._previous_measured_w_radps) / dt_s
        row = {
            "schema_version": "unified-level-a-1.0",
            "ledger_row_id": f"{self._ledger_run_id}:{transition.episode_id}:{transition.step_index}",
            "run_id": self._ledger_run_id,
            "episode_id": int(transition.episode_id),
            "scenario_source_id": transition.scenario_id,
            "scenario_family_id": transition.scenario_category,
            "scenario_category": transition.scenario_category,
            "scenario_instance_id": approved_identity["scenario_instance_id"],
            "configuration_hash": approved_identity["configuration_hash"],
            "scenario_catalog_hash": (
                None if self._approved_pool_selection is None
                else self._approved_pool_selection["catalog_hash"]
            ),
            "scenario_partition": (
                None if self._approved_pool_selection is None
                else self._approved_pool_selection["partition"]
            ),
            "scenario_selection_seed": (
                None if self._approved_pool_selection is None
                else self._approved_pool_selection["selection_seed"]
            ),
            "step_id": int(transition.step_index),
            "collection_phase": "AUTONOMOUS_EXPLORATION",
            "command_source": "SIM09_TD3_TRAINER",
            "control_mode": "SIM09_TRAINER",
            "clock_id": "MONOTONIC_RECEIPT_NS",
            "control_tick_clock_domain": "MONOTONIC_RECEIPT_NS",
            "control_tick_start_ns": control_tick_start_ns,
            "control_tick_end_ns": int(control_tick_end_ns),
            "observation_t": transition.state.tolist(),
            "observation_tp1": transition.next_state.tolist(),
            "normalized_action_executed": transition.action.tolist(),
            "command_v_mps": float(self._latest_command_v),
            "command_omega_radps": float(self._latest_command_w),
            "measured_v_mps": float(message.linear_velocity_mps),
            "measured_omega_radps": float(message.angular_velocity_radps),
            "measured_linear_acceleration_mps2": linear_acceleration,
            "measured_angular_acceleration_radps2": angular_acceleration,
            "measured_acceleration_status": "DERIVED_FROM_CONSECUTIVE_SOURCE_TIMESTAMPS" if dt_s is not None else "UNAVAILABLE_NONPOSITIVE_OR_MISSING_SOURCE_DT",
            "reward_total": float(training_reward),
            "reward_real": float(real_reward),
            "reward_environment": float(environment_reward),
            "reward_components": {
                "training_total": float(training_reward),
                "real_total": float(real_reward),
                "environment_total": float(environment_reward),
                "goal": evaluation.goal_reward,
                "collision": evaluation.collision_reward,
                "distance": evaluation.static_proximity_reward,
                "progress": evaluation.progress_reward,
                "laser_minimum_range_m": evaluation.nearest_obstacle_distance_m,
                "laser_stamp_ns": evaluation.laser_stamp_ns,
                "laser_status": evaluation.laser_status,
                "laser_threshold_m": self._reward_config.laser_critical_distance_m,
                "reward_version": evaluation.reward_version,
            },
            "terminated": transition.outcome in {"success", "collision"},
            "truncated": transition.outcome == "timeout",
            "terminal_reason": (
                "GOAL" if transition.outcome == "success" else
                "COLLISION" if transition.outcome == "collision" else
                "TIMEOUT" if transition.outcome == "timeout" else
                "OTHER" if transition.done else "NONE"
            ),
            "actor_output_status": self._previous_action_provenance["status"] if self._previous_action_provenance else "ACTOR_NOT_AVAILABLE",
            "actor_pre_noise_proposal": None if self._previous_action_provenance is None else self._previous_action_provenance["proposal"],
            "actor_exploration_noise": None if self._previous_action_provenance is None else self._previous_action_provenance["noise"],
            "actor_missing_reason": None if self._previous_action_provenance and self._previous_action_provenance["status"] == "LIVE_ACTOR_PRE_NOISE" else "OTHER_WARMUP_RANDOM_POLICY",
            "keyboard_pressed": False,
            "key_event_id": None,
            "action_interrupted": False,
            "keyboard_evidence_status": "NOT_APPLICABLE_AUTONOMOUS",
            "checkpoint_reference": self._checkpoint_path,
            "raw_depth_frame_id": None,
            "raw_depth_status": "NOT_RECORDED_BY_SIM09_CALLBACK",
            "observation_t_source_stamp_ns": observation_t_source_stamp_ns,
            "observation_tp1_source_stamp_ns": observation_tp1_source_stamp_ns,
            "history_source_observation_stamps_ns": list(self._history_source_stamps_ns),
            "history_status": "SOURCE_TIMESTAMPS_ONLY_RAW_FRAME_REFS_UNAVAILABLE",
            "source_time_status": "OBSERVATION_HEADER_DEPTH_SOURCE_TIME",
            "episode_terminal_confirmation_status": "PENDING_SEE_TERMINAL_HANDSHAKE_LEDGER",
        }
        self._ledger.append(row)

    def _train_after_environment_step(self) -> None:
        cfg = self._td3_config
        if self._frozen_c6_manager is not None:
            if not self._training_started:
                self._training_started = True
                assert self._frozen_c6_replay is not None
                self._log(
                    "info", "training", "optimizer", "enabled",
                    (
                        f"frozen_c6_h9={len(self._frozen_c6_replay._entries)}, "
                        f"excluded_pre_h9={self._frozen_c6_replay.h9_exclusions}; "
                        f"target_online_share={self._online_replay_fraction:.3f}; "
                        "saved data fills unavailable live H9 windows during warm-up"
                    ),
                )
            for _ in range(cfg.updates_per_environment_step):
                self._frozen_c6_update_id += 1
                assert self._frozen_c6_replay is not None
                result = sample_fixed_mix(
                    frozen=self._frozen_c6_replay, online=self._online_replay,
                    batch_size=cfg.batch_size, history_length=cfg.history_length,
                    online_fraction=self._online_replay_fraction,
                    update_index=self._frozen_c6_update_id, seed=self._training_seed,
                    experiment_id=self._ledger_run_id,
                )
                draws = self._validate_mixed_draws(result.draws)
                metrics = self._agent.update(result.batch)
                self._last_metrics = metrics
                assert self._mixed_draw_ledger is not None and self._source_mix_sink is not None
                self._mixed_draw_ledger.append({
                    "schema_version": "sim09-mixed-replay-draws-1.0",
                    "ledger_row_id": f"{self._ledger_run_id}:critic:{metrics.critic_update}",
                    "run_id": self._ledger_run_id, "critic_update": metrics.critic_update,
                    "global_environment_steps": self._total_environment_steps,
                    "history_length": cfg.history_length,
                    "target_online_fraction": self._online_replay_fraction,
                    "target_online_draws": result.target_online_count,
                    "online_eligible_windows": result.online_eligible_count,
                    "warmup_fallback": result.online_count < result.target_online_count,
                    # The ordered arrays retain every draw identity and its
                    # source/scene. Immutable Level-A rows and the episode
                    # selection file carry the remaining provenance without
                    # repeating long hashes and paths for every minibatch.
                    "draw_final_transition_ids": [draw["transition_id"] for draw in draws],
                    "draw_sources": [draw["replay_source"] for draw in draws],
                    "draw_scenario_instance_ids": [draw["scenario_instance_id"] for draw in draws],
                })
                sources = [draw["replay_source"] for draw in draws]
                self._source_mix_sink.write({
                    "critic_update": metrics.critic_update, "batch_size": len(draws),
                    "expert_draws": sources.count("EXPERT"),
                    "free_explore_draws": sources.count("FREE_EXPLORE"),
                    "online_training_draws": sources.count("ONLINE_TRAINING"),
                    "target_online_draws": result.target_online_count,
                    "online_eligible_windows": result.online_eligible_count,
                    "warmup_fallback": result.online_count < result.target_online_count,
                })
                self._record_td3_update(
                    metrics, draw_ids=[str(draw["transition_id"]) for draw in draws],
                    draw_source="MIXED_C6_ONLINE",
                )
            return
        if len(self._online_replay) < cfg.warmup_transitions:
            interval = max(100, cfg.warmup_transitions // 4)
            if len(self._online_replay) % interval == 0:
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
            self._record_td3_update(
                metrics,
                draw_ids=batch["draw_final_transition_ids"].tolist(),
                draw_source="ONLINE_SIM09",
            )

    def _validate_mixed_draws(self, sampled_draws: tuple[dict, ...]) -> list[dict]:
        """Bind each live draw to its approved episode; retain frozen provenance."""
        from core.scenario_manager import ApprovedPoolSampler
        result = []
        for original in sampled_draws:
            draw = dict(original)
            source = draw.get("replay_source")
            if source == "ONLINE_TRAINING":
                if not isinstance(self._scenario_sampler, ApprovedPoolSampler):
                    raise ValueError("online mixed replay requires approved pool provenance")
                selection = self._episode_selections.get(int(draw["episode_id"]))
                if selection is None:
                    raise ValueError(f"online replay lacks episode provenance: {draw['episode_id']}")
                sid = str(selection["scenario_instance_id"])
                catalog = self._scenario_sampler.manager.record(sid)
                if (selection.get("partition") != "TRAIN_POOL"
                        or selection.get("catalog_hash") != self._scenario_sampler.manager.catalog_hash
                        or selection.get("configuration_hash") != catalog.get("configuration_hash")
                        or selection.get("source_scenario_id") != draw.get("scenario_source_id")
                        or selection.get("family") != catalog.get("primary_family")):
                    raise ValueError(f"online replay provenance disagrees with approved catalog: {sid}")
                draw.update({"scenario_instance_id": sid,
                             "configuration_hash": selection["configuration_hash"],
                             "scenario_catalog_hash": selection["catalog_hash"],
                             "partition": "TRAIN_POOL", "primary_family": selection["family"]})
            elif source in {"EXPERT", "FREE_EXPLORE"}:
                if not all(draw.get(field) for field in
                           ("scenario_instance_id", "configuration_hash", "primary_family", "source_level_a_sha256")):
                    raise ValueError("frozen replay draw lacks certified scenario/source provenance")
                draw["partition"] = "TRAIN_POOL"
            else:
                raise ValueError(f"unsupported sampled replay source: {source!r}")
            result.append(draw)
        return result

    def _record_td3_update(
        self, metrics: UpdateMetrics, *, draw_ids: list[str], draw_source: str
    ) -> None:
        if self._replay_draw_ledger is not None:
            self._replay_draw_ledger.append({
                "schema_version": "unified-replay-draw-1.0",
                "ledger_row_id": f"{self._ledger_run_id}:critic:{metrics.critic_update}",
                "run_id": self._ledger_run_id,
                "critic_update": metrics.critic_update,
                "global_environment_steps": self._total_environment_steps,
                "history_length": self._td3_config.history_length,
                "draw_source": draw_source,
                "draw_final_transition_ids": draw_ids,
            })
        if metrics.critic_update == 1 or metrics.critic_update % self._metrics_csv_every == 0:
            self._update_sink.write({
                "optimizer_replay_source": draw_source,
                "global_environment_steps": self._total_environment_steps,
                "episode": self._episode_id,
                "critic_update": metrics.critic_update,
                "actor_update": metrics.actor_update,
                "critic1_loss": f"{metrics.critic1_loss:.9f}",
                "critic2_loss": f"{metrics.critic2_loss:.9f}",
                "actor_loss": "" if metrics.actor_loss is None else f"{metrics.actor_loss:.9f}",
                "actor_policy_loss": "" if metrics.actor_policy_loss is None else f"{metrics.actor_policy_loss:.9f}",
                "actor_saturation_loss": "" if metrics.actor_saturation_loss is None else f"{metrics.actor_saturation_loss:.9f}",
                "action_saturation_fraction": "" if metrics.action_saturation_fraction is None else f"{metrics.action_saturation_fraction:.9f}",
                "target_q_mean": f"{metrics.target_q_mean:.9f}",
                "q1_mean": f"{metrics.q1_mean:.9f}",
                "q2_mean": f"{metrics.q2_mean:.9f}",
            })
        if metrics.critic_update == 1 or metrics.critic_update % self._training_log_every == 0:
            actor_text = "n/a" if metrics.actor_loss is None else f"{metrics.actor_loss:.5f}"
            saturation_text = "n/a" if metrics.actor_saturation_loss is None else f"{metrics.actor_saturation_loss:.5f}"
            self._log("info", "training", "td3", "update", (
                f"source={draw_source}, global_step={self._total_environment_steps}, "
                f"critic_update={metrics.critic_update}, actor_update={metrics.actor_update}, "
                f"Lq1={metrics.critic1_loss:.5f}, Lq2={metrics.critic2_loss:.5f}, "
                f"La={actor_text}, Lsat={saturation_text}, y_mean={metrics.target_q_mean:.4f}, "
                f"q1_mean={metrics.q1_mean:.4f}, q2_mean={metrics.q2_mean:.4f}"
            ))

    # ------------------------------------------------------------------
    # Behavior policy
    # ------------------------------------------------------------------
    def _record_command(self, action: np.ndarray) -> None:
        self._latest_command_v = float(action[0] * self._v_max)
        self._latest_command_w = float(action[1] * self._w_max)
        self._episode_command_v.append(self._latest_command_v)
        self._episode_command_abs_w.append(abs(self._latest_command_w))

    def _choose_training_action(self, observation: QbotObservation) -> np.ndarray:
        if getattr(self, "_training_dynamic_motion", None) is not None:
            self._start_training_dynamic()
        cfg = self._td3_config
        self._previous_action_control_tick_start_ns = time.monotonic_ns()
        if (
            (self._frozen_c6_manager is None and len(self._online_replay) < cfg.warmup_transitions)
            or len(self._history) < cfg.history_length
        ):
            action = super()._choose_and_publish_action(observation)
            self._previous_action_provenance = {
                "status": "ACTOR_NOT_AVAILABLE",
                "proposal": None,
                "noise": None,
            }
            self._record_command(action)
            return action

        sequence = np.stack(tuple(self._history), axis=0).astype(np.float32)
        trace = self._agent.action_with_trace(sequence, exploration=True, rng=self._policy_rng)
        action = trace["executed_action"]
        self._previous_action_provenance = {
            "status": "LIVE_ACTOR_PRE_NOISE",
            "proposal": trace["actor_proposal"].tolist(),
            "noise": trace["exploration_noise"].tolist(),
        }
        command = Twist()
        command.linear.x = float(action[0] * self._v_max)
        command.angular.z = float(action[1] * self._w_max)
        self._command_publisher.publish(command)
        self._record_command(action)
        self._actor_action_count += 1
        if self._actor_action_count == 1 or self._actor_action_count % self._action_log_every == 0:
            measured_v = 0.0 if self._latest_observation is None else float(self._latest_observation.linear_velocity_mps)
            measured_w = 0.0 if self._latest_observation is None else float(self._latest_observation.angular_velocity_radps)
            self._log(
                "info",
                "policy",
                "actor",
                "exploration-action",
                (
                    f"count={self._actor_action_count}, normalized=(v={action[0]:.4f},omega={action[1]:.4f}), "
                    f"command=(v={command.linear.x:.4f}m/s,omega={command.angular.z:.4f}rad/s), "
                    f"measured=(v={measured_v:.4f}m/s,omega={measured_w:.4f}rad/s)"
                ),
            )
        return action

    # ------------------------------------------------------------------
    # Coverage, save, resume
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
        if getattr(self, "_runtime_preflight_only", False):
            self._log("info", "training", "persistence", "skipped", "runtime preflight does not save checkpoints or replay")
            return
        if not self._persist_training_state:
            self._log("info", "training", "persistence", "skipped", "persist_training_state=false")
            return
        coverage = self._online_replay.coverage()
        # A checkpoint and its online replay must be a matched pair. Stage
        # the replay before writing the checkpoint and bind its exact bytes.
        # Keep a verified previous replay so an interrupted pair can recover.
        replay_target = Path(self._training_replay_path).expanduser().resolve()
        replay_target.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_target = Path(self._checkpoint_path).expanduser().resolve()
        if checkpoint_target.is_file():
            old = torch.load(checkpoint_target, map_location="cpu", weights_only=True)
            old_hash = (old.get("extra") or {}).get("replay_sha256")
            scheduled = getattr(self._scenario_sampler, "obstacle_schedule_enabled", False)
            if scheduled and not old_hash:
                raise ValueError("existing scheduled checkpoint lacks its replay hash")
            if old_hash:
                if not replay_target.is_file():
                    raise ValueError("existing checkpoint replay is missing; preserve recovery artifacts")
                old_digest = hashlib.sha256()
                with replay_target.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        old_digest.update(chunk)
                if old_digest.hexdigest() != old_hash:
                    raise ValueError("existing checkpoint and replay mismatch; recover before saving")
                backup_fd, backup_name = tempfile.mkstemp(prefix=".replay-previous-", suffix=".npz",
                                                           dir=replay_target.parent)
                os.close(backup_fd)
                backup_temp = Path(backup_name)
                try:
                    shutil.copyfile(replay_target, backup_temp)
                    verify = hashlib.sha256()
                    with backup_temp.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            verify.update(chunk)
                    if verify.hexdigest() != old_hash:
                        raise ValueError("previous replay backup verification failed")
                    os.replace(backup_temp, replay_target.with_name(replay_target.name + ".previous"))
                finally:
                    backup_temp.unlink(missing_ok=True)
        fd, name = tempfile.mkstemp(prefix=".replay-", suffix=".npz", dir=replay_target.parent)
        os.close(fd)
        temporary_replay = Path(name)
        try:
            self._online_replay.save_npz(temporary_replay)
            replay_hash = hashlib.sha256()
            with temporary_replay.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    replay_hash.update(chunk)
            os.replace(temporary_replay, replay_target)
        finally:
            temporary_replay.unlink(missing_ok=True)
        replay = replay_target
        checkpoint = self._agent.save_checkpoint(
            self._checkpoint_path,
            environment_steps=self._total_environment_steps,
            episode_id=self._episode_id,
            extra={
                "simulation": "09",
                "training_seed": self._training_seed,
                "scenario_seed": self._scenario_seed,
                "approved_pool_sampler_state": (
                    self._scenario_sampler.checkpoint_state()
                    if isinstance(self._scenario_sampler, ApprovedPoolSampler) else None
                ),
                "curriculum_stage": self._curriculum_stage(),
                "replay_size": len(self._online_replay),
                "replay_sha256": replay_hash.hexdigest(),
                "coverage": coverage,
                "step_penalty": self._step_penalty,
                "reward_scale": self._reward_scale,
                "reward_version": self._reward_config.reward_mode,
                "reward_semantics": self._reward_config.reward_mode,
                "terminal_confirmation_contract": "sim09-terminal-handshake-contract-1.0",
                "observation_pose_sync_contract": "DEPTH_BRACKETED_GAZEBO_POSE_V1",
                "observation_pose_source": "GAZEBO_WORLD" if self._use_gazebo_world_pose else "ODOMETRY",
                "pose_transfer_lineage": self._pose_transfer_lineage,
                "reward_goal": self._reward_config.goal_reward,
                "reward_collision": self._reward_config.collision_reward,
                "reward_progress_gain": self._reward_config.progress_gain,
                "laser_critical_distance_m": self._reward_config.laser_critical_distance_m,
                "laser_safe_distance_m": self._reward_config.laser_safe_distance_m,
                "laser_maximum_penalty": self._reward_config.laser_maximum_penalty,
                "static_collision_distance_m": self._static_collision_distance,
                "static_safe_distance_m": self._static_safe_distance,
                "static_proximity_max_penalty": self._static_proximity_max_penalty,
                "optimizer_replay_source": (
                    "MIXED_C6_ONLINE" if self._frozen_c6_replay is not None else "ONLINE_SIM09"
                ),
                "online_replay_fraction": self._online_replay_fraction if self._frozen_c6_replay is not None else 1.0,
                "replay_mix_contract": "FIXED_ONLINE_FRACTION_V1" if self._frozen_c6_replay is not None else "ONLINE_SIM09",
                "mixed_replay_update_id": self._frozen_c6_update_id,
                "frozen_c6_snapshot_id": (
                    None if self._frozen_c6_replay is None else self._frozen_c6_replay.snapshot_id
                ),
                "frozen_c6_h9_eligible_count": (
                    None if self._frozen_c6_replay is None else len(self._frozen_c6_replay._entries)
                ),
                "frozen_c6_h9_exclusions": (
                    None if self._frozen_c6_replay is None else self._frozen_c6_replay.h9_exclusions
                ),
            },
        )
        self._log(
            "info",
            "training",
            "checkpoint",
            "saved",
            f"checkpoint={checkpoint}, replay={replay}, metrics={self._metrics_dir}",
        )

    def _resume_training_state(self) -> None:
        checkpoint_text = str(self.get_parameter("resume_checkpoint_path").value).strip()
        replay_text = str(self.get_parameter("resume_replay_path").value).strip()
        replay_mode = str(self.get_parameter("resume_replay_mode").value).strip().lower()
        if replay_mode not in {"fresh", "restore"}:
            raise ValueError("resume_replay_mode must be 'fresh' or 'restore'")
        if not checkpoint_text:
            raise ValueError(
                "resume_training=true requires non-empty resume_checkpoint_path"
            )
        if replay_mode == "restore" and not replay_text:
            raise ValueError("resume_replay_mode=restore requires resume_replay_path")
        checkpoint_path = Path(checkpoint_text).expanduser().resolve()
        replay_path = Path(replay_text).expanduser().resolve() if replay_text else None
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"resume checkpoint does not exist: {checkpoint_path}")
        if replay_mode == "restore" and (replay_path is None or not replay_path.is_file()):
            raise FileNotFoundError(f"resume replay does not exist: {replay_path}")

        self._log(
            "info",
            "training",
            "resume",
            "requested",
            (
                f"checkpoint={checkpoint_path} ({checkpoint_path.stat().st_size} bytes), "
                f"replay_mode={replay_mode}"
                + (
                    f", replay={replay_path} ({replay_path.stat().st_size} bytes)"
                    if replay_mode == "restore" and replay_path is not None
                    else ", replay=fresh-empty"
                )
            ),
        )
        started = time.monotonic()
        self._log("info", "training", "resume", "checkpoint-loading", str(checkpoint_path))
        compatibility = inspect_checkpoint(
            checkpoint_path,
            expected_history_length=self._td3_config.history_length,
            expected_linear_speed_mps=self._td3_config.maximum_linear_speed_mps,
            expected_angular_speed_radps=self._td3_config.maximum_angular_speed_radps,
            require_trained=False,
        )
        if not compatibility["compatible"]:
            raise ValueError(
                "resume checkpoint is incompatible with the active Sim09 contract: "
                + ", ".join(compatibility["blockers"])
            )
        payload = self._agent.load_checkpoint(
            checkpoint_path,
            load_optimizers=True,
            migrate_legacy_architecture=True,
        )
        checkpoint_elapsed = time.monotonic() - started
        if payload.get("format") != "qbot2e_tld3_checkpoint_v1":
            raise ValueError(f"unsupported checkpoint format={payload.get('format')!r}")
        saved_config = payload.get("config", {})
        saved_extra = payload.get("extra", {})
        if not isinstance(saved_extra, dict):
            raise ValueError("checkpoint metadata is invalid")
        if replay_mode == "restore" and getattr(self._scenario_sampler, "obstacle_schedule_enabled", False):
            expected_replay = saved_extra.get("replay_sha256")
            if not isinstance(expected_replay, str) or len(expected_replay) != 64:
                raise ValueError("scheduled training checkpoint lacks a replay hash")
            actual_replay = hashlib.sha256()
            with replay_path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    actual_replay.update(chunk)
            if actual_replay.hexdigest() != expected_replay:
                raise ValueError("checkpoint and replay snapshot hashes differ")
        self._pose_transfer_lineage = resolve_pose_source_lineage(
            saved_source=saved_extra.get("observation_pose_source"),
            current_source="GAZEBO_WORLD" if self._use_gazebo_world_pose else "ODOMETRY",
            allow_transfer=bool(self.get_parameter("allow_legacy_pose_transfer").value),
            replay_mode=replay_mode, checkpoint_sha256=compatibility["checkpoint_sha256"],
            previous_lineage=saved_extra.get("pose_transfer_lineage"),
        )
        if self._pose_transfer_lineage is not None:
            self._log("warning", "training", "pose-source", "transfer",
                      f"checkpoint source lineage={json.dumps(self._pose_transfer_lineage, sort_keys=True)}")
        saved_episode = int(payload.get("episode_id", 0))
        pool_transfer = bool(self.get_parameter("approved_pool_transfer_mode").value)
        if isinstance(self._scenario_sampler, ApprovedPoolSampler) and not pool_transfer:
            sampler_state = saved_extra.get("approved_pool_sampler_state")
            if sampler_state is not None:
                self._scenario_sampler.restore_checkpoint_state(sampler_state)
                sampler_source = "checkpoint"
            elif saved_episode == 0:
                sampler_source = "initial-seed"
            else:
                selection = self._episode_selections.get(saved_episode)
                if selection is None:
                    raise ValueError(
                        "legacy checkpoint lacks sampler state and the last episode's "
                        "scenario selection receipt; cannot safely resume pool rotation"
                    )
                self._scenario_sampler.restore_recorded_selection(selection)
                sampler_source = "legacy-last-activated-selection"
                self._log(
                    "warning", "training", "resume", "pool-legacy-recovery",
                    "Recovered the last activated draw from its recorded selection; "
                    "older checkpoints do not record any later unactivated draws.",
                )
            recovery_text = str(self.get_parameter(
                "approved_pool_recovery_selection_path").value).strip()
            if recovery_text:
                recovery_path = Path(recovery_text).expanduser()
                if not recovery_path.is_file():
                    raise FileNotFoundError(f"scenario recovery selection is missing: {recovery_path}")
                recovery = json.loads(recovery_path.read_text(encoding="utf-8"))
                recovery_draw = recovery.get("draw_index") if isinstance(recovery, dict) else None
                checkpoint_draw = self._scenario_sampler.draw_index
                checkpoint_id = self._scenario_sampler.checkpoint_state().get("current_scenario_instance_id")
                if type(recovery_draw) is not int or recovery_draw < checkpoint_draw - 1:
                    raise ValueError("scenario recovery draw is invalid or too far behind checkpoint state")
                if recovery_draw == checkpoint_draw - 1:
                    # The checkpoint may have captured a draw whose scene switch
                    # failed before activation. Validate its identity, then put
                    # the sampler back so the pending draw is retried.
                    self._scenario_sampler.restore_recorded_selection(recovery)
                    self._scenario_sampler.sample_training()
                    if self._scenario_sampler.checkpoint_state().get("current_scenario_instance_id") != checkpoint_id:
                        raise ValueError("pending scenario does not match checkpoint sampler state")
                    self._scenario_sampler.restore_recorded_selection(recovery)
                    sampler_source = "retry-unactivated-checkpoint-draw"
                elif recovery_draw == checkpoint_draw:
                    current_id = self._scenario_sampler.checkpoint_state().get("current_scenario_instance_id")
                    if recovery.get("scenario_instance_id") != current_id:
                        raise ValueError("scenario recovery identity conflicts with checkpoint state")
                else:
                    self._scenario_sampler.restore_recorded_selection(recovery)
                    sampler_source = "latest-recorded-scenario-selection"
                self._log(
                    "info", "training", "resume", "pool-sampler-recovered",
                    f"source={sampler_source}; checkpoint_draw="
                    f"{(saved_extra.get('approved_pool_sampler_state') or {}).get('draw_index', 0)}; "
                    f"recovered_draw={self._scenario_sampler.draw_index}; "
                    f"last_scenario={self._scenario_sampler.checkpoint_state().get('current_scenario_instance_id')}",
                )
            self._log(
                "info", "training", "resume", "pool-sampler-restored",
                f"source={sampler_source}; draw_index={self._scenario_sampler.draw_index}",
            )
        elif isinstance(self._scenario_sampler, ApprovedPoolSampler):
            if replay_mode != "fresh":
                raise ValueError("approved-pool catalog transfer requires fresh online replay")
            if str(self.get_parameter("approved_pool_recovery_selection_path").value).strip():
                raise ValueError("approved-pool catalog transfer cannot use old-catalog recovery data")
            sampler_source = "fresh-catalog-transfer-seed"
            self._log(
                "info", "training", "resume", "pool-sampler-transferred",
                f"old sampler state ignored; catalog_hash={self._scenario_sampler.manager.catalog_hash}; "
                f"new seed={self._scenario_sampler.seed}; online replay starts empty",
            )
        if self._frozen_c6_replay is not None:
            saved_fraction = saved_extra.get("online_replay_fraction")
            valid_source_mix = (saved_extra.get("replay_mix_contract") == "FIXED_ONLINE_FRACTION_V1"
                                and isinstance(saved_fraction, (int, float)))
            if pool_transfer:
                if replay_mode != "fresh" or not valid_source_mix:
                    raise ValueError("catalog transfer requires a fixed-mix checkpoint and fresh online replay")
                if float(saved_fraction) not in {0.3, 0.5, 0.6}:
                    raise ValueError("catalog transfer source replay fraction must be 30%, 50%, or 60%")
                if not math.isclose(self._online_replay_fraction, 0.6, abs_tol=1e-12):
                    raise ValueError("approved-pool transfer target must use the requested 60/40 replay mix")
                self._frozen_c6_update_id = int(self._agent.critic_updates)
            else:
                if (not valid_source_mix
                        or not math.isclose(float(saved_fraction), self._online_replay_fraction, abs_tol=1e-12)):
                    raise ValueError("checkpoint replay-mix contract differs or is missing; start a fresh mixed-replay experiment")
                self._frozen_c6_update_id = int(saved_extra.get("mixed_replay_update_id", self._agent.critic_updates))
        saved_reward_version = saved_extra.get("reward_version")
        if saved_reward_version != self._reward_config.reward_mode:
            raise ValueError(
                "resume checkpoint reward version is incompatible with the active Sim09 contract: "
                f"saved={saved_reward_version!r}, required={self._reward_config.reward_mode!r}. "
                "Start a fresh run with the active reward version."
            )
        if self._reward_config.reward_mode in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"}:
            for key in ("laser_critical_distance_m", "laser_safe_distance_m", "laser_maximum_penalty"):
                saved = saved_extra.get(key)
                if saved is None or not math.isclose(float(saved), float(getattr(self._reward_config, key)), rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError(f"checkpoint {key} differs or is missing; start with fresh replay")
        saved_history = saved_config.get("history_length", "unknown")
        saved_reward_scale = float(saved_extra.get("reward_scale", 1.0))
        if not math.isfinite(saved_reward_scale) or saved_reward_scale <= 0.0:
            raise ValueError(
                f"checkpoint contains invalid reward_scale={saved_reward_scale!r}"
            )
        self._log(
            "info",
            "training",
            "resume",
            "checkpoint-loaded",
            (
                f"elapsed={checkpoint_elapsed:.3f}s, saved_episode={payload.get('episode_id')}, "
                f"saved_environment_steps={payload.get('environment_steps')}, "
                f"critic_updates={self._agent.critic_updates}, actor_updates={self._agent.actor_updates}, "
                f"saved_H={saved_history}, current_H={self._td3_config.history_length}, "
                f"saved_reward_scale={saved_reward_scale:.3f}, current_reward_scale={self._reward_scale:.3f}, "
                f"architecture_migrated={payload.get('architecture_migrated', False)}, "
                f"optimizer_state_loaded={payload.get('optimizer_state_loaded', False)}"
            ),
        )
        if payload.get("architecture_migrated", False):
            self._log(
                "warning",
                "training",
                "resume",
                "architecture-migrated",
                (
                    "Embedded legacy 128-wide actor/critics into the requested "
                    "256/512-wide networks. Learned outputs are preserved at load; "
                    "optimizer state is fresh because parameter shapes changed."
                ),
            )

        replay_count = 0
        if replay_mode == "restore":
            assert replay_path is not None
            replay_started = time.monotonic()
            self._log("info", "training", "resume", "replay-loading", str(replay_path))
            replay_count = self._online_replay.load_npz(replay_path)
            if not math.isclose(saved_reward_scale, self._reward_scale):
                reward_factor = self._reward_scale / saved_reward_scale
                self._online_replay.scale_rewards(reward_factor)
                self._log(
                    "info",
                    "training",
                    "resume",
                    "replay-rescaled",
                    (
                        f"factor={reward_factor:.6f}; restored rewards now match "
                        f"reward_scale={self._reward_scale:.3f}"
                    ),
                )
            self._log(
                "info",
                "training",
                "resume",
                "replay-loaded",
                (
                    f"transitions={replay_count}, "
                    f"elapsed={time.monotonic() - replay_started:.3f}s"
                ),
            )
        else:
            self._log(
                "info",
                "training",
                "resume",
                "replay-fresh",
                (
                    "Learned actor/critic and optimizer states were restored, but replay "
                    "starts empty because reward/scenario semantics changed."
                ),
            )
        self._total_environment_steps = int(payload.get("environment_steps", replay_count))
        self._episode_id = saved_episode
        valid = self._online_replay.valid_window_count(self._td3_config.history_length)
        self._training_started = (
            replay_count >= self._td3_config.warmup_transitions
            and valid >= self._td3_config.batch_size
        )
        self._log(
            "info",
            "training",
            "resume",
            "loaded",
            (
                f"checkpoint={checkpoint_path}, replay_mode={replay_mode}, replay={replay_count}, "
                f"episode={self._episode_id}, environment_steps={self._total_environment_steps}, "
                f"valid_H_windows={valid}, optimizer_enabled={self._training_started}, "
                f"total_load_elapsed={time.monotonic() - started:.3f}s"
            ),
        )

    def shutdown(self) -> None:
        if self._terminal_client is not None and not self._terminal_failed:
            self._terminal_fail("trainer shutdown before episode terminal confirmation")
        self._episode_active = False
        if self._handler_reset_authority is not None:
            self._handler_reset_authority.abort_pending()
        if rclpy.ok():
            self._publish_stop("simulation_09 trainer shutdown")
        if not self._terminal_failed:
            try:
                self._save_training_state()
            except Exception as error:
                print(
                    f"[TRAINING][SAVE-ERROR] {type(error).__name__}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
        for sink in (self._episode_sink, self._update_sink, self._trajectory_sink, self._source_mix_sink):
            try:
                if sink is not None:
                    sink.close()
            except Exception:
                pass
        self._pose_executor.shutdown(wait=False, cancel_futures=True)


def main(args: Optional[list[str]] = None) -> None:
    print("[TRAINING][STARTING] cumulative TLD3 trainer entered main().", flush=True)
    node: Optional[TLD3Simulation09TrainingNode] = None
    initialized = False
    exit_code = 0
    try:
        rclpy.init(args=args)
        initialized = True
        node = TLD3Simulation09TrainingNode()
        node._log("info", "process", "executor", "spinning", "Entering rclpy.spin().")
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        print("[TRAINING][SHUTDOWN] executor shutdown received.", flush=True)
    except Exception as error:
        exit_code = 1
        trace = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        if node is not None and rclpy.ok():
            node.get_logger().fatal(
                f"[TRAINING][FATAL] {type(error).__name__}: {error}\n{trace}"
            )
        else:
            print(
                f"[TRAINING][FATAL] {type(error).__name__}: {error}\n{trace}",
                file=sys.stderr,
                flush=True,
            )
    finally:
        if node is not None:
            try:
                node.shutdown()
                node.destroy_node()
            except (Exception, KeyboardInterrupt) as error:
                print(
                    f"[TRAINING][DESTROY-ERROR] {type(error).__name__}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
                if not isinstance(error, KeyboardInterrupt):
                    exit_code = 1
        if initialized and rclpy.ok():
            rclpy.shutdown()
        print(f"[TRAINING][STOPPED] exit_code={exit_code}", flush=True)
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
elif __name__ == "tld3_train_node_sim09":
    # Preserve the former wrapper's installed class and entry-point imports.
    from train import TLD3Simulation09TrainingNode, main
