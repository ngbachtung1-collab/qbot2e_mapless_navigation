#!/usr/bin/env python3
"""Held-out deterministic evaluation runner for simulation_09."""

from __future__ import annotations

if __name__ == "__main__" and __file__.endswith("/tld3_eval_node_sim09.py"):
    from evaluate import main
    main()
    raise SystemExit

from collections import deque
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback
import uuid
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from std_msgs.msg import String
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy

from qbot2e_sim.msg import QbotObservation
from core.metrics import ActorMatRecorder
from core.metrics import PlannerTimingPublisher
from core.episode_manager import TLD3EpisodeManager
from core.metrics import CsvSink
from core.episode_manager import save_unverified_episode
from core.episode_manager import TerminalRosHandshakeMixin
from core.episode_manager import TerminalTrainerClient
from core.dataset import AppendOnlyLedger
from core.gazebo_interface import resolve_pose_source_lineage
from core.td3 import TD3Config, TLD3Agent
from core.scenario_manager import load_validation_protocol, select_validation_case
from core.reward import compute_reward, static_proximity_reward
from core.scenario_manager import ScenarioSpec
from core.replay_buffer import Transition


EVAL_FIELDS = (
    "evaluation_episode",
    "repetition",
    "validation_panel",
    "scenario_instance_id",
    "source_scenario_id",
    "scenario_id",
    "category",
    "outcome",
    "steps",
    "return",
    "elapsed_s",
    "initial_goal_distance_m",
    "final_goal_distance_m",
    "goal_progress_m",
    "abort_reason",
)

EVAL_BOUND_FIELDS = (
    "checkpoint_sha256", "checkpoint_episode", "critic_update", "environment_steps",
    "protocol_sha256", "validation_panel", "partition", "scenario_instance_id",
    "evaluation_episode", "outcome", "return", "elapsed_s", "abort_reason",
)

EVAL_TRAJECTORY_FIELDS = (
    "evaluation_episode",
    "repetition",
    "validation_panel",
    "scenario_instance_id",
    "source_scenario_id",
    "scenario_id",
    "category",
    "step",
    "x_m",
    "y_m",
    "yaw_rad",
    "goal_x",
    "goal_y",
    "goal_distance_m",
    "command_v_mps",
    "command_omega_radps",
    "measured_v_mps",
    "measured_omega_radps",
    "reward",
    "outcome",
)


class TLD3Simulation09EvaluationNode(TerminalRosHandshakeMixin, TLD3EpisodeManager):
    def __init__(self) -> None:
        super().__init__(
            node_name="qbot_tld3_evaluator",
            training_enabled=True,
            runtime_label="simulation-09-eval",
        )
        self.declare_parameter(
            "checkpoint_path", "~/.ros/qbot2e_tld3/simulation_09/simulation_09_latest.pt"
        )
        self.declare_parameter("evaluation_repetitions", 5)
        self.declare_parameter("clear_previous_evaluation", True)
        self.declare_parameter("step_penalty", 0.01)
        self.declare_parameter("depth_near_range_m", 0.15)
        self.declare_parameter("depth_far_range_m", 6.00)
        self.declare_parameter("static_collision_distance_m", 0.15)
        self.declare_parameter("static_safe_distance_m", 0.85)
        self.declare_parameter("static_proximity_max_penalty", 0.25)
        self.declare_parameter("device", "auto")
        self.declare_parameter("terminal_handshake_timeout_s", 5.0)
        self.declare_parameter("terminal_goal_max_skew_s", 0.2)
        self.declare_parameter("terminal_goal_pose_tolerance_m", 1.0e-8)
        self.declare_parameter("allow_legacy_pose_transfer", False)
        self.declare_parameter("record_actor_io", False)
        self.declare_parameter("actor_recording_directory", "")
        self.declare_parameter("validation_protocol_path", "")
        self.declare_parameter("evaluation_panel", "")
        self.declare_parameter("allow_final_test", False)
        self.declare_parameter(
            "metrics_directory", "~/.ros/qbot2e_tld3/simulation_09"
        )

        if self._fixed_s8_runtime is None:
            raise ValueError("approved Sim09 evaluation requires one fixed S8 scenario binding")
        protocol_path = str(self.get_parameter("validation_protocol_path").value).strip()
        panel = str(self.get_parameter("evaluation_panel").value).strip()
        if not protocol_path or not panel:
            raise ValueError("validation_protocol_path and evaluation_panel are required")
        self._validation_protocol = load_validation_protocol(Path(protocol_path))
        self._validation_case = select_validation_case(
            self._validation_protocol,
            panel=panel,
            scenario_instance_id=self._fixed_s8_runtime.scenario_instance_id,
            allow_final_test=bool(self.get_parameter("allow_final_test").value),
        )
        if self._validation_case.catalog_sha256 != self._fixed_s8_runtime.catalog_sha256:
            raise ValueError("evaluation protocol and fixed-S8 binding use different catalogs")
        self._cases = (self._fixed_s8_runtime.spec,)
        self._evaluation_repetitions = int(self.get_parameter("evaluation_repetitions").value)
        if self._evaluation_repetitions <= 0:
            raise ValueError("evaluation_repetitions must be positive")
        self._maximum_episodes = len(self._cases) * self._evaluation_repetitions
        self._step_penalty = float(self.get_parameter("step_penalty").value)
        self._depth_near_range = float(self.get_parameter("depth_near_range_m").value)
        self._depth_far_range = float(self.get_parameter("depth_far_range_m").value)
        self._static_collision_distance = float(
            self.get_parameter("static_collision_distance_m").value
        )
        self._static_safe_distance = float(
            self.get_parameter("static_safe_distance_m").value
        )
        self._static_proximity_max_penalty = float(
            self.get_parameter("static_proximity_max_penalty").value
        )
        if not 0.0 <= self._depth_near_range < self._depth_far_range:
            raise ValueError("require 0 <= depth_near_range_m < depth_far_range_m")
        static_proximity_reward(
            minimum_distance_m=self._static_safe_distance,
            collision_distance_m=self._static_collision_distance,
            safe_distance_m=self._static_safe_distance,
            maximum_penalty=self._static_proximity_max_penalty,
        )

        cfg = TD3Config(
            history_length=self._history_length,
            replay_capacity=max(1000, self._history_length + 1),
            batch_size=128,
            warmup_transitions=128,
            maximum_linear_speed_mps=self._v_max,
            maximum_angular_speed_radps=self._w_max,
        )
        self._agent = TLD3Agent(
            cfg,
            device=str(self.get_parameter("device").value),
            seed=20260809,
        )
        checkpoint_path = str(self.get_parameter("checkpoint_path").value)
        checkpoint_resolved = Path(checkpoint_path).expanduser().resolve()
        checkpoint_sha256 = self._sha256(checkpoint_resolved)
        payload = self._agent.load_checkpoint(
            checkpoint_path,
            load_optimizers=False,
            migrate_legacy_architecture=True,
        )
        if self._sha256(checkpoint_resolved) != checkpoint_sha256:
            raise ValueError("evaluation checkpoint changed while loading")
        saved_extra = payload.get("extra", {})
        if not isinstance(saved_extra, dict):
            raise ValueError("evaluation checkpoint metadata is invalid")
        self._pose_transfer_lineage = resolve_pose_source_lineage(
            saved_source=saved_extra.get("observation_pose_source"),
            current_source="GAZEBO_WORLD" if self._use_gazebo_world_pose else "ODOMETRY",
            allow_transfer=bool(self.get_parameter("allow_legacy_pose_transfer").value),
            replay_mode=None, checkpoint_sha256=checkpoint_sha256,
            previous_lineage=saved_extra.get("pose_transfer_lineage"),
        )
        self._bound_checkpoint = {
            "checkpoint_sha256": checkpoint_sha256,
            "checkpoint_episode": payload.get("episode_id", ""),
            "critic_update": payload.get("critic_updates", ""),
            "environment_steps": payload.get("environment_steps", ""),
            "protocol_sha256": self._sha256(Path(self._validation_protocol["_protocol_path"])),
            "validation_panel": self._validation_case.panel,
            "partition": self._validation_case.partition,
            "scenario_instance_id": self._validation_case.scenario_instance_id,
        }
        self._history: deque[np.ndarray] = deque(maxlen=self._history_length)
        self._rng = np.random.default_rng(20260809)
        self._actor_recorder: Optional[ActorMatRecorder] = None
        if bool(self.get_parameter("record_actor_io").value):
            recording_directory = str(self.get_parameter("actor_recording_directory").value).strip()
            if not recording_directory:
                raise ValueError("actor_recording_directory is required when record_actor_io is true")
            self._actor_recorder = ActorMatRecorder(recording_directory, history_length=self._history_length)

        metrics_dir = Path(str(self.get_parameter("metrics_directory").value)).expanduser().resolve()
        metrics_dir.mkdir(parents=True, exist_ok=True)
        self._metrics_dir = metrics_dir
        self._ledger_run_id = f"sim09-eval-{uuid.uuid4()}"
        self._terminal_timeout_s = float(self.get_parameter("terminal_handshake_timeout_s").value)
        self._terminal_goal_max_skew_s = float(self.get_parameter("terminal_goal_max_skew_s").value)
        self._terminal_goal_pose_tolerance = float(self.get_parameter("terminal_goal_pose_tolerance_m").value)
        if (not math.isfinite(self._terminal_timeout_s) or self._terminal_timeout_s <= 0 or
                not math.isfinite(self._terminal_goal_max_skew_s) or self._terminal_goal_max_skew_s < 0 or
                not math.isfinite(self._terminal_goal_pose_tolerance) or self._terminal_goal_pose_tolerance < 0):
            raise ValueError("invalid evaluation terminal handshake timing or goal pose tolerance")
        self._terminal_client = None
        self._terminal_pending_outcome = None
        self._terminal_goal_wait_deadline = None
        self._terminal_failed = False
        self._terminal_audit = AppendOnlyLedger(metrics_dir / "evaluation_terminal_handshakes.jsonl")
        terminal_qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
        self._terminal_publisher = self.create_publisher(
            String, "/qbot2e/terminal_authority/commands", terminal_qos)
        self._terminal_subscription = self.create_subscription(
            String, "/qbot2e/terminal_authority/events", self._on_terminal_authority_event, terminal_qos)
        self._terminal_timer = self.create_timer(
            0.1, self._terminal_handshake_tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self._scenario_metrics_root = metrics_dir / "scenarios"
        self._scenario_metrics_root.mkdir(parents=True, exist_ok=True)
        self._scenario_sinks: dict[tuple[str, str], CsvSink] = {}
        if bool(self.get_parameter("clear_previous_evaluation").value):
            for filename in ("evaluation_metrics.csv", "evaluation_trajectory.csv"):
                path = metrics_dir / filename
                if path.exists():
                    path.unlink()
            for category_dir in self._scenario_metrics_root.iterdir():
                if not category_dir.is_dir():
                    continue
                for filename in ("evaluation.csv", "evaluation_trajectory.csv"):
                    path = category_dir / filename
                    if path.exists():
                        path.unlink()
        self._eval_sink = CsvSink(metrics_dir / "evaluation_metrics.csv", EVAL_FIELDS)
        # Only validation panels may feed the live model-selection monitor;
        # final-test results stay in their separate evaluation artifacts.
        self._eval_bound_sink = (CsvSink(metrics_dir / "evaluation_bound.csv", EVAL_BOUND_FIELDS)
                                 if self._validation_case.allow_model_selection else None)
        self._trajectory_sink = CsvSink(
            metrics_dir / "evaluation_trajectory.csv", EVAL_TRAJECTORY_FIELDS
        )
        self._initial_goal_distance: Optional[float] = None
        self._final_goal_distance: Optional[float] = None
        self._latest_command_v = 0.0
        self._latest_command_w = 0.0
        self._planner_timing = PlannerTimingPublisher(self, self._controller_name)
        self._write_evaluation_provenance(
            metrics_dir=metrics_dir,
            checkpoint_path=checkpoint_resolved,
            checkpoint_payload=payload,
        )

        self._log(
            "info",
            "evaluation",
            "checkpoint",
            "loaded",
            (
                f"checkpoint={Path(checkpoint_path).expanduser()}, trained_steps={payload.get('environment_steps', 'n/a')}, "
                f"trained_episode={payload.get('episode_id', 'n/a')}, held_out_cases={len(self._cases)}, "
                f"repetitions={self._evaluation_repetitions}, total_eval_episodes={self._maximum_episodes}, "
                f"architecture_migrated={payload.get('architecture_migrated', False)}"
            ),
        )
        self._log(
            "info",
            "episode",
            "reset-gate",
            "strict",
            "Evaluation also requires fresh post-reset odometry/observation before each held-out episode.",
        )

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _write_evaluation_provenance(
        self, *, metrics_dir: Path, checkpoint_path: Path,
        checkpoint_payload: dict[str, object],
    ) -> None:
        extra = checkpoint_payload.get("extra")
        extra = extra if isinstance(extra, dict) else {}
        training_seed = extra.get("training_seed")
        if not isinstance(training_seed, int):
            raise ValueError("checkpoint does not record the required Sim09 training_seed")
        config = checkpoint_payload.get("config")
        config = config if isinstance(config, dict) else {}
        provenance = {
            "schema_version": "SIM09_EVALUATION_PROVENANCE_V1",
            "authority": "NATIVE_PYTORCH_TLD3_SIMULATION_09",
            "checkpoint": {
                "path": str(checkpoint_path),
                "filename": checkpoint_path.name,
                "sha256": self._sha256(checkpoint_path),
                "training_seed": training_seed,
                "scenario_seed": extra.get("scenario_seed"),
                "environment_steps": checkpoint_payload.get("environment_steps"),
                "actor_updates": checkpoint_payload.get("actor_updates"),
                "critic_updates": checkpoint_payload.get("critic_updates"),
                "episode_id": checkpoint_payload.get("episode_id"),
                "checkpoint_config": config,
            },
            "scenario": {
                "validation_panel": self._validation_case.panel,
                "scenario_instance_id": self._validation_case.scenario_instance_id,
                "source_scenario_id": self._validation_case.source_scenario_id,
                "partition": self._validation_case.partition,
                "catalog_sha256": self._validation_case.catalog_sha256,
                "world_sha256": self._fixed_s8_runtime.world_sha256,
                "configuration_hash": self._fixed_s8_runtime.configuration_hash,
            },
            "observation_contract": {
                "history_length": self._history_length,
                "observation_dimension": 22,
                "ordered_fields": [
                    "depth_sectors_normalized[18]", "goal_distance_normalized",
                    "goal_angle_normalized", "linear_velocity_normalized",
                    "angular_velocity_normalized",
                ],
                "depth_range_m": [self._depth_near_range, self._depth_far_range],
                "goal_distance_normalization": "clamp(distance/max_goal_distance,0,1)",
                "goal_angle_normalization": "clamp(angle/pi,-1,1)",
                "velocity_normalization": "clamp(measured/runtime_limit,-1,1)",
            },
            "frozen_evaluation_rules": {
                "deterministic_actor": True,
                "exploration_noise": False,
                "optimizer_updates": False,
                "goal_threshold_m": self._goal_threshold,
                "live_observation_pose_source": "GAZEBO_WORLD" if self._use_gazebo_world_pose else "ODOMETRY",
                "checkpoint_pose_transfer_lineage": self._pose_transfer_lineage,
                "terminal_confirmation": "GAZEBO_GOAL_AND_EPISODE_BOUND_HANDSHAKE",
                "terminal_goal_max_skew_s": self._terminal_goal_max_skew_s,
                "terminal_handshake_timeout_s": self._terminal_timeout_s,
                "terminal_authority_liveness": "FRESH_GAZEBO_POSE_HEARTBEAT_REQUIRED",
                "maximum_episode_steps": self._max_steps,
                "maximum_linear_speed_mps": self._v_max,
                "maximum_angular_speed_radps": self._w_max,
                "operational_failure_outcome": "ABORTED",
                "selection_priority": self._validation_protocol["selection_priority"],
            },
            "protocol_path": self._validation_protocol["_protocol_path"],
            "protocol_sha256": self._sha256(Path(self._validation_protocol["_protocol_path"])),
        }
        provenance_dir = metrics_dir / "provenance"
        provenance_dir.mkdir(parents=True, exist_ok=True)
        output = provenance_dir / (
            f"{self._validation_case.panel}__"
            f"{self._validation_case.scenario_instance_id}.json"
        )
        output.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _sample_training_scenario(self) -> ScenarioSpec:
        index = self._episode_id % len(self._cases)
        scenario = self._cases[index]
        repetition = self._episode_id // len(self._cases) + 1
        self._log(
            "info",
            "evaluation",
            scenario.category,
            "sampled",
            f"case={scenario.scenario_id}, repetition={repetition}/{self._evaluation_repetitions}",
        )
        return scenario

    @staticmethod
    def _safe_category_name(category: str) -> str:
        text = str(category).strip().lower()
        safe = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in text)
        return safe or "unknown"

    def _scenario_sink(self, category: str, stream: str, fields: tuple[str, ...]) -> CsvSink:
        safe = self._safe_category_name(category)
        key = (safe, stream)
        sink = self._scenario_sinks.get(key)
        if sink is None:
            sink = CsvSink(self._scenario_metrics_root / safe / f"{stream}.csv", fields)
            self._scenario_sinks[key] = sink
        return sink

    def _terminal_fail(self, reason: str) -> None:
        if self._terminal_failed:
            return
        self._terminal_failed = True
        self._episode_active = False
        self._reset_pending = False
        self._next_episode_due = math.inf
        client, episode = self._terminal_client, self._current_episode
        if client is not None:
            client.fail(reason)
        try:
            if rclpy.ok():
                self._publish_stop(f"evaluation terminal unverified: {reason}")
        except Exception:
            pass
        transitions = () if episode is None else tuple(episode.transitions)
        metadata = {
            "schema_version": "sim09-unverified-evaluation-1.0",
            "run_id": self._ledger_run_id, "episode_id": self._episode_id,
            "scenario_instance_id": self._validation_case.scenario_instance_id,
            "reason": reason, "candidate": None if client is None else client.candidate,
            "gazebo_goal_signal": None if client is None else client.goal_signal,
            "gazebo_goal_confirmation": None if client is None else client.goal_confirmation_evidence,
            "latest_gazebo_pose": None if client is None else client.latest_gazebo_pose,
            "evaluator_terminal_goal_distance_m": self._final_goal_distance,
            "transition_records_are_training_eligible": False,
        }
        try:
            path = save_unverified_episode(self._metrics_dir / "unverified_evaluations",
                                           metadata=metadata, transitions=transitions)
            self._terminal_audit.append({
                "ledger_row_id": f"{self._ledger_run_id}:episode:{self._episode_id}:unverified",
                **metadata, "inspection_directory": str(path), "transition_count": len(transitions),
            })
        except Exception as error:
            self._log("error", "evaluation", "inspection", "write-failed",
                      f"{type(error).__name__}: {error}; episode remains stopped in memory")
        scenario = self._current_scenario or (episode.scenario if episode is not None else self._fixed_s8_runtime.spec)
        payload = {
            "evaluation_episode": self._episode_id, "repetition": self._episode_id,
            "validation_panel": self._validation_case.panel,
            "scenario_instance_id": self._validation_case.scenario_instance_id,
            "source_scenario_id": self._validation_case.source_scenario_id,
            "scenario_id": scenario.scenario_id, "category": scenario.category,
            "outcome": "ABORTED", "steps": len(transitions), "return": "", "elapsed_s": "",
            "initial_goal_distance_m": "", "final_goal_distance_m": "", "goal_progress_m": "",
            "abort_reason": reason,
        }
        self._eval_sink.write(payload)
        if self._eval_bound_sink is not None:
            self._eval_bound_sink.write({**self._bound_checkpoint,
                "evaluation_episode": payload["evaluation_episode"], "outcome": "ABORTED",
                "return": "", "elapsed_s": "", "abort_reason": reason})
        self._scenario_sink(scenario.category, "evaluation", EVAL_FIELDS).write(payload)
        self._log("error", "evaluation", "terminal", "unverified", reason)

    def _admit_confirmed_episode(self) -> None:
        client, episode = self._terminal_client, self._current_episode
        if (client is None or client.gate is None or client.admitted_outcome is None or
                episode is None or self._terminal_pending_outcome is None):
            raise RuntimeError("confirmed evaluation terminal is missing episode state")
        expected = {"GOAL": "success", "COLLISION": "collision", "TIMEOUT": "timeout"}
        if (expected[client.admitted_outcome] != self._terminal_pending_outcome or
                not episode.transitions or episode.transitions[-1].outcome != self._terminal_pending_outcome or
                any(t.outcome != "running" for t in episode.transitions[:-1])):
            raise ValueError("evaluation transitions disagree with confirmed terminal")
        self._terminal_audit.append({
            "ledger_row_id": f"{self._ledger_run_id}:episode:{self._episode_id}:confirmed",
            "schema_version": "sim09-terminal-handshake-1.0", "status": "CONFIRMED",
            "run_id": self._ledger_run_id, "episode_id": self._episode_id,
            "scenario_instance_id": client.arm["scenario_instance_id"],
            "candidate": client.candidate, "notice": asdict(client.gate.notice),
            "receipt": asdict(client.gate.receipt),
            "gazebo_goal_evidence": client.goal_confirmation_evidence,
            "replay_admitted": False, "transition_count": len(episode.transitions),
        })
        outcome = self._terminal_pending_outcome
        self._terminal_pending_outcome = None
        self._terminal_goal_wait_deadline = None
        self._finish_episode(outcome)
        self._terminal_client = None

    def _activate_episode(self) -> None:
        super()._activate_episode()
        self._history.clear()
        self._initial_goal_distance = None
        self._final_goal_distance = None
        self._latest_command_v = 0.0
        self._latest_command_w = 0.0
        if self._fixed_s8_runtime is None or self._physical_scenario is None:
            raise RuntimeError("evaluation terminal confirmation requires a certified scenario")
        self._terminal_pending_outcome = None
        self._terminal_goal_wait_deadline = None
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

    def _choose_eval_action(self) -> np.ndarray:
        sequence = np.stack(tuple(self._history), axis=0).astype(np.float32)
        if self._actor_recorder is not None:
            self._actor_recorder.record_input(sequence, scenario_id=self._episode_id, timestamp=time.time())
        action, compute_time_ms = self._planner_timing.measure(
            lambda: self._agent.action(
                sequence, exploration=False, rng=self._rng
            )
        )
        if self._actor_recorder is not None:
            self._actor_recorder.record_output(action)
        self._planner_timing.publish_sample(compute_time_ms)
        command = Twist()
        command.linear.x = float(action[0] * self._v_max)
        command.angular.z = float(action[1] * self._w_max)
        self._command_publisher.publish(command)
        self._latest_command_v = command.linear.x
        self._latest_command_w = command.angular.z
        return action

    def _on_observation_guarded(self, message: QbotObservation) -> None:
        try:
            self._on_observation(message)
        except Exception as error:
            self._log_exception("evaluation-observation-callback", error)
            self._terminal_fail(f"observation failure: {type(error).__name__}: {error}")

    def _on_observation(self, message: QbotObservation) -> None:
        now = time.monotonic()
        vector = np.asarray(message.vector, dtype=np.float32)
        if vector.shape != (22,) or not np.isfinite(vector).all():
            raise ValueError(f"invalid observation vector shape={vector.shape}")
        self._latest_observation = message
        self._latest_observation_receipt = now
        self._record_handler_observation(message, now)
        if not self._episode_active or self._current_episode is None:
            return

        current_goal_distance = float(message.goal_distance_m)
        if not math.isfinite(current_goal_distance):
            raise ValueError("goal distance is non-finite")

        source_stamp_ns = (int(message.header.stamp.sec) * 1_000_000_000 +
                           int(message.header.stamp.nanosec))
        client = self._terminal_client
        if client is None or client.state != "ACTIVE":
            return
        if getattr(self, "_use_gazebo_world_pose", False) and self._episode_local_pose() is None:
            raise ValueError("fresh Gazebo robot pose is unavailable for the active evaluation")
        if self._terminal_goal_wait_deadline is not None and client.goal_signal is not None:
            goal_stamp = int(client.goal_signal["source_stamp_ns"])
            max_skew_ns = int(self._terminal_goal_max_skew_s * 1_000_000_000)
            if (abs(source_stamp_ns - goal_stamp) > max_skew_ns and
                    self._collision_reason_now() is None):
                return
            if current_goal_distance > self._goal_threshold and self._collision_reason_now() is None:
                if source_stamp_ns == goal_stamp:
                    self._terminal_fail("Gazebo goal and evaluator goal distance disagree")
                return
            if self._previous_state is None or self._previous_action is None:
                self._terminal_fail("Gazebo goal observed before an evaluation action transition")
                return

        if self._previous_state is None or self._previous_action is None:
            self._history.clear()
            # Deterministic startup: repeat the first valid state rather than use
            # random warm-up actions during evaluation.
            for _ in range(self._history_length):
                self._history.append(vector.copy())
            self._previous_state = vector.copy()
            self._previous_goal_distance = current_goal_distance
            self._previous_dynamic_distance = self._current_dynamic_distance()
            self._initial_goal_distance = current_goal_distance
            self._final_goal_distance = current_goal_distance
            self._previous_action = self._choose_eval_action()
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
            "success" if success else "collision" if collision else "timeout" if timeout else "running"
        )
        current_dynamic_distance = self._current_dynamic_distance()
        base_reward = compute_reward(
            previous_goal_distance_m=self._previous_goal_distance,
            current_goal_distance_m=current_goal_distance,
            success=success,
            collision=collision,
            timeout=timeout,
            config=self._reward_config,
            previous_dynamic_distance_m=self._previous_dynamic_distance,
            current_dynamic_distance_m=current_dynamic_distance,
        )
        nearest_depth_normalized = float(min(message.depth_sectors))
        nearest_obstacle_distance = self._depth_near_range + (
            nearest_depth_normalized
            * (self._depth_far_range - self._depth_near_range)
        )
        proximity_reward = 0.0 if done else static_proximity_reward(
            minimum_distance_m=nearest_obstacle_distance,
            collision_distance_m=self._static_collision_distance,
            safe_distance_m=self._static_safe_distance,
            maximum_penalty=self._static_proximity_max_penalty,
        )
        reward = float(
            base_reward.total
            - (self._step_penalty if not done else 0.0)
            + proximity_reward
        )
        transition = Transition(
            state=self._previous_state.copy(),
            action=self._previous_action.copy(),
            reward=reward,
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
        self._final_goal_distance = current_goal_distance
        self._write_trajectory(message, transition, reward)

        if done:
            self._publish_stop(f"evaluation terminal candidate: {outcome}; awaiting confirmation")
            self._episode_active = False
            self._next_episode_due = math.inf
            self._terminal_pending_outcome = outcome
            self._terminal_goal_wait_deadline = None
            terminal_type = {"success": "GOAL", "collision": "COLLISION", "timeout": "TIMEOUT"}[outcome]
            evidence_ref = (
                f"handler-collision:{collision_reason}" if collision else
                f"evaluator-observation:{source_stamp_ns}" if success else
                f"evaluator-step-limit:{step_index + 1}"
            )
            client.begin_terminal(event_id=uuid.uuid4().hex, outcome=terminal_type,
                                  evidence_ref=evidence_ref, observation_stamp_ns=source_stamp_ns,
                                  now=time.monotonic())
            self._send_terminal_command(client.outgoing(now=time.monotonic()))
            return

        self._history.append(vector.copy())
        self._previous_state = vector.copy()
        self._previous_goal_distance = current_goal_distance
        self._previous_dynamic_distance = current_dynamic_distance
        self._previous_action = self._choose_eval_action()

    def _write_trajectory(self, message: QbotObservation, transition: Transition, reward: float) -> None:
        scenario = self._current_episode.scenario
        episode_id = self._current_episode.episode_id
        repetition = (episode_id - 1) // len(self._cases) + 1
        local_pose = self._episode_local_pose()
        local_x = None if local_pose is None else local_pose[0]
        local_y = None if local_pose is None else local_pose[1]
        local_yaw = None if local_pose is None else local_pose[2]
        payload = {
            "evaluation_episode": episode_id,
            "repetition": repetition,
            "validation_panel": self._validation_case.panel,
            "scenario_instance_id": self._validation_case.scenario_instance_id,
            "source_scenario_id": self._validation_case.source_scenario_id,
            "scenario_id": scenario.scenario_id,
            "category": scenario.category,
            "step": transition.step_index + 1,
            "x_m": "" if local_x is None else f"{local_x:.6f}",
            "y_m": "" if local_y is None else f"{local_y:.6f}",
            "yaw_rad": "" if local_yaw is None else f"{local_yaw:.9f}",
            "goal_x": f"{scenario.goal_x:.6f}",
            "goal_y": f"{scenario.goal_y:.6f}",
            "goal_distance_m": f"{message.goal_distance_m:.6f}",
            "command_v_mps": f"{self._latest_command_v:.6f}",
            "command_omega_radps": f"{self._latest_command_w:.6f}",
            "measured_v_mps": f"{message.linear_velocity_mps:.6f}",
            "measured_omega_radps": f"{message.angular_velocity_radps:.6f}",
            "reward": f"{reward:.8f}",
            "outcome": transition.outcome,
        }
        self._trajectory_sink.write(payload)
        self._scenario_sink(
            scenario.category, "evaluation_trajectory", EVAL_TRAJECTORY_FIELDS
        ).write(payload)

    def _finish_episode(self, outcome: str) -> None:
        assert self._current_episode is not None
        episode = self._current_episode
        scenario = episode.scenario
        self._publish_stop(f"evaluation terminal: {outcome}")
        self._episode_active = False
        episode.outcome = outcome
        total_reward = sum(t.reward for t in episode.transitions)
        repetition = (episode.episode_id - 1) // len(self._cases) + 1
        initial = float(self._initial_goal_distance or 0.0)
        final = float(self._final_goal_distance or initial)
        elapsed = max(0.0, time.monotonic() - self._episode_started_at)
        payload = {
            "evaluation_episode": episode.episode_id,
            "repetition": repetition,
            "validation_panel": self._validation_case.panel,
            "scenario_instance_id": self._validation_case.scenario_instance_id,
            "source_scenario_id": self._validation_case.source_scenario_id,
            "scenario_id": scenario.scenario_id,
            "category": scenario.category,
            "outcome": outcome,
            "steps": episode.length,
            "return": f"{total_reward:.8f}",
            "elapsed_s": f"{elapsed:.6f}",
            "initial_goal_distance_m": f"{initial:.6f}",
            "final_goal_distance_m": f"{final:.6f}",
            "goal_progress_m": f"{initial-final:.6f}",
            "abort_reason": "",
        }
        self._eval_sink.write(payload)
        if self._eval_bound_sink is not None:
            self._eval_bound_sink.write({**self._bound_checkpoint,
                "evaluation_episode": payload["evaluation_episode"], "outcome": payload["outcome"],
                "return": payload["return"], "elapsed_s": payload["elapsed_s"],
                "abort_reason": payload["abort_reason"]})
        self._scenario_sink(scenario.category, "evaluation", EVAL_FIELDS).write(payload)
        self._log(
            "info",
            "evaluation",
            "episode",
            "finished",
            (
                f"episode={episode.episode_id}/{self._maximum_episodes}, repetition={repetition}, "
                f"case={scenario.scenario_id}, outcome={outcome}, steps={episode.length}, "
                f"return={total_reward:.3f}, goal_progress={initial-final:.3f}m"
            ),
        )
        self._emit_episode_feedback(outcome)
        if episode.episode_id >= self._maximum_episodes:
            if self._actor_recorder is not None:
                input_path, output_path = self._actor_recorder.save()
                self._log("info", "evaluation", "actor-recording", "saved", f"samples={self._actor_recorder.sample_count}, input={input_path}, output={output_path}")
            self._log(
                "info",
                "evaluation",
                "held-out",
                "complete",
                "All fixed held-out evaluation episodes are complete; robot remains stopped.",
            )
        self._current_episode = None
        self._current_scenario = None
        self._physical_scenario = None
        self._history.clear()
        self._next_episode_due = time.monotonic() + self._inter_episode_delay

    def _housekeeping_guarded(self) -> None:
        """Record infrastructure/setup failures as ABORTED, never TIMEOUT."""
        try:
            self._housekeeping()
        except Exception as error:
            self._publish_stop("evaluation aborted by operational failure")
            episode_number = self._episode_id if self._current_episode is not None else self._episode_id + 1
            if episode_number > self._episode_id:
                self._episode_id = episode_number
            scenario = (
                self._current_scenario
                or (self._current_episode.scenario if self._current_episode is not None else self._fixed_s8_runtime.spec)
            )
            elapsed = 0.0 if self._current_episode is None else max(
                0.0, time.monotonic() - self._episode_started_at
            )
            reason = f"{type(error).__name__}:{error}"
            payload = {
                "evaluation_episode": episode_number,
                "repetition": episode_number,
                "validation_panel": self._validation_case.panel,
                "scenario_instance_id": self._validation_case.scenario_instance_id,
                "source_scenario_id": self._validation_case.source_scenario_id,
                "scenario_id": scenario.scenario_id,
                "category": scenario.category,
                "outcome": "ABORTED",
                "steps": 0 if self._current_episode is None else self._current_episode.length,
                "return": "",
                "elapsed_s": f"{elapsed:.6f}",
                "initial_goal_distance_m": "",
                "final_goal_distance_m": "",
                "goal_progress_m": "",
                "abort_reason": reason,
            }
            self._eval_sink.write(payload)
            if self._eval_bound_sink is not None:
                self._eval_bound_sink.write({**self._bound_checkpoint,
                    "evaluation_episode": payload["evaluation_episode"], "outcome": payload["outcome"],
                    "return": payload["return"], "elapsed_s": payload["elapsed_s"],
                    "abort_reason": payload["abort_reason"]})
            self._scenario_sink(scenario.category, "evaluation", EVAL_FIELDS).write(payload)
            self._log("error", "evaluation", "operation", "ABORTED", reason)
            self._episode_active = False
            self._reset_pending = False
            self._current_episode = None
            # Stop this single-scenario process. Retrying an uncorrected setup
            # failure would produce duplicate invalid evidence.
            self._next_episode_due = math.inf

    def shutdown(self) -> None:
        if self._terminal_client is not None and not self._terminal_failed:
            self._terminal_fail("evaluation shutdown before episode terminal confirmation")
        self._episode_active = False
        if rclpy.ok():
            self._publish_stop("simulation_09 evaluator shutdown")
        for sink in (self._eval_sink, self._trajectory_sink, self._eval_bound_sink, *self._scenario_sinks.values()):
            try:
                if sink is not None:
                    sink.close()
            except Exception:
                pass
        self._pose_executor.shutdown(wait=False, cancel_futures=True)


def main(args: Optional[list[str]] = None) -> None:
    print("[SYSTEM] Simulation 09 evaluator starting.", flush=True)
    node: Optional[TLD3Simulation09EvaluationNode] = None
    initialized = False
    exit_code = 0
    try:
        rclpy.init(args=args)
        initialized = True
        node = TLD3Simulation09EvaluationNode()
        node._log("info", "process", "executor", "spinning", "Entering rclpy.spin().")
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        print("[SYSTEM] Evaluation shutdown requested.", flush=True)
    except Exception as error:
        exit_code = 1
        trace = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        print(
            f"[ERROR] fatal evaluator error: {type(error).__name__}: {error}\n{trace}",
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
                    f"[ERROR] evaluator destroy failed: {type(error).__name__}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
                exit_code = 1
        if initialized and rclpy.ok():
            rclpy.shutdown()
        print(f"[SYSTEM] Evaluation shutdown complete; exit_code={exit_code}", flush=True)
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
elif __name__ == "tld3_eval_node_sim09":
    # Preserve the legacy installed module identity for callers that patch it.
    import evaluate as _implementation
    sys.modules[__name__] = _implementation
