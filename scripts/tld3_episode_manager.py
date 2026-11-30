#!/usr/bin/env python3
"""Warm-up scenario runner and replay collector for simulation_07.

This is deliberately not the TD3/TLD3 optimizer yet. It creates a controlled
training distribution, drives the robot with a reproducible exploratory behavior
policy, computes immediate rewards, terminates episodes, and stores replay data
without crossing episode boundaries.
"""

from __future__ import annotations

import math
import json
import hashlib
import random
import site
import subprocess
import sys
import threading
import time
import traceback
import xml.etree.ElementTree as ET
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Optional

# Ubuntu installs Gazebo's Python bindings in the system dist-packages tree.
# Keep them available when training is launched from a virtual environment
# that does not inherit system site packages.
_SYSTEM_DIST_PACKAGES = Path("/usr/lib/python3/dist-packages")
if _SYSTEM_DIST_PACKAGES.is_dir():
    site.addsitedir(str(_SYSTEM_DIST_PACKAGES))

try:
    from gz.transport import Node as GazeboTransportNode
except ModuleNotFoundError:
    from gz.transport13 import Node as GazeboTransportNode

try:
    from gz.msgs.boolean_pb2 import Boolean as GazeboBoolean
    from gz.msgs.pose_v_pb2 import Pose_V as GazeboPoseVector
    from gz.msgs.world_control_pb2 import WorldControl as GazeboWorldControl
    from gz.msgs.entity_pb2 import Entity as GazeboEntity
    from gz.msgs.entity_factory_pb2 import EntityFactory as GazeboEntityFactory
except ModuleNotFoundError:
    from gz.msgs10.boolean_pb2 import Boolean as GazeboBoolean
    from gz.msgs10.pose_v_pb2 import Pose_V as GazeboPoseVector
    from gz.msgs10.world_control_pb2 import WorldControl as GazeboWorldControl
    from gz.msgs10.entity_pb2 import Entity as GazeboEntity
    from gz.msgs10.entity_factory_pb2 import EntityFactory as GazeboEntityFactory

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose2D, Twist
from nav_msgs.msg import Odometry
from ros_gz_interfaces.msg import Contacts
from std_msgs.msg import String
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)

from qbot2e_sim.msg import QbotObservation
from episode_readiness_gate import (
    EpisodeReadinessGate,
    ObservationSample as ReadinessObservationSample,
    OdomSample as ReadinessOdomSample,
    ReadinessGateError,
)
from gazebo_scene_pose_verifier import ScenePoseVerificationError, verify_materialized_pose_info
from planner_timing import TrialEvent, encode_trial_event
from s8_runtime_scenario import ApprovedPoolSampler, FixedScenarioSampler, load_s8_runtime_scenario, pool_environment_signature
from training_manager_scenario import ScenarioManager, ScenarioContractError
from sim09_handler_binding import load_binding
from sim09_handler_reset_authority import Sim09HandlerResetAuthority
from sim09_exploration_policy import HeldRandomExplorationPolicy
from core.reward import RewardConfig, compute_reward
from tld3_training_core import (
    EpisodeRecord,
    EpisodeReplayBuffer,
    DynamicPath,
    ObstaclePose,
    ScenarioSampler,
    ScenarioSpec,
    Transition,
    circle_intersects_oriented_box,
    contact_collision_reason,
    contact_matches_collision_geometry,
    nearest_dynamic_distance,
    sample_randomized_spawn,
)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1.0e-12 or not math.isfinite(norm):
        raise ValueError("invalid odometry quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class TLD3EpisodeManager(Node):
    """Run scenario episodes and collect episode-safe replay transitions."""

    def __init__(
        self,
        *,
        node_name: str = "qbot_tld3_episode_manager",
        training_enabled: bool = False,
        runtime_label: Optional[str] = None,
    ) -> None:
        super().__init__(node_name)
        self._runtime_label = runtime_label or (
            "simulation-08" if training_enabled else "simulation-07"
        )
        self._training_enabled = bool(training_enabled)

        self.declare_parameter("world_name", "lab")
        self.declare_parameter("scenario_file", "")
        self.declare_parameter("fixed_s8_scenario_instance_id", "")
        self.declare_parameter("fixed_s8_manifest", "")
        self.declare_parameter("fixed_s8_materialization_index", "")
        self.declare_parameter("fixed_s8_handoff_index", "")
        self.declare_parameter("fixed_s8_world_path", "")
        # Approved-pool mode selects a certified TRAIN_POOL entry through the
        # catalog.  The launch world must be that entry's immutable materialized
        # world; this process never claims to hot-swap Gazebo geometry.
        # Training must opt into the authoritative catalog explicitly.  Its
        # required paths deliberately have no guessed fallback to the legacy
        # YAML sampler.
        self.declare_parameter("approved_pool_enabled", True)
        self.declare_parameter("approved_pool_manifest", "")
        self.declare_parameter("approved_pool_materialization_index", "")
        self.declare_parameter("approved_pool_world_path", "")
        self.declare_parameter("obstacle_count_schedule_enabled", False)
        self.declare_parameter("runtime_preflight_only", False)
        self.declare_parameter("fixed_s8_use_loaded_world_for_first_episode", False)
        self.declare_parameter("handler_reset_authority_enabled", False)
        self.declare_parameter("handler_readiness_only", False)
        self.declare_parameter("handler_scenario_purpose", "PILOT")
        self.declare_parameter("observation_topic", "/qbot2e/observation")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("goal_topic", "/qbot2e/training_goal")
        self.declare_parameter("use_gazebo_world_pose", False)
        self.declare_parameter("world_goal_topic", "/qbot2e/training_goal_world")
        self.declare_parameter("maximum_gazebo_pose_age_s", 0.5)
        self.declare_parameter("odom_origin_topic", "/qbot2e/episode_odom_origin")
        self.declare_parameter("command_topic", "/cmd_vel")
        self.declare_parameter("contact_topic", "/qbot2e/contacts")
        self.declare_parameter("goal_marker_entity", "")
        self.declare_parameter("episode_event_topic", "/qbot2e/episode_event")
        self.declare_parameter("handler_readiness_evidence_enabled", False)
        self.declare_parameter("handler_readiness_evidence_topic", "/qbot2e/scenario_readiness_evidence")
        self.declare_parameter("handler_goal_distance_tolerance_m", 0.35)
        self.declare_parameter("trial_event_topic", "/qbot2e/trial_event")
        self.declare_parameter("controller_name", "tld3")
        self.declare_parameter("success_marker_entity", "success_event_marker")
        self.declare_parameter("collision_marker_entity", "collision_event_marker")
        self.declare_parameter("timeout_marker_entity", "timeout_event_marker")
        self.declare_parameter("terminal_bell_enabled", True)
        self.declare_parameter("robot_entity_name", "qbot2e")
        self.declare_parameter("robot_reset_z_m", 0.01)
        self.declare_parameter("control_rate_hz", 10.0)
        self.declare_parameter("action_hold_steps", 5)
        self.declare_parameter("minimum_linear_speed_mps", 0.05)
        self.declare_parameter("maximum_linear_speed_mps", 0.50)
        self.declare_parameter("maximum_angular_speed_radps", 1.57)
        self.declare_parameter("goal_threshold_m", 0.15)
        self.declare_parameter("reward_goal", 30.0)
        self.declare_parameter("reward_collision", -20.0)
        self.declare_parameter("reward_progress_gain", 15.0)
        self.declare_parameter("reward_mode", "SIMPLE_STATIC_V1")
        self.declare_parameter("laser_critical_distance_m", 0.30)
        self.declare_parameter("laser_safe_distance_m", 0.80)
        self.declare_parameter("laser_maximum_penalty", 1.0)
        self.declare_parameter("reward_timeout", 0.0)
        self.declare_parameter("dynamic_clearance_gain", 0.0)
        self.declare_parameter("dynamic_influence_distance_m", 1.20)
        self.declare_parameter("maximum_episode_steps", 300)
        self.declare_parameter("robot_radius_m", 0.175)
        self.declare_parameter("world_half_extent_m", 2.50)
        self.declare_parameter("obstacle_size_x_m", 1.00)
        self.declare_parameter("obstacle_size_y_m", 0.40)
        self.declare_parameter("scenario_seed", 20260807)
        self.declare_parameter("exploration_seed", 20260807)
        self.declare_parameter("replay_capacity", 100000)
        self.declare_parameter("history_length", 6)
        self.declare_parameter("snapshot_every_episodes", 5)
        self.declare_parameter("snapshot_path", "~/.ros/qbot2e_tld3/simulation_07_replay.npz")
        self.declare_parameter("maximum_episodes", 0)
        self.declare_parameter("reset_settle_s", 1.0)
        self.declare_parameter("reset_odom_tolerance_m", 0.20)
        self.declare_parameter("reset_yaw_tolerance_rad", 0.25)
        self.declare_parameter("dynamic_update_rate_hz", 2.0)
        self.declare_parameter("inter_episode_delay_s", 0.50)
        self.declare_parameter("spawn_position_jitter_m", 0.0)
        self.declare_parameter("spawn_minimum_offset_m", 0.05)
        self.declare_parameter("spawn_sample_attempts", 200)
        self.declare_parameter("world_reset_timeout_ms", 5000)
        self.declare_parameter("world_reset_attempts", 3)
        self.declare_parameter("world_reset_retry_delay_s", 0.50)
        self.declare_parameter("pose_batch_timeout_ms", 4000)
        self.declare_parameter("pose_batch_attempts", 3)
        self.declare_parameter("pose_batch_retry_delay_s", 0.25)

        self._world = str(self.get_parameter("world_name").value)
        self._scenario_file = str(self.get_parameter("scenario_file").value).strip()
        fixed_s8_id = str(self.get_parameter("fixed_s8_scenario_instance_id").value).strip()
        fixed_s8_manifest = str(self.get_parameter("fixed_s8_manifest").value).strip()
        fixed_s8_index = str(self.get_parameter("fixed_s8_materialization_index").value).strip()
        fixed_s8_handoff_index = str(self.get_parameter("fixed_s8_handoff_index").value).strip()
        fixed_s8_world = str(self.get_parameter("fixed_s8_world_path").value).strip()
        approved_pool_enabled = bool(self.get_parameter("approved_pool_enabled").value)
        approved_pool_manifest = str(self.get_parameter("approved_pool_manifest").value).strip()
        approved_pool_index = str(self.get_parameter("approved_pool_materialization_index").value).strip()
        approved_pool_world = str(self.get_parameter("approved_pool_world_path").value).strip()
        obstacle_schedule_enabled = bool(self.get_parameter("obstacle_count_schedule_enabled").value)
        self._runtime_preflight_only = bool(
            self.get_parameter("runtime_preflight_only").value
        )
        self._fixed_s8_use_loaded_world_for_first_episode = bool(
            self.get_parameter("fixed_s8_use_loaded_world_for_first_episode").value
        )
        self._handler_reset_authority_enabled = bool(
            self.get_parameter("handler_reset_authority_enabled").value
        )
        self._handler_readiness_only = bool(
            self.get_parameter("handler_readiness_only").value
        )
        self._handler_scenario_purpose = str(
            self.get_parameter("handler_scenario_purpose").value
        ).strip().upper()
        if self._fixed_s8_use_loaded_world_for_first_episode and not fixed_s8_id:
            raise ValueError(
                "fixed_s8_use_loaded_world_for_first_episode requires fixed-S8 mode"
            )
        self._observation_topic = str(self.get_parameter("observation_topic").value)
        self._odom_topic = str(self.get_parameter("odom_topic").value)
        self._goal_topic = str(self.get_parameter("goal_topic").value)
        self._use_gazebo_world_pose = bool(self.get_parameter("use_gazebo_world_pose").value)
        self._world_goal_topic = str(self.get_parameter("world_goal_topic").value).strip()
        self._maximum_gazebo_pose_age_s = float(self.get_parameter("maximum_gazebo_pose_age_s").value)
        if (self._use_gazebo_world_pose and not self._world_goal_topic) or (
                not math.isfinite(self._maximum_gazebo_pose_age_s) or self._maximum_gazebo_pose_age_s <= 0):
            raise ValueError("Gazebo world pose requires a world goal topic and positive pose freshness limit")
        self._odom_origin_topic = str(self.get_parameter("odom_origin_topic").value)
        self._command_topic = str(self.get_parameter("command_topic").value)
        self._contact_topic = str(self.get_parameter("contact_topic").value)
        self._goal_marker_entity = str(
            self.get_parameter("goal_marker_entity").value
        ).strip()
        self._episode_event_topic = str(self.get_parameter("episode_event_topic").value)
        self._handler_readiness_evidence_enabled = bool(
            self.get_parameter("handler_readiness_evidence_enabled").value
        )
        self._handler_readiness_evidence_topic = str(
            self.get_parameter("handler_readiness_evidence_topic").value
        )
        self._handler_goal_distance_tolerance = float(
            self.get_parameter("handler_goal_distance_tolerance_m").value
        )
        self._trial_event_topic = str(
            self.get_parameter("trial_event_topic").value
        )
        self._controller_name = str(
            self.get_parameter("controller_name").value
        ).strip().lower()
        self._event_marker_entities = {
            "success": str(self.get_parameter("success_marker_entity").value).strip(),
            "collision": str(self.get_parameter("collision_marker_entity").value).strip(),
            "timeout": str(self.get_parameter("timeout_marker_entity").value).strip(),
        }
        self._terminal_bell_enabled = bool(self.get_parameter("terminal_bell_enabled").value)
        self._robot_entity_name = str(self.get_parameter("robot_entity_name").value).strip()
        self._robot_reset_z = float(self.get_parameter("robot_reset_z_m").value)
        self._control_rate = float(self.get_parameter("control_rate_hz").value)
        self._action_hold_steps = int(self.get_parameter("action_hold_steps").value)
        self._v_min = float(self.get_parameter("minimum_linear_speed_mps").value)
        self._v_max = float(self.get_parameter("maximum_linear_speed_mps").value)
        self._w_max = float(self.get_parameter("maximum_angular_speed_radps").value)
        self._goal_threshold = float(self.get_parameter("goal_threshold_m").value)
        self._max_steps = int(self.get_parameter("maximum_episode_steps").value)
        self._robot_radius = float(self.get_parameter("robot_radius_m").value)
        self._world_half_extent = float(self.get_parameter("world_half_extent_m").value)
        self._obstacle_size_x = float(self.get_parameter("obstacle_size_x_m").value)
        self._obstacle_size_y = float(self.get_parameter("obstacle_size_y_m").value)
        self._history_length = int(self.get_parameter("history_length").value)
        self._snapshot_every = int(self.get_parameter("snapshot_every_episodes").value)
        self._snapshot_path = str(self.get_parameter("snapshot_path").value)
        self._maximum_episodes = int(self.get_parameter("maximum_episodes").value)
        self._reset_settle_s = float(self.get_parameter("reset_settle_s").value)
        self._reset_odom_tolerance = float(self.get_parameter("reset_odom_tolerance_m").value)
        self._reset_yaw_tolerance = float(self.get_parameter("reset_yaw_tolerance_rad").value)
        self._dynamic_update_rate = float(self.get_parameter("dynamic_update_rate_hz").value)
        self._inter_episode_delay = float(self.get_parameter("inter_episode_delay_s").value)
        self._spawn_position_jitter = float(
            self.get_parameter("spawn_position_jitter_m").value
        )
        self._spawn_minimum_offset = float(
            self.get_parameter("spawn_minimum_offset_m").value
        )
        self._spawn_sample_attempts = int(
            self.get_parameter("spawn_sample_attempts").value
        )
        self._world_reset_timeout_ms = int(
            self.get_parameter("world_reset_timeout_ms").value
        )
        self._world_reset_attempts = int(
            self.get_parameter("world_reset_attempts").value
        )
        self._world_reset_retry_delay = float(
            self.get_parameter("world_reset_retry_delay_s").value
        )
        self._pose_batch_timeout_ms = int(
            self.get_parameter("pose_batch_timeout_ms").value
        )
        self._pose_batch_attempts = int(
            self.get_parameter("pose_batch_attempts").value
        )
        self._pose_batch_retry_delay = float(
            self.get_parameter("pose_batch_retry_delay_s").value
        )

        if not self._scenario_file and not fixed_s8_id and not approved_pool_enabled:
            raise ValueError("scenario_file parameter is required")
        if approved_pool_enabled and fixed_s8_id:
            raise ValueError("approved_pool_enabled and fixed_s8_scenario_instance_id are mutually exclusive")
        if approved_pool_enabled and not all((approved_pool_manifest, approved_pool_index, approved_pool_world)):
            raise ValueError(
                "approved_pool_enabled requires approved manifest, materialization index, and launch world path"
            )
        if fixed_s8_id and not all((fixed_s8_manifest, fixed_s8_index, fixed_s8_world)):
            raise ValueError(
                "fixed S8 mode requires manifest, materialization index, and launch world path"
            )
        if approved_pool_enabled and self._handler_reset_authority_enabled:
            raise ValueError("approved pool training does not support the fixed-S8 handler reset authority")
        if self._handler_reset_authority_enabled and not all(
            (fixed_s8_id, fixed_s8_manifest, fixed_s8_index, fixed_s8_handoff_index, fixed_s8_world)
        ):
            raise ValueError(
                "handler reset authority requires fixed S8 ID, manifest, handoff index, "
                "materialization index, and launch world"
            )
        if self._handler_reset_authority_enabled and not self._handler_readiness_evidence_enabled:
            raise ValueError("handler reset authority requires handler readiness evidence")
        if self._handler_readiness_only and not self._handler_reset_authority_enabled:
            raise ValueError("handler_readiness_only requires handler reset authority")
        active_eval_handler = (
            self._runtime_label == "simulation-09-eval"
            and self._handler_reset_authority_enabled
            and not self._handler_readiness_only
            and self._handler_scenario_purpose == "EVAL"
        )
        if self._handler_scenario_purpose != "PILOT" and not (
            (self._handler_reset_authority_enabled and self._handler_readiness_only)
            or active_eval_handler
        ):
            raise ValueError(
                "active read-only handler execution is permitted only for simulation-09-eval/EVAL"
            )
        if self._control_rate <= 0.0 or self._action_hold_steps <= 0:
            raise ValueError("control rate and action_hold_steps must be positive")
        if not 0.0 <= self._v_min <= self._v_max:
            raise ValueError("require 0 <= minimum linear speed <= maximum")
        if self._w_max <= 0.0 or self._max_steps <= 0:
            raise ValueError("angular limit and maximum_episode_steps must be positive")
        if not math.isfinite(self._goal_threshold) or self._goal_threshold <= 0.0:
            raise ValueError("goal_threshold_m must be finite and positive")
        if (not math.isfinite(self._handler_goal_distance_tolerance)
                or self._handler_goal_distance_tolerance < 0.0):
            raise ValueError("handler_goal_distance_tolerance_m must be finite and non-negative")
        if self._dynamic_update_rate <= 0.0 or self._reset_settle_s < 0.0:
            raise ValueError("dynamic update rate must be positive and reset settle time non-negative")
        if self._inter_episode_delay < 0.0 or self._spawn_position_jitter < 0.0:
            raise ValueError("episode delay and spawn jitter must be non-negative")
        if self._spawn_minimum_offset < 0.0 or self._spawn_sample_attempts <= 0:
            raise ValueError("spawn minimum offset must be non-negative and attempts positive")
        if (
            self._spawn_position_jitter > 0.0
            and self._spawn_minimum_offset >= math.sqrt(2.0) * self._spawn_position_jitter
        ):
            raise ValueError("spawn_minimum_offset_m exceeds the sampled spawn region")
        if self._world_reset_timeout_ms <= 0 or self._world_reset_attempts <= 0:
            raise ValueError("world reset timeout and attempts must be positive")
        if self._world_reset_retry_delay < 0.0:
            raise ValueError("world reset retry delay must be non-negative")
        if self._pose_batch_timeout_ms <= 0 or self._pose_batch_attempts <= 0:
            raise ValueError("pose-batch timeout and attempts must be positive")
        if self._pose_batch_retry_delay < 0.0:
            raise ValueError("pose-batch retry delay must be non-negative")

        # One persistent Gazebo Transport client serves every world-control and
        # pose-vector request for the lifetime of this training process.
        self._gz_transport_node = GazeboTransportNode()
        self._gz_request_lock = threading.Lock()
        self._gazebo_pose_condition = threading.Condition()
        self._latest_gazebo_pose_vector: Optional[GazeboPoseVector] = None
        self._latest_gazebo_pose_receipt_ns = 0

        reward_config = RewardConfig(
            reward_mode=str(self.get_parameter("reward_mode").value),
            goal_reward=float(self.get_parameter("reward_goal").value),
            collision_reward=float(self.get_parameter("reward_collision").value),
            progress_gain=float(self.get_parameter("reward_progress_gain").value),
            timeout_reward=float(self.get_parameter("reward_timeout").value),
            laser_critical_distance_m=float(self.get_parameter("laser_critical_distance_m").value),
            laser_safe_distance_m=float(self.get_parameter("laser_safe_distance_m").value),
            laser_maximum_penalty=float(self.get_parameter("laser_maximum_penalty").value),
            dynamic_clearance_gain=float(self.get_parameter("dynamic_clearance_gain").value),
            dynamic_influence_distance_m=float(
                self.get_parameter("dynamic_influence_distance_m").value
            ),
        )
        reward_config.validate()
        self._reward_config = reward_config

        scenario_seed = int(self.get_parameter("scenario_seed").value)
        self._scenario_seed = scenario_seed
        exploration_seed = int(self.get_parameter("exploration_seed").value)
        self._fixed_s8_runtime = None
        self._handler_reset_authority: Optional[Sim09HandlerResetAuthority] = None
        self._handler_scenario_ready = None
        if approved_pool_enabled:
            try:
                manager = ScenarioManager(
                    Path(approved_pool_manifest), Path(approved_pool_index)
                )
                sampler = ApprovedPoolSampler(Path(approved_pool_manifest), Path(approved_pool_index),
                                              scenario_seed, obstacle_schedule_enabled=obstacle_schedule_enabled)
                selected = manager.select_train(seed=scenario_seed,
                    allowed_ids=sampler.scheduled_ids(0) if obstacle_schedule_enabled else None)
                selected_id = str(selected["scenario_instance_id"])
                self._fixed_s8_runtime = load_s8_runtime_scenario(
                    manifest_path=Path(approved_pool_manifest),
                    materialization_index_path=Path(approved_pool_index),
                    scenario_instance_id=selected_id,
                    expected_world_path=Path(approved_pool_world),
                    require_contact_system=True,
                )
            except (OSError, KeyError, ScenarioContractError, ValueError) as exc:
                raise ValueError(f"approved TRAIN_POOL selection failed: {exc}") from exc
            self._scenario_sampler = sampler
            self._approved_pool_selection = {
                "scenario_instance_id": self._fixed_s8_runtime.scenario_instance_id,
                "configuration_hash": self._fixed_s8_runtime.configuration_hash,
                "catalog_hash": self._fixed_s8_runtime.catalog_sha256,
                "partition": "TRAIN_POOL",
                "selection_seed": scenario_seed,
            }
        elif fixed_s8_id:
            if self._handler_reset_authority_enabled:
                binding = load_binding(
                    manifest_path=Path(fixed_s8_manifest),
                    handoff_index_path=Path(fixed_s8_handoff_index),
                    materialization_index_path=Path(fixed_s8_index),
                    scenario_instance_id=fixed_s8_id,
                    purpose=self._handler_scenario_purpose,
                    expected_world_path=Path(fixed_s8_world),
                    require_contact_system=not self._handler_readiness_only,
                )
                self._fixed_s8_runtime = binding.runtime
                self._handler_reset_authority = Sim09HandlerResetAuthority(binding)
            else:
                self._fixed_s8_runtime = load_s8_runtime_scenario(
                    manifest_path=Path(fixed_s8_manifest),
                    materialization_index_path=Path(fixed_s8_index),
                    scenario_instance_id=fixed_s8_id,
                    expected_world_path=Path(fixed_s8_world),
                )
            self._scenario_sampler = FixedScenarioSampler(self._fixed_s8_runtime.spec)
        else:
            self._scenario_sampler = ScenarioSampler(self._scenario_file, scenario_seed)
        if not approved_pool_enabled:
            self._approved_pool_selection = None
        self._spawn_rng = random.Random(scenario_seed ^ 0x51A09)
        self._collection_exploration_policy = HeldRandomExplorationPolicy(
            seed=exploration_seed,
            minimum_linear_normalized=self._v_min / self._v_max,
            action_hold_steps=self._action_hold_steps)
        self._replay = EpisodeReplayBuffer(
            int(self.get_parameter("replay_capacity").value)
        )
        if self._handler_reset_authority is not None or approved_pool_enabled or self._use_gazebo_world_pose:
            self._gz_transport_node.subscribe(
                GazeboPoseVector,
                f"/world/{self._world}/pose/info",
                self._on_gazebo_pose_info,
            )

        goal_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._goal_publisher = self.create_publisher(Point, self._goal_topic, goal_qos)
        self._world_goal_publisher = (
            self.create_publisher(Point, self._world_goal_topic, goal_qos)
            if self._use_gazebo_world_pose else None
        )
        self._odom_origin_publisher = self.create_publisher(Pose2D, self._odom_origin_topic, goal_qos)
        self._episode_event_publisher = self.create_publisher(
            String, self._episode_event_topic, goal_qos
        )
        self._handler_readiness_publisher = self.create_publisher(
            String, self._handler_readiness_evidence_topic, goal_qos
        )
        self._trial_event_publisher = self.create_publisher(
            String, self._trial_event_topic, goal_qos
        )
        self._command_publisher = self.create_publisher(Twist, self._command_topic, 10)
        self._contact_collision_reason: Optional[str] = None
        self._contact_receipt_monotonic_ns: Optional[int] = None
        self._stale_contact_log_last: dict[str, float] = {}
        self._observation_subscription = self.create_subscription(
            QbotObservation,
            self._observation_topic,
            self._on_observation_guarded,
            10,
        )
        self._odom_subscription = self.create_subscription(
            Odometry,
            self._odom_topic,
            self._on_odom_guarded,
            qos_profile_sensor_data,
        )
        self._contact_subscription = self.create_subscription(
            Contacts,
            self._contact_topic,
            self._on_contact_guarded,
            qos_profile_sensor_data,
        )

        self._housekeeping_timer = None
        self._dynamic_timer = None
        if not self._runtime_preflight_only:
            self._housekeeping_timer = self.create_timer(0.10, self._housekeeping_guarded)
            self._dynamic_timer = self.create_timer(
                1.0 / self._dynamic_update_rate,
                self._dynamic_update_guarded,
            )
        # Dynamic and terminal-marker transactions remain asynchronous, but
        # share the persistent transport node created above.
        self._pose_executor = ThreadPoolExecutor(max_workers=1)
        self._dynamic_future: Optional[Future] = None
        self._feedback_future: Optional[Future] = None

        self._latest_observation: Optional[QbotObservation] = None
        self._latest_observation_receipt: Optional[float] = None
        self._odom_x: Optional[float] = None
        self._odom_y: Optional[float] = None
        self._odom_yaw: Optional[float] = None
        self._latest_odom_receipt: Optional[float] = None
        # Raw DiffDrive odometry is continuous wheel-integrated odometry.
        # Each simulation episode gets its own local origin after the robot is
        # physically reset in Gazebo.
        self._odom_origin_x: Optional[float] = None
        self._odom_origin_y: Optional[float] = None
        self._odom_origin_yaw: Optional[float] = None

        self._episode_id = 0
        self._current_scenario: Optional[ScenarioSpec] = None
        self._physical_scenario: Optional[ScenarioSpec] = None
        self._current_episode: Optional[EpisodeRecord] = None
        self._episode_active = False
        self._reset_pending = False
        self._reset_requested_at = 0.0
        self._settle_deadline = 0.0
        self._reset_warning_last = 0.0
        self._reset_goal_published_at = 0.0
        self._handler_reset_generation = 0
        self._handler_readiness_gate = (
            EpisodeReadinessGate(
                odom_tolerance_m=self._reset_odom_tolerance,
                yaw_tolerance_rad=self._reset_yaw_tolerance,
                goal_distance_tolerance_m=self._handler_goal_distance_tolerance,
            ) if self._handler_readiness_evidence_enabled else None
        )
        self._handler_observation_gate_diag_logged = False
        self._next_episode_due = time.monotonic() + 1.0
        self._episode_started_at = 0.0
        self._dynamic_xy: Optional[tuple[float, float]] = None
        self._spawn_x = 0.0
        self._spawn_y = 0.0
        self._last_collision_reason: Optional[str] = None

        self._previous_state: Optional[np.ndarray] = None
        self._previous_goal_distance: Optional[float] = None
        self._previous_dynamic_distance: Optional[float] = None
        self._previous_action: Optional[np.ndarray] = None

        self._log(
            "info",
            "startup",
            self._runtime_label,
            "ready",
            (
                f"scenario_file={self._scenario_file}, categories="
                f"{','.join(self._scenario_sampler.categories)}, "
                f"control={self._control_rate:.1f}Hz, H={self._history_length}, "
                f"replay_capacity={self._replay.capacity}"
            ),
        )
        if self._fixed_s8_runtime is not None:
            self._log(
                "info", "startup", "fixed-s8", "validated",
                (
                    f"source_id={self._fixed_s8_runtime.source_scenario_id}, "
                    f"instance_id={self._fixed_s8_runtime.scenario_instance_id}, "
                    f"configuration_hash={self._fixed_s8_runtime.configuration_hash}, "
                    f"world_sha256={self._fixed_s8_runtime.world_sha256}, "
                    f"preflight_only={self._runtime_preflight_only}"
                ),
            )
        if self._approved_pool_selection is not None:
            self._log(
                "info", "startup", "approved-pool", "selected",
                (
                    f"instance_id={self._approved_pool_selection['scenario_instance_id']}, "
                    f"configuration_hash={self._approved_pool_selection['configuration_hash']}, "
                    f"catalog_hash={self._approved_pool_selection['catalog_hash']}, "
                    f"seed={self._approved_pool_selection['selection_seed']}; "
                    "legacy scenario_file selection is disabled"
                ),
            )
        if self._handler_reset_authority is not None:
            self._log(
                "info", "startup", "scenario-handler", "single-authority",
                "fixed approved scene resets and readiness are owned by the Scenario Handler adapter; legacy sampling and pose batch are disabled",
            )
        if not self._training_enabled:
            self._log(
                "warning",
                "training",
                "optimizer",
                "disabled",
                "This stage collects warm-up replay only; TD3/TLD3 parameter updates are not running.",
            )

    def _log(self, level: str, subsystem: str, channel: str, event: str, message: str) -> None:
        if "eval" in self._runtime_label.lower():
            category = "EVALUATION"
        elif self._training_enabled:
            category = "TRAINING"
        else:
            category = "EPISODE"
        text = f"[{category}][{event.upper()}] {message}"
        logger = self.get_logger()
        if level == "debug":
            logger.debug(text)
        elif level == "info":
            logger.info(text)
        elif level in {"warning", "warn"}:
            logger.warning(text)
        elif level == "error":
            logger.error(text)
        elif level in {"fatal", "critical"}:
            logger.fatal(text)
        else:
            logger.error(f"[{category}][ERROR] unknown level={level}: {message}")

    def _log_exception(self, channel: str, error: BaseException) -> None:
        trace = " | ".join(
            line.strip()
            for line in traceback.format_exception(type(error), error, error.__traceback__)
            if line.strip()
        )
        self._log(
            "error",
            "process",
            channel,
            "exception",
            f"{type(error).__name__}: {error}; traceback={trace}",
        )

    def _on_odom_guarded(self, message: Odometry) -> None:
        try:
            p = message.pose.pose.position
            q = message.pose.pose.orientation
            values = [float(p.x), float(p.y), float(q.x), float(q.y), float(q.z), float(q.w)]
            if not all(math.isfinite(v) for v in values):
                raise ValueError("non-finite odometry")
            self._odom_x = values[0]
            self._odom_y = values[1]
            self._odom_yaw = yaw_from_quaternion(*values[2:])
            self._latest_odom_receipt = time.monotonic()
            self._record_handler_odom(message, self._latest_odom_receipt)
        except Exception as error:
            self._log_exception("odom-callback", error)

    def _on_gazebo_pose_info(self, message: GazeboPoseVector) -> None:
        """Keep one independently delivered Gazebo scene snapshot."""
        with self._gazebo_pose_condition:
            self._latest_gazebo_pose_vector = message
            self._latest_gazebo_pose_receipt_ns = time.monotonic_ns()
            self._gazebo_pose_condition.notify_all()

    def _on_observation_guarded(self, message: QbotObservation) -> None:
        try:
            self._on_observation(message)
        except Exception as error:
            self._log_exception("observation-callback", error)
            self._publish_stop("observation callback failure")

    def _on_contact_guarded(self, message: Contacts) -> None:
        try:
            self._on_contact(message)
        except Exception as error:
            self._log_exception("contact-callback", error)
            terminal_fail = getattr(self, "_terminal_fail", None)
            if getattr(self, "_training_dynamic_pose_buffer", None) is not None and callable(terminal_fail):
                terminal_fail(f"dynamic contact evidence failure: {type(error).__name__}: {error}")
            else:
                self._publish_stop("contact callback failure")

    def _on_contact(self, message: Contacts) -> None:
        # Reject startup and previous-episode traffic. Reset-pending or active
        # state is the causal window in which physical contact is meaningful.
        if not (self._reset_pending or self._episode_active) or not message.contacts:
            return
        base = f"{self._robot_entity_name}::base_link::base_collision"
        reason = contact_collision_reason(
            (
                (contact.collision1.name, contact.collision2.name)
                for contact in message.contacts
            ),
            robot_base_collision=base,
        )
        if reason is None:
            return
        # Moving-box episodes use the same time-aligned pose buffer as the
        # expert authority. Gazebo contact remains the collision authority;
        # stale static start geometry must not veto a moving-box contact.
        dynamic_buffer = getattr(self, "_training_dynamic_pose_buffer", None)
        dynamic_contact = (dynamic_buffer is not None and
                           contact_matches_collision_geometry(
                               reason, f"obstacle:{dynamic_buffer.obstacle_name}"))
        if dynamic_contact:
            stamp = int(message.header.stamp.sec) * 1_000_000_000 + int(message.header.stamp.nanosec)
            if stamp <= 0:
                raise RuntimeError("moving-box contact lacks a valid source timestamp")
            if dynamic_buffer.match(stamp) is None:
                if getattr(self, "_pending_dynamic_contact", None) is None:
                    self._pending_dynamic_contact = message
                    self._pending_dynamic_contact_deadline = time.monotonic() + self._terminal_timeout_s
                    self._publish_stop("moving-box contact awaiting synchronized pose")
                return
            geometry_reason = f"obstacle:{dynamic_buffer.obstacle_name}"
        else:
            geometry_reason = self._collision_geometry_reason_now()
        if not contact_matches_collision_geometry(reason, geometry_reason):
            now = time.monotonic()
            if now - self._stale_contact_log_last.get(reason, -math.inf) >= 1.0:
                self._stale_contact_log_last[reason] = now
                self._log(
                    "warning", "collision", "contact", "stale-ignored",
                    f"reported={reason}; current_geometry={geometry_reason}",
                )
            return
        # Gazebo publishes the same persistent contact on every physics tick.
        # Keep the first receipt as the collision evidence and publish the
        # immediate stop once; repeated identical messages must not flood logs
        # or command traffic while a terminal transition is being closed.
        if self._contact_collision_reason == reason:
            return
        self._contact_collision_reason = reason
        self._contact_receipt_monotonic_ns = time.monotonic_ns()
        # Safety stop is immediate. The next observation closes the transition
        # using the unchanged collision reward and terminal precedence.
        self._publish_stop("physical contact detected")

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

        if self._previous_state is None or self._previous_action is None:
            self._previous_state = vector.copy()
            self._previous_goal_distance = current_goal_distance
            self._previous_dynamic_distance = self._current_dynamic_distance()
            self._previous_action = self._choose_and_publish_action(message)
            return

        assert self._previous_goal_distance is not None
        step_index = len(self._current_episode.transitions)
        collision_reason = self._collision_reason_now()
        collision = collision_reason is not None
        self._last_collision_reason = collision_reason
        # A pose that is simultaneously inside the goal radius and colliding
        # is a collision, never a successful terminal state.
        success = current_goal_distance <= self._goal_threshold and not collision
        timeout = (step_index + 1) >= self._max_steps and not success and not collision
        episode_done = success or collision or timeout
        bootstrap_terminal = success or collision
        outcome = (
            "success" if success else "collision" if collision else "timeout" if timeout else "running"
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
            done=bootstrap_terminal,
            outcome=outcome,
            episode_id=self._current_episode.episode_id,
            scenario_id=self._current_episode.scenario.scenario_id,
            scenario_category=self._current_episode.scenario.category,
            step_index=step_index,
        )
        transition.validate()
        self._current_episode.transitions.append(transition)

        if step_index == 0 or (step_index + 1) % 25 == 0 or episode_done:
            self._log(
                "info",
                "replay",
                "transition",
                "stored",
                (
                    f"episode={self._current_episode.episode_id}, step={step_index + 1}, "
                    f"category={self._current_episode.scenario.category}, reward={reward.total:.3f}, "
                    f"progress={reward.progress:.3f}, dynamic={reward.dynamic_clearance:.3f}, "
                    f"goal_distance={current_goal_distance:.3f}m, bootstrap_terminal={bootstrap_terminal}, outcome={outcome}"
                ),
            )

        if episode_done:
            self._finish_episode(outcome)
            return

        self._previous_state = vector.copy()
        self._previous_goal_distance = current_goal_distance
        self._previous_dynamic_distance = current_dynamic_distance
        self._previous_action = self._choose_and_publish_action(message)

    def _choose_and_publish_action(self, observation: QbotObservation) -> np.ndarray:
        sampled = self._collection_exploration_policy.choose(
            float(observation.goal_angle_normalized))
        action = np.asarray(sampled.normalized, dtype=np.float32)
        command = Twist()
        command.linear.x = float(action[0] * self._v_max)
        command.angular.z = float(action[1] * self._w_max)
        self._command_publisher.publish(command)
        return action

    def _publish_stop(self, reason: str) -> None:
        self._command_publisher.publish(Twist())
        self._log("warning", "safety", "cmd-vel", "stop", reason)

    def _episode_local_pose(self) -> Optional[tuple[float, float, float]]:
        """Return the robot pose in the scenario frame using the selected source."""
        if self._use_gazebo_world_pose:
            if self._physical_scenario is None:
                return None
            with self._gazebo_pose_condition:
                vector = self._latest_gazebo_pose_vector
                receipt_ns = self._latest_gazebo_pose_receipt_ns
                if (vector is None or receipt_ns <= int(self._reset_requested_at * 1_000_000_000) or
                        time.monotonic_ns() - receipt_ns > int(self._maximum_gazebo_pose_age_s * 1_000_000_000)):
                    return None
                matches = [pose for pose in vector.pose if pose.name == self._robot_entity_name]
                if len(matches) != 1:
                    return None
                pose = matches[0]
                x, y = float(pose.position.x), float(pose.position.y)
                q = pose.orientation
                yaw = yaw_from_quaternion(float(q.x), float(q.y), float(q.z), float(q.w))
            if not math.isfinite(x) or not math.isfinite(y):
                return None
            start_yaw = self._physical_scenario.initial_yaw
            dx, dy = x - self._spawn_x, y - self._spawn_y
            c, s = math.cos(start_yaw), math.sin(start_yaw)
            return (c * dx + s * dy, -s * dx + c * dy,
                    math.atan2(math.sin(yaw - start_yaw), math.cos(yaw - start_yaw)))
        if (
            self._odom_x is None
            or self._odom_y is None
            or self._odom_yaw is None
            or self._odom_origin_x is None
            or self._odom_origin_y is None
            or self._odom_origin_yaw is None
        ):
            return None
        dx = self._odom_x - self._odom_origin_x
        dy = self._odom_y - self._odom_origin_y
        c = math.cos(self._odom_origin_yaw)
        s = math.sin(self._odom_origin_yaw)
        x_local = c * dx + s * dy
        y_local = -s * dx + c * dy
        yaw_local = math.atan2(
            math.sin(self._odom_yaw - self._odom_origin_yaw),
            math.cos(self._odom_yaw - self._odom_origin_yaw),
        )
        return x_local, y_local, yaw_local

    def _current_dynamic_distance(self) -> Optional[float]:
        if (
            self._current_scenario is None
            or self._odom_x is None
            or self._odom_y is None
        ):
            return None
        local_pose = self._episode_local_pose()
        if local_pose is None:
            return None
        return nearest_dynamic_distance(
            local_pose[0],
            local_pose[1],
            self._current_scenario,
            self._dynamic_xy,
        )

    def _episode_local_to_world(self, x: float, y: float) -> tuple[float, float]:
        """Map an episode-local point through the sampled physical start pose."""
        yaw = (
            0.0
            if self._physical_scenario is None
            else self._physical_scenario.initial_yaw
        )
        c = math.cos(yaw)
        s = math.sin(yaw)
        return (
            self._spawn_x + c * x - s * y,
            self._spawn_y + s * x + c * y,
        )

    def _collision_reason_now(self) -> Optional[str]:
        geometry_reason = self._collision_geometry_reason_now()
        if self._contact_collision_reason is None:
            return geometry_reason
        if contact_matches_collision_geometry(self._contact_collision_reason, geometry_reason):
            return self._contact_collision_reason
        # The robot or scene has moved since receipt; do not preserve a stale
        # contact as a terminal cause for the new pose.
        self._contact_collision_reason = None
        self._contact_receipt_monotonic_ns = None
        return geometry_reason

    def _collision_geometry_reason_now(self) -> Optional[str]:
        if (
            self._current_scenario is None
            or self._odom_x is None
            or self._odom_y is None
        ):
            return None

        local_pose = self._episode_local_pose()
        if local_pose is None:
            return None
        x, y, _ = local_pose
        world_x, world_y = self._episode_local_to_world(x, y)
        if world_x + self._robot_radius >= self._world_half_extent:
            return "boundary:east"
        if world_x - self._robot_radius <= -self._world_half_extent:
            return "boundary:west"
        if world_y + self._robot_radius >= self._world_half_extent:
            return "boundary:north"
        if world_y - self._robot_radius <= -self._world_half_extent:
            return "boundary:south"

        for obstacle in self._current_scenario.obstacles:
            test_pose = obstacle
            if (
                self._current_scenario.dynamic is not None
                and obstacle.name == self._current_scenario.dynamic.obstacle
                and self._dynamic_xy is not None
            ):
                test_pose = ObstaclePose(
                    obstacle.name,
                    self._dynamic_xy[0],
                    self._dynamic_xy[1],
                    obstacle.yaw,
                    obstacle.footprint,
                )
            footprint = test_pose.footprint
            if not footprint:
                tests = ((test_pose.x, test_pose.y, test_pose.yaw, self._obstacle_size_x, self._obstacle_size_y),)
            else:
                c = math.cos(test_pose.yaw)
                s = math.sin(test_pose.yaw)
                tests = tuple(
                    (
                        test_pose.x + c * box.x - s * box.y,
                        test_pose.y + s * box.x + c * box.y,
                        test_pose.yaw + box.yaw,
                        box.size_x,
                        box.size_y,
                    )
                    for box in footprint
                )
            for box_x, box_y, box_yaw, size_x, size_y in tests:
                if circle_intersects_oriented_box(
                    circle_x=x,
                    circle_y=y,
                    circle_radius=self._robot_radius,
                    box_x=box_x,
                    box_y=box_y,
                    box_yaw=box_yaw,
                    box_size_x=size_x,
                    box_size_y=size_y,
                ):
                    return f"obstacle:{test_pose.name}"
        return None

    def _collision_now(self) -> bool:
        """Compatibility wrapper for older training/evaluation nodes."""
        return self._collision_reason_now() is not None

    def _housekeeping_guarded(self) -> None:
        try:
            self._housekeeping()
        except Exception as error:
            self._log_exception("housekeeping", error)
            self._publish_stop("housekeeping failure")
            self._episode_active = False
            self._reset_pending = False
            self._next_episode_due = (math.inf if getattr(self, "_pool_switch_failed", False)
                                      else time.monotonic() + 1.0)

    def _housekeeping(self) -> None:
        now = time.monotonic()

        if self._maximum_episodes > 0 and self._episode_id >= self._maximum_episodes:
            return

        if not self._episode_active and not self._reset_pending and now >= self._next_episode_due:
            self._begin_episode_reset()
            return

        if not self._reset_pending or now < self._settle_deadline:
            return

        odom_waiting = (self._latest_odom_receipt is None or
                        self._latest_odom_receipt <= self._reset_requested_at)
        # In world-pose mode the observation node deliberately waits for the
        # episode goal and origin. Publish those references after fresh odom;
        # requiring an observation first would create a startup deadlock.
        initial_observation_waiting = (
            not self._use_gazebo_world_pose and
            (self._latest_observation_receipt is None or
             self._latest_observation_receipt <= self._reset_requested_at or
             self._latest_observation is None)
        )
        if odom_waiting or initial_observation_waiting:
            self._periodic_reset_wait("waiting for post-reset odom and observation")
            return

        assert self._odom_x is not None and self._odom_y is not None and self._odom_yaw is not None
        assert self._current_scenario is not None

        # Gazebo DiffDrive publishes wheel-integrated odometry. A physical model
        # reset / teleport does not imply raw /odom == (0, 0, 0). Capture the
        # first fresh, settled post-reset odometry as this episode's origin.
        if self._odom_origin_x is None:
            gate = getattr(self, "_handler_readiness_gate", None)
            if gate is not None:
                try:
                    gate.set_origin_from_latest_odom()
                except ReadinessGateError as error:
                    self._periodic_reset_wait(f"handler odom origin gate: {error}")
                    return
            self._odom_origin_x = self._odom_x
            self._odom_origin_y = self._odom_y
            self._odom_origin_yaw = self._odom_yaw
            self._log(
                "info",
                "episode",
                "reset",
                "odom-origin",
                (
                    f"captured fresh raw odom origin x={self._odom_origin_x:.3f}, "
                    f"y={self._odom_origin_y:.3f}, yaw={self._odom_origin_yaw:.3f}; "
                    "episode-local pose is now (0,0,0)"
                ),
            )
            # Restore the OLD goal-state semantics: the goal topic carries
            # scenario coordinates directly. Publish the odometry origin
            # separately so qbot_observation can rebase the robot pose instead
            # of translating/rotating the goal.
            self._publish_odom_origin()
            self._publish_goal(self._current_scenario)
            self._reset_goal_published_at = time.monotonic()
            self._record_handler_goal(self._current_scenario, self._reset_goal_published_at)
            return

        local_pose = self._episode_local_pose()
        if local_pose is None:
            self._periodic_reset_wait("waiting for fresh robot pose in the selected frame")
            return
        reset_pose_ok = (
            abs(local_pose[0]) <= self._reset_odom_tolerance
            and abs(local_pose[1]) <= self._reset_odom_tolerance
            and abs(local_pose[2]) <= self._reset_yaw_tolerance
        )
        if not reset_pose_ok:
            self._periodic_reset_wait(
                f"episode-local pose moved during reset: x={local_pose[0]:.3f}, "
                f"y={local_pose[1]:.3f}, yaw={local_pose[2]:.3f}"
            )
            return

        # The observation must be newer than the episode-frame + goal publication,
        # otherwise it may still contain the previous episode's frame or goal.
        if (self._latest_observation is None or self._latest_observation_receipt is None or
                self._latest_observation_receipt <= self._reset_goal_published_at):
            self._periodic_reset_wait("waiting for observation after episode origin + goal publication")
            return

        expected_goal_distance = math.hypot(
            self._current_scenario.goal_x, self._current_scenario.goal_y
        )
        reported = float(self._latest_observation.goal_distance_m)
        if abs(reported - expected_goal_distance) > 0.35:
            self._periodic_reset_wait(
                f"goal update not reflected yet: reported={reported:.3f}m, expected≈{expected_goal_distance:.3f}m"
            )
            self._publish_odom_origin()
            self._publish_goal(self._current_scenario)
            self._reset_goal_published_at = time.monotonic()
            self._record_handler_goal(self._current_scenario, self._reset_goal_published_at)
            return

        if not self._emit_handler_readiness_evidence():
            return
        if self._handler_readiness_only:
            self._publish_stop("handler readiness-only verification complete")
            self._reset_pending = False
            self._next_episode_due = math.inf
            self._publish_episode_status("handler_readiness_complete no_episode_started")
            self._log(
                "info", "episode", "scenario-handler", "readiness-only-complete",
                "ScenarioReady verified; episode activation, action, replay, and training remain disabled",
            )
            return
        self._activate_episode()

    def _periodic_reset_wait(self, message: str) -> None:
        now = time.monotonic()
        if now - self._reset_warning_last >= 1.0:
            self._reset_warning_last = now
            self._log("warning", "episode", "reset", "waiting", message)

    def _sample_training_scenario(self) -> ScenarioSpec:
        """Return the next training scenario. Simulation_08 overrides this for curriculum sampling."""
        return self._scenario_sampler.sample_training()

    def _wait_pool_entities(self, names: set[str], present: bool, after_ns: int) -> None:
        deadline = time.monotonic() + self._pose_batch_timeout_ms / 1000.0
        with self._gazebo_pose_condition:
            while True:
                vector = self._latest_gazebo_pose_vector
                if vector is not None and self._latest_gazebo_pose_receipt_ns > after_ns:
                    observed = {p.name for p in vector.pose}
                    if (names <= observed) if present else not (names & observed):
                        return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Scene switch entities present={present}: {sorted(names)}")
                self._gazebo_pose_condition.wait(remaining)

    def _request_pool_entity_change(self, *, name: str, present: bool,
                                    request: object, request_type: type) -> None:
        """Resolve a lost service reply using a fresh observed entity state."""
        started_ns = time.monotonic_ns()
        service = f"/world/{self._world}/{'create' if present else 'remove'}"
        try:
            self._request_transport(service=service, request=request,
                                    request_type=request_type,
                                    timeout_ms=self._pose_batch_timeout_ms)
        except TimeoutError as error:
            try:
                self._wait_pool_entities({name}, present, started_ns)
            except TimeoutError as observation_error:
                raise TimeoutError(
                    f"{service} timed out and fresh Gazebo state did not confirm "
                    f"entity {name} present={present}"
                ) from observation_error
            self._log(
                "warning", "scenario", "pool", "service-reply-lost",
                f"{service} timed out ({error}); fresh Gazebo state confirmed "
                f"entity={name} present={present}",
            )

    def _install_pool_scene(self) -> None:
        """Replace certified obstacle models while keeping the GUI/world alive."""
        sampler = self._scenario_sampler
        if not isinstance(sampler, ApprovedPoolSampler):
            return
        selected = sampler.current
        assert selected is not None and self._fixed_s8_runtime is not None
        previous = self._fixed_s8_runtime
        if previous.scenario_instance_id == selected.scenario_instance_id:
            if (previous.configuration_hash != selected.configuration_hash
                    or previous.world_sha256 != selected.world_sha256):
                raise ValueError("Repeated pool scenario identity has conflicting certified assets")
            # The launch world is the seed-selected bootstrap scene. When the
            # first shuffled draw is that same immutable scene, its entities
            # are already loaded and verified; removing/recreating them adds no
            # change and can time out in Gazebo Transport.
            self._approved_pool_selection = {
                "scenario_instance_id": selected.scenario_instance_id,
                "configuration_hash": selected.configuration_hash,
                "catalog_hash": selected.catalog_sha256,
                "partition": "TRAIN_POOL",
                "selection_seed": sampler.seed,
                "draw_index": sampler.draw_index,
            }
            self._log("info", "scenario", "pool", "already-loaded",
                      f"instance_id={selected.scenario_instance_id}; draw_index={sampler.draw_index}")
            return
        if pool_environment_signature(previous) != pool_environment_signature(selected):
            self._pool_switch_failed = True
            raise ValueError("Pool worlds differ beyond obstacle/start/goal configuration")
        old_names = {o.name for o in previous.spec.obstacles}
        new_names = {o.name for o in selected.spec.obstacles}
        tree = ET.parse(selected.world_path)
        models = {m.get("name"): m for m in tree.getroot().find("world").findall("model")}
        if not new_names <= models.keys():
            raise ValueError("Selected certified world lacks obstacle models")
        # The launch world is only a bootstrap asset. Its obstacle count may
        # differ from the first randomized catalog draw, so remove exactly the
        # obstacle entities Gazebo currently reports as loaded.
        latest = self._latest_gazebo_pose_vector
        observed = set() if latest is None else {p.name for p in latest.pose}
        old_names &= observed
        # A partial mutation cannot safely be retried as if the old scene were intact.
        try:
            started = time.monotonic_ns()
            for name in sorted(old_names):
                self._log(
                    "info", "scenario", "pool", "remove-obstacle-started",
                    f"instance_id={previous.scenario_instance_id}; obstacle={name}",
                )
                request = GazeboEntity(name=name, type=GazeboEntity.MODEL)
                self._request_pool_entity_change(name=name, present=False,
                    request=request, request_type=GazeboEntity)
            self._wait_pool_entities(old_names, False, started)
            started = time.monotonic_ns()
            for name in sorted(new_names):
                sdf = ET.Element("sdf", {"version": "1.9"})
                sdf.append(models[name])
                request = GazeboEntityFactory(sdf=ET.tostring(sdf, encoding="unicode"), allow_renaming=False)
                self._request_pool_entity_change(name=name, present=True,
                    request=request, request_type=GazeboEntityFactory)
            self._wait_pool_entities(new_names, True, started)
        except Exception:
            self._pool_switch_failed = True
            raise
        self._fixed_s8_runtime = selected
        self._approved_pool_selection = {
            "scenario_instance_id": selected.scenario_instance_id,
            "configuration_hash": selected.configuration_hash,
            "catalog_hash": selected.catalog_sha256, "partition": "TRAIN_POOL",
            "selection_seed": sampler.seed, "draw_index": sampler.draw_index,
        }

    def _verify_pool_poses(self, after_ns: int) -> None:
        if not isinstance(self._scenario_sampler, ApprovedPoolSampler):
            return
        runtime = self._fixed_s8_runtime
        assert runtime is not None
        manifest = json.loads(Path(runtime.materialization_manifest_path).read_text())
        deadline = time.monotonic() + self._pose_batch_timeout_ms / 1000.0
        last_error = None
        # The service may acknowledge an asynchronous pose request before the
        # simulation publishes its new pose. Examine subsequent snapshots until
        # the full certified geometry matches, never accepting the old state.
        with self._gazebo_pose_condition:
            while True:
                receipt = self._latest_gazebo_pose_receipt_ns
                vector = self._latest_gazebo_pose_vector
                if vector is not None and receipt > after_ns:
                    after_ns = receipt
                    try:
                        verify_materialized_pose_info(
                            manifest=manifest, pose_info_text=str(vector),
                            robot_start_pose_world=(self._spawn_x, self._spawn_y, runtime.spec.initial_yaw),
                            goal_world_xy=(runtime.spec.goal_x, runtime.spec.goal_y),
                            robot_tolerance=min(self._reset_odom_tolerance, self._reset_yaw_tolerance))
                        break
                    except ScenePoseVerificationError as error:
                        last_error = error
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError(f"certified pool poses did not converge: {last_error}") from last_error
                self._gazebo_pose_condition.wait(remaining)
        self._log("info", "scenario", "pool", "verified",
                  json.dumps(self._approved_pool_selection, sort_keys=True))

    def _sample_spawn(
        self, scenario: ScenarioSpec
    ) -> Optional[tuple[float, float, float]]:
        """Sample a valid world spawn and its actual obstacle clearance.

        A nonzero configured jitter makes randomization mandatory: failure is
        reported to the caller so it can sample a different scenario instead
        of silently falling back to the origin.
        """
        return sample_randomized_spawn(
            scenario=scenario,
            rng=self._spawn_rng,
            position_jitter_m=(0.0 if self._fixed_s8_runtime is not None else self._spawn_position_jitter),
            minimum_offset_m=self._spawn_minimum_offset,
            sample_attempts=self._spawn_sample_attempts,
            robot_radius_m=self._robot_radius,
            world_half_extent_m=self._world_half_extent,
            obstacle_size_x_m=self._obstacle_size_x,
            obstacle_size_y_m=self._obstacle_size_y,
        )

    @staticmethod
    def _relative_scenario(
        scenario: ScenarioSpec, spawn_x: float, spawn_y: float
    ) -> ScenarioSpec:
        yaw = scenario.initial_yaw
        c = math.cos(yaw)
        s = math.sin(yaw)

        def world_to_local(x: float, y: float) -> tuple[float, float]:
            dx = x - spawn_x
            dy = y - spawn_y
            return c * dx + s * dy, -s * dx + c * dy

        dynamic = scenario.dynamic
        if dynamic is not None:
            start_x, start_y = world_to_local(dynamic.start_x, dynamic.start_y)
            end_x, end_y = world_to_local(dynamic.end_x, dynamic.end_y)
            dynamic = DynamicPath(
                obstacle=dynamic.obstacle,
                start_x=start_x,
                start_y=start_y,
                end_x=end_x,
                end_y=end_y,
                speed_mps=dynamic.speed_mps,
            )
        goal_x, goal_y = world_to_local(scenario.goal_x, scenario.goal_y)
        local_obstacles = []
        for obstacle in scenario.obstacles:
            obstacle_x, obstacle_y = world_to_local(obstacle.x, obstacle.y)
            local_obstacles.append(
                ObstaclePose(
                    obstacle.name,
                    obstacle_x,
                    obstacle_y,
                    math.atan2(
                        math.sin(obstacle.yaw - yaw),
                        math.cos(obstacle.yaw - yaw),
                    ),
                    obstacle.footprint,
                )
            )
        return ScenarioSpec(
            scenario_id=scenario.scenario_id,
            category=scenario.category,
            split=scenario.split,
            goal_x=goal_x,
            goal_y=goal_y,
            obstacles=tuple(local_obstacles),
            dynamic=dynamic,
            initial_yaw=scenario.initial_yaw,
            starting_clearance_class=scenario.starting_clearance_class,
            starting_clearance_m=scenario.starting_clearance_m,
            variant=scenario.variant,
            curriculum_level=scenario.curriculum_level,
            start_x=0.0,
            start_y=0.0,
        )

    def _begin_episode_reset(self) -> None:
        if self._feedback_future is not None:
            if not self._feedback_future.done():
                # Keep the just-finished marker visible and prevent its
                # set-pose call from racing the following world reset.
                self._next_episode_due = time.monotonic() + 0.10
                return
            try:
                self._feedback_future.result()
            except Exception as error:
                self._log(
                    "warning",
                    "episode",
                    "feedback",
                    "marker-failed",
                    f"{type(error).__name__}: {error}",
                )
            self._feedback_future = None

        if self._dynamic_future is not None:
            if not self._dynamic_future.done():
                # Never let an old episode's asynchronous obstacle pose race a
                # new world reset and make the obstacle appear to jump.
                self._next_episode_due = time.monotonic() + 0.10
                return
            try:
                self._dynamic_future.result()
            except Exception as error:
                self._log(
                    "warning",
                    "gazebo",
                    "dynamic-obstacle",
                    "pose-vector-failed",
                    f"{type(error).__name__}: {error}",
                )
            self._dynamic_future = None

        self._episode_active = False
        self._publish_stop("episode reset")
        self._collection_exploration_policy.reset_hold()
        self._previous_state = None
        self._previous_action = None
        self._previous_goal_distance = None
        self._previous_dynamic_distance = None
        self._odom_origin_x = None
        self._odom_origin_y = None
        self._odom_origin_yaw = None
        self._reset_goal_published_at = 0.0
        self._last_collision_reason = None
        self._contact_collision_reason = None
        self._contact_receipt_monotonic_ns = None
        self._handler_scenario_ready = None

        if self._handler_reset_authority is not None:
            self._begin_handler_episode_reset()
            return

        physical_scenario: Optional[ScenarioSpec] = None
        sampled_spawn: Optional[tuple[float, float, float]] = None
        for _ in range(100):
            candidate_scenario = self._sample_training_scenario()
            candidate_spawn = self._sample_spawn(candidate_scenario)
            if candidate_spawn is None and candidate_scenario.split == "eval":
                raise ValueError(
                    f"scenario {candidate_scenario.scenario_id}: unsafe robot spawn; "
                    "robot footprint must be outside obstacles and inside world boundaries"
                )
            if candidate_spawn is not None:
                physical_scenario = candidate_scenario
                sampled_spawn = candidate_spawn
                break
        if physical_scenario is None or sampled_spawn is None:
            raise RuntimeError(
                "unable to sample a valid randomized robot spawn after 100 scenarios"
            )
        self._spawn_x, self._spawn_y, actual_starting_clearance = sampled_spawn
        physical_scenario = replace(
            physical_scenario,
            starting_clearance_m=actual_starting_clearance,
        )
        scenario = self._relative_scenario(
            physical_scenario, self._spawn_x, self._spawn_y
        )
        self._physical_scenario = physical_scenario
        self._current_scenario = scenario
        self._current_episode = None
        self._install_pool_scene()

        self._log(
            "info",
            "scenario",
            scenario.category,
            "selected",
            (
                f"id={scenario.scenario_id}, local_goal=({scenario.goal_x:.2f},{scenario.goal_y:.2f}), "
                f"world_spawn=({self._spawn_x:.2f},{self._spawn_y:.2f}), "
                f"variant={scenario.variant}, level={scenario.curriculum_level}, "
                f"clearance={scenario.starting_clearance_class}/"
                f"{scenario.starting_clearance_m:.3f}m, dynamic="
                f"{scenario.dynamic is not None or bool(getattr(self._fixed_s8_runtime, 'dynamic_motion', None))}"
            ),
        )

        reset_started = time.monotonic()
        self._publish_episode_status(
            f"reset_started next_episode={self._episode_id + 1} scenario={scenario.scenario_id}"
        )
        self._log(
            "info", "episode", "reset", "started", f"next_episode={self._episode_id + 1}"
        )
        if isinstance(self._scenario_sampler, ApprovedPoolSampler):
            # Harmonic does not implement model_only reset. Keep simulation
            # time monotonic; the stopped robot and new scene are posed below.
            pass
        elif self._fixed_s8_use_loaded_world_for_first_episode and self._episode_id == 0:
            self._log(
                "info", "gazebo", "world", "reset-skipped",
                "first fixed-S8 episode uses the freshly loaded certified world; simulation time remains monotonic",
            )
        else:
            self._world_reset()
        self._apply_scenario_pose_batch(physical_scenario)
        pose_acknowledged_ns = time.monotonic_ns()
        try:
            self._verify_pool_poses(pose_acknowledged_ns)
        except Exception:
            if isinstance(self._scenario_sampler, ApprovedPoolSampler):
                self._pool_switch_failed = True
            raise

        if scenario.dynamic is not None:
            self._dynamic_xy = (
                scenario.dynamic.start_x,
                scenario.dynamic.start_y,
            )
        else:
            self._dynamic_xy = None

        # Goal is published only after a fresh post-reset odometry origin has
        # been captured. The topic carries spawn-relative episode coordinates;
        # the separate origin lets qbot_observation rebase raw /odom identically.
        self._reset_requested_at = time.monotonic()
        self._arm_handler_readiness_gate()
        self._settle_deadline = self._reset_requested_at + self._reset_settle_s
        self._reset_warning_last = 0.0
        self._reset_pending = True
        self._log(
            "info",
            "episode",
            "reset",
            "requested",
            (
                f"scenario={scenario.scenario_id}; setup_elapsed={time.monotonic()-reset_started:.2f}s; "
                f"waiting {self._reset_settle_s:.2f}s for fresh post-reset state"
            ),
        )

    def _begin_handler_episode_reset(self) -> None:
        """Delegate fixed-S8 setup to the sole Scenario Handler authority."""
        assert self._handler_reset_authority is not None
        assert self._fixed_s8_runtime is not None
        physical_scenario = self._fixed_s8_runtime.spec
        sampled_spawn = self._sample_spawn(physical_scenario)
        if sampled_spawn is None:
            raise ValueError(
                f"scenario {physical_scenario.scenario_id}: unsafe approved robot spawn"
            )
        self._spawn_x, self._spawn_y, actual_clearance = sampled_spawn
        if not (
            math.isclose(self._spawn_x, physical_scenario.start_x, abs_tol=1.0e-12)
            and math.isclose(self._spawn_y, physical_scenario.start_y, abs_tol=1.0e-12)
        ):
            raise RuntimeError("handler-owned fixed scene may not randomize robot spawn")
        physical_scenario = replace(
            physical_scenario, starting_clearance_m=actual_clearance
        )
        scenario = self._relative_scenario(
            physical_scenario, self._spawn_x, self._spawn_y
        )
        self._physical_scenario = physical_scenario
        self._current_scenario = scenario
        self._current_episode = None
        self._publish_episode_status(
            f"handler_reset_started next_episode={self._episode_id + 1} "
            f"scenario={scenario.scenario_id}"
        )
        reset_started = time.monotonic()
        pending = self._handler_reset_authority.begin(
            episode_sequence=self._episode_id + 1,
            prepare_scene=self._prepare_handler_scene,
        )
        if scenario.dynamic is not None:
            self._dynamic_xy = (scenario.dynamic.start_x, scenario.dynamic.start_y)
        else:
            self._dynamic_xy = None
        self._reset_requested_at = time.monotonic()
        self._arm_handler_readiness_gate(
            reset_generation=pending.reset_generation,
            clock_epoch_id=pending.clock_epoch_id,
        )
        self._settle_deadline = self._reset_requested_at + self._reset_settle_s
        self._reset_warning_last = 0.0
        self._reset_pending = True
        self._log(
            "info", "episode", "scenario-handler", "requested",
            (
                f"request={pending.request.request_id}; scenario={scenario.scenario_id}; "
                f"generation={pending.reset_generation}; setup_elapsed="
                f"{time.monotonic()-reset_started:.2f}s; legacy_pose_batch=disabled"
            ),
        )

    def _prepare_handler_scene(self, expected: dict[str, object]) -> dict[str, object]:
        """Perform exactly one handler-owned reset and verify live entity poses."""
        assert self._fixed_s8_runtime is not None
        started_ns = time.monotonic_ns()
        if self._fixed_s8_use_loaded_world_for_first_episode and self._episode_id == 0:
            self._log(
                "info", "gazebo", "scenario-handler", "loaded-world",
                "verifying freshly loaded certified world without a second reset",
            )
        else:
            self._world_reset()
            # A pose received while the reset request was in flight can still
            # describe the previous episode. Require a post-reply snapshot.
            started_ns = time.monotonic_ns()
        deadline = time.monotonic() + self._pose_batch_timeout_ms / 1000.0
        manifest_path = Path(self._fixed_s8_runtime.materialization_manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        last_error = None
        while True:
            with self._gazebo_pose_condition:
                while self._latest_gazebo_pose_receipt_ns <= started_ns:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise TimeoutError(f"no matching fresh Gazebo pose after handler reset; last error: {last_error}")
                    self._gazebo_pose_condition.wait(timeout=remaining)
                pose_vector = self._latest_gazebo_pose_vector
                pose_receipt_ns = self._latest_gazebo_pose_receipt_ns
            if pose_vector is None:
                raise RuntimeError("Gazebo pose/info callback returned no pose vector")
            try:
                verification = verify_materialized_pose_info(
                    manifest=manifest, pose_info_text=str(pose_vector),
                    robot_start_pose_world=tuple(expected["robot_start_pose_world"]),
                    goal_world_xy=tuple(expected["goal_world_xy"]),
                )
                break
            except ScenePoseVerificationError as error:
                last_error = error
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"handler reset pose did not match before deadline: {error}") from error
                started_ns = pose_receipt_ns
        pose_hash = hashlib.sha256(pose_vector.SerializeToString()).hexdigest()
        return {
            **expected,
            "world_name": self._world,
            **verification,
            "pose_info_receipt_monotonic_ns": pose_receipt_ns,
            "evidence_ref": f"gazebo-pose-v-sha256:{pose_hash}",
        }

    def _activate_episode(self) -> None:
        assert self._current_scenario is not None
        assert self._latest_observation is not None
        collision_reason = self._collision_reason_now()
        if collision_reason is not None:
            raise ValueError(
                f"scenario {self._current_scenario.scenario_id}: refusing to start "
                f"with robot footprint in collision ({collision_reason})"
            )
        self._episode_id += 1
        self._current_episode = EpisodeRecord(
            episode_id=self._episode_id,
            scenario=self._current_scenario,
        )
        self._episode_active = True
        self._reset_pending = False
        self._episode_started_at = time.monotonic()
        self._previous_state = None
        self._previous_action = None
        self._previous_goal_distance = None
        self._previous_dynamic_distance = None
        self._collection_exploration_policy.reset_hold()
        self._log(
            "info",
            "episode",
            "lifecycle",
            "started",
            (
                f"episode={self._episode_id}, scenario={self._current_scenario.scenario_id}, "
                f"category={self._current_scenario.category}, max_steps={self._max_steps}"
            ),
        )
        self._publish_episode_status(
            f"episode_started episode={self._episode_id} scenario={self._current_scenario.scenario_id}"
        )
        self._publish_trial_event("TRIAL_START")

    def _finish_episode(self, outcome: str) -> None:
        assert self._current_episode is not None
        self._publish_stop(f"episode terminal: {outcome}")
        self._episode_active = False
        self._current_episode.outcome = outcome
        self._replay.add_episode(self._current_episode)
        length = self._current_episode.length
        total_reward = sum(t.reward for t in self._current_episode.transitions)

        self._log(
            "info",
            "episode",
            "lifecycle",
            "finished",
            (
                f"episode={self._current_episode.episode_id}, outcome={outcome}, "
                f"steps={length}, return={total_reward:.3f}, replay_transitions={self._replay.transition_count}"
            ),
        )
        self._log_coverage()
        self._emit_episode_feedback(outcome)

        if self._snapshot_every > 0 and self._episode_id % self._snapshot_every == 0:
            self._save_snapshot()

        self._current_episode = None
        self._current_scenario = None
        self._physical_scenario = None
        self._next_episode_due = time.monotonic() + self._inter_episode_delay

    def _log_coverage(self) -> None:
        coverage = self._replay.coverage()
        pieces = []
        for category in sorted(coverage):
            row = coverage[category]
            pieces.append(
                f"{category}:E{row['episodes']}/T{row['transitions']}/S{row['success']}/C{row['collision']}/TO{row['timeout']}"
            )
        self._log(
            "info",
            "sampling",
            "coverage",
            "report",
            " | ".join(pieces) if pieces else "empty",
        )

    def _publish_odom_origin(self) -> None:
        """Publish the fresh raw-odom origin used to reconstruct episode-local pose."""
        if (
            self._odom_origin_x is None
            or self._odom_origin_y is None
            or self._odom_origin_yaw is None
        ):
            raise RuntimeError("cannot publish episode odometry origin before capture")
        origin = Pose2D()
        origin.x = float(self._odom_origin_x)
        origin.y = float(self._odom_origin_y)
        origin.theta = float(self._odom_origin_yaw)
        self._odom_origin_publisher.publish(origin)
        self._log(
            "info",
            "pub-sub",
            "odom-origin",
            "published",
            f"raw origin=({origin.x:.3f},{origin.y:.3f},{origin.theta:.3f})",
        )

    def _publish_goal(self, scenario: ScenarioSpec) -> None:
        # The learning topic is episode-local. The physical goal marker was
        # already moved atomically with the scenario reset Pose_V transaction.
        goal = Point()
        goal.x = float(scenario.goal_x)
        goal.y = float(scenario.goal_y)
        goal.z = 0.0
        self._goal_publisher.publish(goal)
        if self._world_goal_publisher is not None:
            if self._physical_scenario is None:
                raise RuntimeError("cannot publish world goal before physical scene is bound")
            world_goal = Point()
            world_goal.x = float(self._physical_scenario.goal_x)
            world_goal.y = float(self._physical_scenario.goal_y)
            world_goal.z = 0.0
            self._world_goal_publisher.publish(world_goal)
        self._log(
            "info",
            "pub-sub",
            "training-goal",
            "published",
            f"goal=({goal.x:.3f},{goal.y:.3f})m in episode-local frame",
        )

    @staticmethod
    def _header_stamp_ns(message: object) -> int:
        header = getattr(message, "header", None)
        stamp = getattr(header, "stamp", None)
        return int(getattr(stamp, "sec", 0)) * 1_000_000_000 + int(
            getattr(stamp, "nanosec", 0)
        )

    def _arm_handler_readiness_gate(
        self,
        *,
        reset_generation: int | None = None,
        clock_epoch_id: str | None = None,
    ) -> None:
        gate = self._handler_readiness_gate
        if gate is None:
            return
        if reset_generation is None:
            self._handler_reset_generation += 1
            reset_generation = self._handler_reset_generation
            clock_epoch_id = f"legacy-reset-{reset_generation}"
        else:
            self._handler_reset_generation = reset_generation
            if not clock_epoch_id:
                raise ValueError("handler clock epoch is required")
        gate.arm(
            reset_generation=reset_generation,
            clock_epoch_id=clock_epoch_id,
            armed_at_ns=time.monotonic_ns(),
        )
        self._handler_observation_gate_diag_logged = False

    def _record_handler_odom(self, message: Odometry, receipt_monotonic: float) -> None:
        gate = self._handler_readiness_gate
        if gate is None or not self._reset_pending:
            return
        try:
            gate.observe_odom(ReadinessOdomSample(
                source_stamp_ns=self._header_stamp_ns(message),
                receipt_monotonic_ns=int(receipt_monotonic * 1_000_000_000),
                x=float(self._odom_x), y=float(self._odom_y), yaw=float(self._odom_yaw),
            ))
        except ReadinessGateError as error:
            self._periodic_reset_wait(f"handler odom gate: {error}")

    def _record_handler_goal(self, scenario: ScenarioSpec, receipt_monotonic: float) -> None:
        gate = self._handler_readiness_gate
        if gate is None:
            return
        try:
            gate.publish_goal(scenario.goal_x, scenario.goal_y,
                              int(receipt_monotonic * 1_000_000_000))
        except ReadinessGateError as error:
            self._periodic_reset_wait(f"handler goal gate: {error}")

    def _record_handler_observation(self, message: QbotObservation, receipt_monotonic: float) -> None:
        gate = self._handler_readiness_gate
        if gate is None or not self._reset_pending:
            return
        try:
            gate.observe_observation(ReadinessObservationSample(
                source_stamp_ns=self._header_stamp_ns(message),
                receipt_monotonic_ns=int(receipt_monotonic * 1_000_000_000),
                vector_length=len(message.vector), goal_distance_m=float(message.goal_distance_m),
                raw_depth_ref=None,
            ))
        except ReadinessGateError as error:
            if not self._handler_observation_gate_diag_logged:
                self._handler_observation_gate_diag_logged = True
                self._log(
                    "warning", "episode", "reset", "observation-gate-rejected",
                    f"source_stamp_ns={self._header_stamp_ns(message)}; "
                    f"receipt_ns={int(receipt_monotonic * 1_000_000_000)}; "
                    f"armed_at_ns={gate.armed_at_ns}; reason={error}",
                )

    def _emit_handler_readiness_evidence(self) -> bool:
        gate = self._handler_readiness_gate
        if gate is None:
            return True
        try:
            evidence = gate.evidence()
        except ReadinessGateError as error:
            self._periodic_reset_wait(f"handler readiness gate: {error}")
            return False
        scenario = self._current_scenario
        if scenario is None:
            return False
        if self._handler_reset_authority is not None:
            pending = self._handler_reset_authority.pending
            if pending is None:
                raise RuntimeError("handler readiness has no pending reset")
            sensor_evidence = {
                **evidence,
                "request_id": pending.request.request_id,
                "scenario_instance_id": self._fixed_s8_runtime.scenario_instance_id,
                "configuration_hash": self._fixed_s8_runtime.configuration_hash,
                "catalog_hash": self._fixed_s8_runtime.catalog_sha256,
                "world_name": self._world,
                "ready_receipt_monotonic_ns": time.monotonic_ns(),
                "evidence_ref": (
                    "reset-sensor:odom="
                    f"{evidence.get('odom_source_stamp_ns')}:observation="
                    f"{evidence.get('observation_source_stamp_ns')}"
                ),
            }
            ready = self._handler_reset_authority.complete(sensor_evidence)
            self._handler_scenario_ready = ready
            message = String()
            message.data = json.dumps({
                "schema_version": "scenario-ready-1.0",
                **asdict(ready),
            }, sort_keys=True, separators=(",", ":"))
            self._handler_readiness_publisher.publish(message)
            self._log(
                "info", "episode", "scenario-handler", "ready",
                (
                    f"request={ready.request_id}; generation={ready.reset_generation}; "
                    f"scenario={ready.scenario_instance_id}"
                ),
            )
            return True
        evidence.update({
            "schema_version": "scenario-readiness-evidence-1.0",
            "scenario_source_id": scenario.scenario_id,
            "scenario_instance_id": (
                None if self._fixed_s8_runtime is None
                else self._fixed_s8_runtime.scenario_instance_id
            ),
            "configuration_hash": (
                None if self._fixed_s8_runtime is None
                else self._fixed_s8_runtime.configuration_hash
            ),
            "world_name": self._world,
            "scene_verified": False,
            "obstacle_poses_verified": False,
            "evidence_status": "RESET_SENSOR_GATE_PASS_NOT_SCENE_BACKEND_READY",
        })
        message = String()
        message.data = json.dumps(evidence, sort_keys=True, separators=(",", ":"))
        self._handler_readiness_publisher.publish(message)
        return True

    def _publish_episode_status(self, text: str) -> None:
        message = String()
        message.data = text
        self._episode_event_publisher.publish(message)

    def _publish_trial_event(self, event_type: str) -> None:
        """Publish the shared, structured lifecycle event for metric consumers."""
        if self._current_episode is None or self._current_scenario is None:
            raise RuntimeError("cannot publish a trial event without an active episode")
        event = TrialEvent(
            trial_id=self._current_episode.episode_id,
            scenario_id=getattr(getattr(self, "_validation_case", None), "scenario_instance_id", self._current_scenario.scenario_id),
            controller_name=self._controller_name,
            seed=self._scenario_seed,
            start_time=self._episode_started_at,
            event_type=event_type,
            timestamp=time.monotonic(),
        )
        message = String()
        message.data = encode_trial_event(event)
        self._trial_event_publisher.publish(message)

    def _emit_episode_feedback(self, outcome: str) -> None:
        """Publish an explicit terminal event and place a visible world marker."""
        episode_id = 0 if self._current_episode is None else self._current_episode.episode_id
        reason = self._last_collision_reason if outcome == "collision" else None
        detail = "" if reason is None else f" reason={reason}"
        self._publish_trial_event(outcome.upper())
        self._publish_episode_status(
            f"episode_ended episode={episode_id} outcome={outcome}{detail}"
        )
        self._log(
            "info",
            "episode",
            "feedback",
            "terminal",
            f"episode={episode_id}, outcome={outcome}{detail}",
        )
        if self._terminal_bell_enabled:
            print("\a\a" if outcome == "collision" else "\a", end="", flush=True)

        entity = self._event_marker_entities.get(outcome, "")
        local_pose = self._episode_local_pose()
        if not entity or local_pose is None:
            return
        world_x, world_y = self._episode_local_to_world(
            local_pose[0], local_pose[1]
        )
        request = self._make_pose_vector(
            [(entity, world_x, world_y, 0.45, 0.0)]
        )
        self._feedback_future = self._pose_executor.submit(
            self._request_pose_vector,
            request,
            f"terminal-marker:{outcome}",
        )

    def _request_transport(
        self,
        *,
        service: str,
        request: object,
        request_type: type,
        timeout_ms: int,
    ) -> None:
        """Issue bounded Gazebo requests while pose callbacks remain active.

        Gazebo Transport's synchronous Python request can time out in a
        process receiving pose callbacks. Scene mutation requests use a
        separate Gazebo client while retaining the same services and messages.
        """
        if request_type in (GazeboPoseVector, GazeboEntity, GazeboEntityFactory):
            try:
                with self._gz_request_lock:
                    result = subprocess.run(
                        ["gz", "service", "-s", service, "--reqtype", request.DESCRIPTOR.full_name,
                         "--reptype", GazeboBoolean.DESCRIPTOR.full_name, "--timeout", str(int(timeout_ms)),
                         "--req", str(request)], capture_output=True, text=True,
                        timeout=timeout_ms / 1000.0 + 2.0, check=False)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError(f"Gazebo service timed out: {service}") from exc
            if "timed out" in (result.stdout + result.stderr).lower():
                raise TimeoutError(f"Gazebo service timed out: {service}")
            if result.returncode != 0:
                raise RuntimeError(f"Gazebo service failed: {service}: {result.stderr[:300]}")
            from google.protobuf.text_format import Parse, ParseError
            try:
                response = Parse(result.stdout, GazeboBoolean())
            except ParseError as exc:
                raise RuntimeError(f"invalid Gazebo response from {service}: {result.stderr[:300]}") from exc
            if result.returncode != 0 or not response.data:
                raise RuntimeError(f"Gazebo service failed: {service}: {result.stderr[:300]}")
            return
        with self._gz_request_lock:
            executed, response = self._gz_transport_node.request(
                service,
                request,
                request_type,
                GazeboBoolean,
                int(timeout_ms),
            )
        if not executed:
            raise TimeoutError(
                f"Gazebo Transport request timed out after {timeout_ms}ms: {service}"
            )
        if not bool(response.data):
            raise RuntimeError(f"Gazebo Transport service returned false: {service}")

    @staticmethod
    def _make_pose_vector(
        poses: list[tuple[str, float, float, float, float]],
    ) -> GazeboPoseVector:
        request = GazeboPoseVector()
        for name, x, y, z, yaw in poses:
            if not name:
                continue
            pose = request.pose.add()
            pose.name = str(name)
            pose.position.x = float(x)
            pose.position.y = float(y)
            pose.position.z = float(z)
            half_yaw = 0.5 * float(yaw)
            pose.orientation.z = math.sin(half_yaw)
            pose.orientation.w = math.cos(half_yaw)
        return request

    def _request_pose_vector(
        self,
        request: GazeboPoseVector,
        context: str,
        timeout_ms: Optional[int] = None,
        attempts: Optional[int] = None,
    ) -> None:
        """Retry an entire Pose_V transaction, never individual entities."""
        effective_timeout_ms = (
            self._pose_batch_timeout_ms if timeout_ms is None else int(timeout_ms)
        )
        effective_attempts = (
            self._pose_batch_attempts if attempts is None else int(attempts)
        )
        if effective_timeout_ms <= 0 or effective_attempts <= 0:
            raise ValueError("pose-vector timeout and attempts must be positive")
        if not request.pose:
            raise ValueError(f"pose-vector transaction {context!r} is empty")

        service = f"/world/{self._world}/set_pose_vector"
        last_error: Optional[Exception] = None
        for attempt in range(1, effective_attempts + 1):
            try:
                self._request_transport(
                    service=service,
                    request=request,
                    request_type=GazeboPoseVector,
                    timeout_ms=effective_timeout_ms,
                )
                return
            except Exception as error:
                last_error = error
                if attempt >= effective_attempts:
                    break
                self._log(
                    "warning",
                    "gazebo",
                    "pose-vector",
                    "retrying",
                    (
                        f"context={context}; entities={len(request.pose)}; "
                        f"transaction_attempt={attempt}/{effective_attempts} "
                        f"failed: {type(error).__name__}: {error}; retrying after "
                        f"{self._pose_batch_retry_delay:.2f}s"
                    ),
                )
                if self._pose_batch_retry_delay > 0.0:
                    time.sleep(self._pose_batch_retry_delay)

        assert last_error is not None
        raise TimeoutError(
            f"Gazebo Pose_V transaction {context!r} failed after "
            f"{effective_attempts} attempts for {len(request.pose)} entities: "
            f"{type(last_error).__name__}: {last_error}"
        ) from last_error

    def _scenario_reset_pose_vector(
        self, scenario: ScenarioSpec
    ) -> GazeboPoseVector:
        """Build the one atomic entity-pose transaction for an episode reset."""
        if not self._robot_entity_name:
            raise RuntimeError("robot_entity_name is empty")

        poses_by_name: dict[str, tuple[float, float, float, float]] = {
            self._robot_entity_name: (
                self._spawn_x,
                self._spawn_y,
                self._robot_reset_z,
                scenario.initial_yaw,
            )
        }
        if self._goal_marker_entity:
            poses_by_name[self._goal_marker_entity] = (
                scenario.goal_x,
                scenario.goal_y,
                0.045,
                0.0,
            )
        for entity in self._event_marker_entities.values():
            if entity:
                poses_by_name[entity] = (0.0, 0.0, -2.0, 0.0)

        for obstacle in scenario.obstacles:
            x = obstacle.x
            y = obstacle.y
            if (
                scenario.dynamic is not None
                and obstacle.name == scenario.dynamic.obstacle
            ):
                x = scenario.dynamic.start_x
                y = scenario.dynamic.start_y
            z = 0.25  # Legacy models have geometry centered on their origin.
            if self._fixed_s8_runtime is not None:
                world = ET.parse(self._fixed_s8_runtime.world_path).getroot().find("world")
                model = next((m for m in world.findall("model")
                              if m.get("name") == obstacle.name), None)
                if model is None:
                    raise ValueError(f"Approved world lacks obstacle {obstacle.name}")
                pose = model.find("pose")
                if pose is not None and pose.get("relative_to"):
                    raise ValueError("Obstacle reset requires a world-relative model pose")
                z = float(model.findtext("pose", "0 0 0 0 0 0").split()[2])
            poses_by_name[obstacle.name] = (x, y, z, obstacle.yaw)

        return self._make_pose_vector(
            [
                (name, x, y, z, yaw)
                for name, (x, y, z, yaw) in poses_by_name.items()
            ]
        )

    def _apply_scenario_pose_batch(self, scenario: ScenarioSpec) -> None:
        request = self._scenario_reset_pose_vector(scenario)
        self._request_pose_vector(request, f"scenario-reset:{scenario.scenario_id}")
        self._log(
            "info",
            "gazebo",
            "pose-vector",
            "applied",
            (
                f"scenario={scenario.scenario_id}; entities={len(request.pose)}; "
                f"service=/world/{self._world}/set_pose_vector"
            ),
        )

    def _world_reset(self) -> None:
        service = f"/world/{self._world}/control"
        request = GazeboWorldControl()
        # Approved-pool scenes use the normal model-only reset so simulation
        # time remains monotonic for the depth/observation freshness gate.
        # Full reset is reserved for the dedicated Scenario Handler binding.
        handler_owned_reset = (
            self._fixed_s8_runtime is not None
            and self._handler_reset_authority is not None
        )
        reset_mode = "all" if handler_owned_reset else "model_only"
        if handler_owned_reset:
            setattr(request.reset, "all", True)
        else:
            request.reset.model_only = True
        last_error: Optional[Exception] = None
        for attempt in range(1, self._world_reset_attempts + 1):
            try:
                # Episode resets only need model poses and dynamics reset. Do
                # not rewind simulation time: observation timers use /clock.
                self._request_transport(
                    service=service,
                    request=request,
                    request_type=GazeboWorldControl,
                    timeout_ms=self._world_reset_timeout_ms,
                )
                self._log(
                    "info",
                    "gazebo",
                    "world",
                    "reset",
                    (
                        f"service={service}; mode={reset_mode}; "
                        f"attempt={attempt}/{self._world_reset_attempts}; request completed"
                    ),
                )
                return
            except Exception as error:
                last_error = error
                if attempt >= self._world_reset_attempts:
                    break
                self._log(
                    "warning",
                    "gazebo",
                    "world-reset",
                    "retrying",
                    (
                        f"attempt={attempt}/{self._world_reset_attempts} failed: "
                        f"{type(error).__name__}: {error}; retrying after "
                        f"{self._world_reset_retry_delay:.2f}s"
                    ),
                )
                if self._world_reset_retry_delay > 0.0:
                    time.sleep(self._world_reset_retry_delay)

        assert last_error is not None
        raise TimeoutError(
            f"Gazebo model-only world reset failed after "
            f"{self._world_reset_attempts} attempts on {service}: "
            f"{type(last_error).__name__}: {last_error}"
        ) from last_error

    def _dynamic_update_guarded(self) -> None:
        try:
            self._dynamic_update()
        except Exception as error:
            self._log_exception("dynamic-obstacle", error)

    def _dynamic_update(self) -> None:
        scenario = self._current_scenario
        physical = self._physical_scenario
        if (
            not self._episode_active
            or scenario is None
            or physical is None
            or scenario.dynamic is None
            or physical.dynamic is None
        ):
            return
        path = scenario.dynamic
        length = path.length_m
        if length <= 0.0:
            return
        elapsed = max(0.0, time.monotonic() - self._episode_started_at)
        phase = (elapsed * path.speed_mps / length) % 2.0
        alpha = phase if phase <= 1.0 else 2.0 - phase
        x = path.start_x + alpha * (path.end_x - path.start_x)
        y = path.start_y + alpha * (path.end_y - path.start_y)
        self._dynamic_xy = (x, y)

        if self._dynamic_future is not None:
            if not self._dynamic_future.done():
                return
            try:
                self._dynamic_future.result()
            except Exception as error:
                self._log(
                    "warning",
                    "gazebo",
                    "dynamic-obstacle",
                    "pose-vector-failed",
                    f"{type(error).__name__}: {error}",
                )
            self._dynamic_future = None
        physical_path = physical.dynamic
        world_x = physical_path.start_x + alpha * (
            physical_path.end_x - physical_path.start_x
        )
        world_y = physical_path.start_y + alpha * (
            physical_path.end_y - physical_path.start_y
        )
        obstacle_yaw = next(
            (
                obstacle.yaw
                for obstacle in physical.obstacles
                if obstacle.name == path.obstacle
            ),
            0.0,
        )
        pose = ObstaclePose(path.obstacle, world_x, world_y, obstacle_yaw)
        request = self._make_pose_vector(
            [(pose.name, pose.x, pose.y, 0.25, pose.yaw)]
        )
        # Dynamic motion stays separate from scenario-reset batching. Each
        # update uses the persistent client but remains a short, disposable
        # one-pose Pose_V transaction with no retry that could outlive an episode.
        self._dynamic_future = self._pose_executor.submit(
            self._request_pose_vector,
            request,
            f"dynamic-obstacle:{pose.name}",
            min(2000, self._pose_batch_timeout_ms),
            1,
        )

    def _save_snapshot(self) -> None:
        path = self._replay.save_npz(self._snapshot_path)
        self._log(
            "info",
            "replay",
            "snapshot",
            "saved",
            f"path={path}, episodes={self._replay.episode_count}, transitions={self._replay.transition_count}",
        )

    def shutdown(self) -> None:
        self._episode_active = False
        if self._handler_reset_authority is not None:
            self._handler_reset_authority.abort_pending()
        if rclpy.ok():
            self._publish_stop("episode manager shutdown")
        try:
            self._save_snapshot()
        except Exception as error:
            print(
                f"[shutdown][replay][save-error] {type(error).__name__}: {error}",
                file=sys.stderr,
                flush=True,
            )
        self._pose_executor.shutdown(wait=False, cancel_futures=True)


def main(args: Optional[list[str]] = None) -> None:
    print("[process][simulation-07][starting] episode manager entered main().", flush=True)
    node: Optional[TLD3EpisodeManager] = None
    initialized = False
    exit_code = 0
    try:
        rclpy.init(args=args)
        initialized = True
        node = TLD3EpisodeManager()
        node._log("info", "process", "executor", "spinning", "Entering rclpy.spin().")
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        print("[shutdown][simulation-07][requested] executor shutdown received.", flush=True)
    except Exception as error:
        exit_code = 1
        trace = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        if node is not None and rclpy.ok():
            node.get_logger().fatal(
                f"[process][simulation-07][fatal] {type(error).__name__}: {error}\n{trace}"
            )
        else:
            print(
                f"[process][simulation-07][fatal] {type(error).__name__}: {error}\n{trace}",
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
                    f"[shutdown][simulation-07][destroy-error] {type(error).__name__}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
                exit_code = 1
        if initialized and rclpy.ok():
            rclpy.shutdown()
        print(f"[shutdown][simulation-07][complete] exit_code={exit_code}", flush=True)
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
