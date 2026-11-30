"""Pure, source-equivalent Sim09 reward and terminal calculation.

Both autonomous training and the future command-passive expert session use
this component.  It owns no ROS I/O, action selection, replay, or state.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from tld3_training_core import RewardConfig, compute_reward, static_proximity_reward


def depth_collision_guard(
    *, nearest_depth_normalized: float, depth_near_range_m: float,
    depth_far_range_m: float, static_collision_distance_m: float,
) -> bool:
    """Whether closest valid depth reaches the configured collision boundary.

    Gazebo contact remains primary evidence.  This is a redundant terminal
    safety guard for a dropped contact message; it uses the existing configured
    collision distance and never invents a second clearance threshold.
    """
    values = (nearest_depth_normalized, depth_near_range_m, depth_far_range_m,
              static_collision_distance_m)
    if not all(math.isfinite(float(value)) for value in values):
        return False
    if depth_far_range_m < depth_near_range_m or static_collision_distance_m < 0.0:
        return False
    normalized = float(nearest_depth_normalized)
    if not 0.0 <= normalized <= 1.0:
        return False
    nearest_m = depth_near_range_m + normalized * (depth_far_range_m - depth_near_range_m)
    return nearest_m <= static_collision_distance_m


@dataclass(frozen=True)
class Sim09StepEvaluation:
    success: bool
    collision: bool
    timeout: bool
    done: bool
    bootstrap_terminal: bool
    outcome: str
    environment_reward: float
    progress_reward: float
    dynamic_reward: float
    terminal_reward: float
    time_penalty: float
    static_proximity_reward: float
    nearest_obstacle_distance_m: float
    real_reward: float
    training_reward: float
    goal_reward: float = 0.0
    collision_reward: float = 0.0
    laser_stamp_ns: int = 0
    laser_status: str = "invalid"
    reward_version: str = "SIMPLE_STATIC_V1"
    laser_threshold_m: float | None = None

    def recorder_result(self, observation_source_stamp_ns: int) -> dict[str, object]:
        """Project the exact evaluation onto the passive recorder contract."""
        if not isinstance(observation_source_stamp_ns, int) or observation_source_stamp_ns <= 0:
            raise ValueError("recorder result requires a positive observation source timestamp")
        reason = {
            "success": "GOAL", "collision": "COLLISION", "timeout": "TIMEOUT",
            "running": "NONE",
        }[self.outcome]
        return {
            "observation_source_stamp_ns": observation_source_stamp_ns,
            "reward_total": self.training_reward,
            "reward_version": self.reward_version,
            "laser_minimum_range_m": self.nearest_obstacle_distance_m,
            "laser_stamp_ns": self.laser_stamp_ns,
            "laser_status": self.laser_status,
            "laser_valid": self.laser_status in ("hit", "no_hit"),
            "reward_components": {
                "reward_version": self.reward_version,
                "laser_minimum_range_m": self.nearest_obstacle_distance_m,
                "laser_stamp_ns": self.laser_stamp_ns,
                "laser_status": self.laser_status,
                "laser_valid": self.laser_status in ("hit", "no_hit"),
                "training_total": self.training_reward,
                "real_total": self.real_reward,
                "environment_total": self.environment_reward,
                "goal": self.goal_reward,
                "collision": self.collision_reward,
                "distance": self.static_proximity_reward,
                "laser_threshold_m": self.laser_threshold_m,
                "proximity": self.static_proximity_reward,
                "progress": self.progress_reward,
                "dynamic_clearance": self.dynamic_reward,
                "terminal": self.terminal_reward,
                "time_penalty": self.time_penalty,
                "static_proximity": self.static_proximity_reward,
            },
            "terminated": bool(self.success or self.collision),
            "truncated": bool(self.timeout),
            "terminal_reason": reason,
        }


def evaluate_sim09_step(
    *, previous_goal_distance_m: float, current_goal_distance_m: float,
    collision: bool, goal_threshold_m: float, episode_step_limit: bool, environment_step_limit: bool,
    reward_config: RewardConfig, previous_dynamic_distance_m: float | None,
    current_dynamic_distance_m: float | None, step_penalty: float,
    reward_scale: float, nearest_depth_normalized: float,
    depth_near_range_m: float, depth_far_range_m: float,
    static_collision_distance_m: float, static_safe_distance_m: float,
    static_proximity_max_penalty: float,
    nearest_laser_distance_m: float | None = None, laser_stamp_ns: int = 0,
    laser_status: str = "invalid",
) -> Sim09StepEvaluation:
    """Exact calculation formerly embedded in Sim09's observation callback."""
    success = current_goal_distance_m <= goal_threshold_m and not collision
    timeout = (episode_step_limit or environment_step_limit) and not success and not collision
    done = success or collision or timeout
    bootstrap_terminal = success or collision
    outcome = "success" if success else "collision" if collision else "timeout" if timeout else "running"
    if reward_config.reward_mode in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"} and (laser_stamp_ns <= 0 or laser_status not in ("hit", "no_hit")):
        raise ValueError("threshold-laser reward requires a valid timestamped scan")
    reward = compute_reward(
        previous_goal_distance_m=previous_goal_distance_m,
        current_goal_distance_m=current_goal_distance_m,
        success=success, collision=collision, timeout=timeout, config=reward_config,
        previous_dynamic_distance_m=previous_dynamic_distance_m,
        current_dynamic_distance_m=current_dynamic_distance_m,
        nearest_laser_distance_m=nearest_laser_distance_m,
    )
    if reward_config.reward_mode in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"}:
        if not math.isfinite(reward_scale) or reward_scale <= 0 or step_penalty != 0:
            raise ValueError("invalid additive reward scaling or step penalty")
        return Sim09StepEvaluation(
            success=success, collision=collision, timeout=timeout, done=done,
            bootstrap_terminal=bootstrap_terminal, outcome=outcome,
            environment_reward=reward.total, progress_reward=reward.progress,
            dynamic_reward=0.0, terminal_reward=reward.terminal, time_penalty=0.0,
            static_proximity_reward=reward.proximity,
            nearest_obstacle_distance_m=float(nearest_laser_distance_m) if nearest_laser_distance_m is not None else math.nan,
            real_reward=reward.total, training_reward=reward.total * reward_scale,
            goal_reward=reward.goal, collision_reward=reward.collision,
            laser_stamp_ns=laser_stamp_ns, laser_status=laser_status,
            laser_threshold_m=reward_config.laser_critical_distance_m,
            reward_version=reward_config.reward_mode)
    if reward_config.reward_mode != "SIMPLE_STATIC_V1":
        raise ValueError("evaluate_sim09_step requires SIMPLE_STATIC_V1")
    if not math.isclose(reward_scale, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("SIMPLE_STATIC_V1 requires reward_scale=1.0")
    if not math.isclose(step_penalty, 0.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("SIMPLE_STATIC_V1 requires step_penalty=0.0")
    if not math.isclose(static_proximity_max_penalty, 0.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("SIMPLE_STATIC_V1 requires static_proximity_max_penalty=0.0")
    time_cost = 0.0
    nearest_obstacle_distance = depth_near_range_m + nearest_depth_normalized * (
        depth_far_range_m - depth_near_range_m)
    proximity = 0.0
    real_reward = float(reward.total)
    return Sim09StepEvaluation(
        success=success, collision=collision, timeout=timeout, done=done,
        bootstrap_terminal=bootstrap_terminal, outcome=outcome,
        environment_reward=float(reward.total), progress_reward=float(reward.progress),
        dynamic_reward=float(reward.dynamic_clearance), terminal_reward=float(reward.terminal),
        time_penalty=float(time_cost), static_proximity_reward=float(proximity),
        nearest_obstacle_distance_m=float(nearest_obstacle_distance),
        real_reward=real_reward, training_reward=real_reward,
    )
