"""Reward definitions for the navigation training workflows."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

@dataclass(frozen=True)
class RewardConfig:
    reward_mode: str = "SIMPLE_STATIC_V1"
    goal_reward: float = 30.0
    collision_reward: float = -20.0
    progress_gain: float = 15.0
    timeout_reward: float = 0.0
    dynamic_clearance_gain: float = 0.0
    dynamic_influence_distance_m: float = 1.20
    laser_critical_distance_m: float = 0.30
    laser_safe_distance_m: float = 0.80
    laser_maximum_penalty: float = 1.0

    def validate(self) -> None:
        """Reject a mixed reward definition for the static-navigation experiment."""
        if self.reward_mode not in {"SIMPLE_STATIC_V1", "sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"}:
            raise ValueError(f"unsupported reward_mode={self.reward_mode!r}")
        if self.reward_mode in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"}:
            threshold, penalty = ({"sim09_threshold_laser_v2": (0.30, 1.0), "sim09_threshold_laser_v3": (0.40, 5.0), "sim09_threshold_laser_v4": (0.30, 3.0), "sim09_threshold_laser_v5": (0.30, 0.5), "sim09_threshold_laser_v6": (0.30, 0.25), "sim09_threshold_laser_v7": (0.40, 0.5), "sim09_threshold_laser_v8": (0.40, 0.5), "sim09_threshold_laser_v9": (0.30, 0.2), "sim09_threshold_laser_v10": (0.40, 0.2), "sim09_threshold_laser_v11": (0.40, 0.2)}[self.reward_mode])
            if not math.isclose(self.laser_critical_distance_m, threshold, abs_tol=1e-12) or not math.isclose(self.laser_maximum_penalty, penalty, abs_tol=1e-12):
                raise ValueError(f"{self.reward_mode} requires threshold={threshold} and penalty={penalty}")
        expected = {
            "goal_reward": 50.0 if self.reward_mode in {"sim09_threshold_laser_v8", "sim09_threshold_laser_v11"} else 30.0,
            "collision_reward": -20.0,
            "progress_gain": 15.0,
            "timeout_reward": 0.0,
            "dynamic_clearance_gain": 0.0,
        }
        for name, required in expected.items():
            value = float(getattr(self, name))
            if not math.isfinite(value) or not math.isclose(value, required, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"SIMPLE_STATIC_V1 requires {name}={required}, got {value}"
                )


@dataclass(frozen=True)
class RewardResult:
    total: float
    progress: float
    dynamic_clearance: float
    terminal: float
    goal: float = 0.0
    collision: float = 0.0
    proximity: float = 0.0


def static_proximity_reward(
    *,
    minimum_distance_m: float,
    collision_distance_m: float,
    safe_distance_m: float,
    maximum_penalty: float,
) -> float:
    """Return a smooth, bounded penalty for unsafe measured clearance.

    The result is zero at and beyond ``safe_distance_m`` and decreases
    quadratically to ``-maximum_penalty`` at the collision threshold. Values
    below the threshold are clamped so sensor noise can never make this shaping
    term grow without bound. Terminal collision handling remains separate and
    takes precedence in :func:`compute_reward`.
    """
    values = (
        minimum_distance_m,
        collision_distance_m,
        safe_distance_m,
        maximum_penalty,
    )
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("static-proximity parameters must be finite")
    if collision_distance_m < 0.0:
        raise ValueError("collision_distance_m must be non-negative")
    if safe_distance_m <= collision_distance_m:
        raise ValueError("safe_distance_m must exceed collision_distance_m")
    if maximum_penalty < 0.0:
        raise ValueError("maximum_penalty must be non-negative")
    if minimum_distance_m >= safe_distance_m or maximum_penalty == 0.0:
        return 0.0

    bounded_distance = max(minimum_distance_m, collision_distance_m)
    proximity = (safe_distance_m - bounded_distance) / (
        safe_distance_m - collision_distance_m
    )
    return float(-maximum_penalty * proximity * proximity)


def goal_component(*, success: bool, collision: bool, config: RewardConfig) -> float:
    return config.goal_reward if success and not collision else 0.0


def collision_component(*, collision: bool, config: RewardConfig) -> float:
    return config.collision_reward if collision else 0.0


def progress_component(*, previous_goal_distance_m: float, current_goal_distance_m: float,
                       config: RewardConfig) -> float:
    if not all(math.isfinite(float(x)) for x in (previous_goal_distance_m, current_goal_distance_m)):
        raise ValueError("goal distances must be finite")
    return config.progress_gain * (previous_goal_distance_m - current_goal_distance_m)


def compute_reward(
    *,
    previous_goal_distance_m: float,
    current_goal_distance_m: float,
    success: bool,
    collision: bool,
    timeout: bool,
    config: RewardConfig,
    previous_dynamic_distance_m: Optional[float] = None,
    current_dynamic_distance_m: Optional[float] = None,
    nearest_laser_distance_m: Optional[float] = None,
) -> RewardResult:
    """Compute one transition reward.

    The paper text says the nonterminal reward increases when the robot gets
    closer to the goal. Therefore this implementation uses
    ``previous_distance - current_distance``. This is sign-consistent with that
    prose even though the printed equation in Wen et al. appears reversed.
    """
    config.validate()
    if config.reward_mode in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"}:
        goal = goal_component(success=success, collision=collision, config=config)
        collision_term = collision_component(collision=collision, config=config)
        progress = progress_component(previous_goal_distance_m=previous_goal_distance_m,
                                      current_goal_distance_m=current_goal_distance_m, config=config)
        if (nearest_laser_distance_m is None or not math.isfinite(float(nearest_laser_distance_m))
                or nearest_laser_distance_m <= 0):
            raise ValueError("every transition requires a valid laser range")
        proximity = -config.laser_maximum_penalty if nearest_laser_distance_m < config.laser_critical_distance_m else 0.0
        return RewardResult(goal + collision_term + progress + proximity, progress, 0.0,
                            goal + collision_term, goal, collision_term, proximity)
    # Collision takes precedence over a simultaneous goal contact.  Timeout is
    # deliberately not an outcome branch: external truncation retains ordinary
    # progress reward and TD3 bootstraps through it.
    if collision:
        return RewardResult(
            config.collision_reward, 0.0, 0.0, config.collision_reward
        )
    if success:
        return RewardResult(config.goal_reward, 0.0, 0.0, config.goal_reward)
    progress = config.progress_gain * (
        previous_goal_distance_m - current_goal_distance_m
    )

    return RewardResult(
        float(progress),
        float(progress),
        0.0,
        0.0,
    )


def recorded_threshold_reward(*, goal: float, collision: float, progress: float,
                              distance: float, threshold: float, penalty: float,
                              reward_version: str, terminal_reason: str) -> tuple[float, float]:
    """Relabel validated recorded components without recomputing recorded progress."""
    proximity = -penalty if distance < threshold else 0.0
    selected_goal = 50.0 if reward_version in {"sim09_threshold_laser_v8", "sim09_threshold_laser_v11"} and terminal_reason == "GOAL" else goal
    return proximity, selected_goal + collision + progress + proximity
