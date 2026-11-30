#!/usr/bin/env python3
"""Scenario sampling, reward, and episode-safe replay for simulation_07."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional
import math
import random

import numpy as np
import yaml

OBSERVATION_DIM = 22
ACTION_DIM = 2


@dataclass(frozen=True)
class BoxFootprint:
    """One obstacle-local oriented box used by production collision checks."""

    x: float
    y: float
    yaw: float
    size_x: float
    size_y: float


@dataclass(frozen=True)
class ObstaclePose:
    name: str
    x: float
    y: float
    yaw: float = 0.0
    footprint: tuple[BoxFootprint, ...] = ()


@dataclass(frozen=True)
class DynamicPath:
    obstacle: str
    start_x: float
    start_y: float
    end_x: float
    end_y: float
    speed_mps: float

    @property
    def length_m(self) -> float:
        return math.hypot(self.end_x - self.start_x, self.end_y - self.start_y)


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    category: str
    split: str
    goal_x: float
    goal_y: float
    obstacles: tuple[ObstaclePose, ...]
    dynamic: Optional[DynamicPath] = None
    initial_yaw: float = 0.0
    starting_clearance_class: str = "unspecified"
    starting_clearance_m: float = math.inf
    variant: str = "default"
    curriculum_level: int = 0
    start_x: float = 0.0
    start_y: float = 0.0


@dataclass
class Transition:
    state: np.ndarray
    action: np.ndarray
    reward: float
    next_state: np.ndarray
    done: bool
    outcome: str
    episode_id: int
    scenario_id: str
    scenario_category: str
    step_index: int

    def validate(self) -> None:
        if self.state.shape != (OBSERVATION_DIM,):
            raise ValueError(f"state shape={self.state.shape}, expected (22,)")
        if self.next_state.shape != (OBSERVATION_DIM,):
            raise ValueError(
                f"next_state shape={self.next_state.shape}, expected (22,)"
            )
        if self.action.shape != (ACTION_DIM,):
            raise ValueError(f"action shape={self.action.shape}, expected (2,)")
        if not np.isfinite(self.state).all():
            raise ValueError("state contains NaN/inf")
        if not np.isfinite(self.next_state).all():
            raise ValueError("next_state contains NaN/inf")
        if not np.isfinite(self.action).all():
            raise ValueError("action contains NaN/inf")
        if not math.isfinite(float(self.reward)):
            raise ValueError("reward is not finite")


@dataclass
class EpisodeRecord:
    episode_id: int
    scenario: ScenarioSpec
    transitions: list[Transition] = field(default_factory=list)
    outcome: str = "running"

    @property
    def length(self) -> int:
        return len(self.transitions)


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


class ScenarioSampler:
    """Sample geometry-rich training starts and fixed held-out eval cases."""

    ROBOT_RADIUS_M = 0.175
    OBSTACLE_SIZE_X_M = 1.00
    OBSTACLE_SIZE_Y_M = 0.40
    WORLD_HALF_EXTENT_M = 2.50
    MIN_START_GOAL_DISTANCE_M = 0.80
    MIN_GOAL_OBSTACLE_CLEARANCE_M = 0.20
    MAX_SAMPLE_ATTEMPTS = 10_000

    # Intervals are non-overlapping: 0.60 belongs to moderate, while exactly
    # 1.00 belongs to moderate and open begins strictly above 1.00 m.
    STARTING_CLEARANCE_CLASSES = {
        "near": (0.30, 0.60),
        "moderate": (0.60, 1.00),
        "open": (1.00, math.inf),
    }

    def __init__(self, yaml_path: str | Path, seed: int) -> None:
        self._path = Path(yaml_path).expanduser().resolve()
        data = yaml.safe_load(self._path.read_text(encoding="utf-8"))
        self._groups = list(data.get("training_groups", []))
        self._eval_cases = list(data.get("evaluation_cases", []))
        if not self._groups and not self._eval_cases:
            raise ValueError("scenario YAML contains no training_groups or evaluation_cases")
        self._rng = random.Random(int(seed))
        self._sample_index = 0

        weights = [
            float(group.get("category_weight", group.get("weight", 1.0)))
            for group in self._groups
        ]
        variant_weights = [
            float(group.get("variant_weight", 1.0)) for group in self._groups
        ]
        if any(weight <= 0.0 for weight in weights + variant_weights):
            raise ValueError("all scenario and variant weights must be positive")

        for group in self._groups:
            category = str(group.get("category", "<missing>"))
            curriculum_level = int(group.get("curriculum_level", 0))
            if curriculum_level < 0:
                raise ValueError(
                    f"training group {category} has negative curriculum_level"
                )
            region = group.get("goal_region")
            if not isinstance(region, dict) or "x" not in region or "y" not in region:
                raise ValueError(f"training group {category} requires goal_region.x/y")
            for axis in ("x", "y"):
                limits = region[axis]
                if len(limits) != 2 or float(limits[0]) >= float(limits[1]):
                    raise ValueError(
                        f"training group {category} has invalid goal_region.{axis}"
                    )
            yaw_region = group.get("initial_yaw_region_rad", [-math.pi, math.pi])
            if len(yaw_region) != 2 or float(yaw_region[0]) >= float(yaw_region[1]):
                raise ValueError(
                    f"training group {category} has invalid initial_yaw_region_rad"
                )

    @property
    def categories(self) -> tuple[str, ...]:
        # Multiple difficulty variants may share one semantic category. Keep
        # the public category list unique and stable for curriculum/logging.
        return tuple(dict.fromkeys(str(group["category"]) for group in self._groups))

    @property
    def maximum_curriculum_level(self) -> int:
        return max(int(group.get("curriculum_level", 0)) for group in self._groups)

    @staticmethod
    def _dynamic_from_mapping(mapping: Optional[dict]) -> Optional[DynamicPath]:
        if not mapping:
            return None
        start = mapping["start"]
        end = mapping["end"]
        path = DynamicPath(
            obstacle=str(mapping["obstacle"]),
            start_x=float(start[0]),
            start_y=float(start[1]),
            end_x=float(end[0]),
            end_y=float(end[1]),
            speed_mps=float(mapping["speed_mps"]),
        )
        if path.length_m <= 0.0 or path.speed_mps <= 0.0:
            raise ValueError("dynamic path must have positive length and speed")
        return path

    @staticmethod
    def _obstacles_from_mapping(mapping: dict) -> tuple[ObstaclePose, ...]:
        result: list[ObstaclePose] = []
        for name in ("obstacle_1", "obstacle_2", "obstacle_3"):
            values = mapping[name]
            result.append(
                ObstaclePose(
                    name=name,
                    x=float(values[0]),
                    y=float(values[1]),
                    yaw=float(values[2]),
                )
            )
        return tuple(result)

    @staticmethod
    def _obstacles_from_records(records: list[dict]) -> tuple[ObstaclePose, ...]:
        result: list[ObstaclePose] = []
        for index, record in enumerate(records, start=1):
            footprint = tuple(
                BoxFootprint(
                    x=float(box.get("x", 0.0)),
                    y=float(box.get("y", 0.0)),
                    yaw=float(box.get("yaw", 0.0)),
                    size_x=float(box["size_x"]),
                    size_y=float(box["size_y"]),
                )
                for box in record.get("footprint", [])
            )
            result.append(
                ObstaclePose(
                    name=str(record.get("name", f"obstacle_{index}")),
                    x=float(record["x"]),
                    y=float(record["y"]),
                    yaw=float(record.get("yaw", 0.0)),
                    footprint=footprint,
                )
            )
        return tuple(result)

    @staticmethod
    def _bounded(value: float, low: float = -2.05, high: float = 2.05) -> float:
        return max(low, min(high, value))

    @classmethod
    def _circle_to_box_clearance(
        cls,
        *,
        circle_x: float,
        circle_y: float,
        circle_radius: float,
        obstacle: ObstaclePose,
    ) -> float:
        """Signed surface clearance from a circle to an oriented obstacle box."""
        dx = circle_x - obstacle.x
        dy = circle_y - obstacle.y
        c = math.cos(obstacle.yaw)
        s = math.sin(obstacle.yaw)
        local_x = c * dx + s * dy
        local_y = -s * dx + c * dy
        outside_x = max(abs(local_x) - 0.5 * cls.OBSTACLE_SIZE_X_M, 0.0)
        outside_y = max(abs(local_y) - 0.5 * cls.OBSTACLE_SIZE_Y_M, 0.0)
        return math.hypot(outside_x, outside_y) - circle_radius

    @classmethod
    def starting_clearance(cls, obstacles: Iterable[ObstaclePose]) -> float:
        """Return initial robot-footprint clearance to the nearest obstacle."""
        return min(
            cls._circle_to_box_clearance(
                circle_x=0.0,
                circle_y=0.0,
                circle_radius=cls.ROBOT_RADIUS_M,
                obstacle=obstacle,
            )
            for obstacle in obstacles
        )

    @classmethod
    def _clearance_is_in_class(cls, clearance: float, name: str) -> bool:
        low, high = cls.STARTING_CLEARANCE_CLASSES[name]
        if name == "near":
            return low <= clearance < high
        if name == "moderate":
            return low <= clearance <= high
        return clearance > low

    def _sample_goal(self, group: dict) -> tuple[float, float]:
        region = group["goal_region"]
        return (
            self._rng.uniform(float(region["x"][0]), float(region["x"][1])),
            self._rng.uniform(float(region["y"][0]), float(region["y"][1])),
        )

    def _sample_initial_yaw(self, group: dict) -> float:
        limits = group.get("initial_yaw_region_rad", [-math.pi, math.pi])
        return self._rng.uniform(float(limits[0]), float(limits[1]))

    def _sample_obstacles(self, group: dict) -> tuple[ObstaclePose, ...]:
        jitter = float(group.get("obstacle_jitter_m", 0.0))
        return tuple(
            ObstaclePose(
                obstacle.name,
                self._bounded(obstacle.x + self._rng.uniform(-jitter, jitter)),
                self._bounded(obstacle.y + self._rng.uniform(-jitter, jitter)),
                obstacle.yaw,
            )
            for obstacle in self._obstacles_from_mapping(group["obstacles"])
        )

    def sample_training(
        self, *, max_curriculum_level: Optional[int] = None
    ) -> ScenarioSpec:
        if max_curriculum_level is None:
            eligible_groups = self._groups
        else:
            eligible_groups = [
                group
                for group in self._groups
                if int(group.get("curriculum_level", 0)) <= max_curriculum_level
            ]
        if not eligible_groups:
            raise ValueError(
                f"no training groups at curriculum level <= {max_curriculum_level}"
            )

        # Choose a category first so adding several variants does not silently
        # make that category dominate the distribution. Variant weights only
        # redistribute probability within the selected category.
        groups_by_category: dict[str, list[dict]] = {}
        category_weights: dict[str, float] = {}
        for group in eligible_groups:
            category = str(group["category"])
            groups_by_category.setdefault(category, []).append(group)
            category_weight = float(
                group.get("category_weight", group.get("weight", 1.0))
            )
            previous_weight = category_weights.setdefault(category, category_weight)
            if not math.isclose(previous_weight, category_weight):
                raise ValueError(
                    f"category {category} has inconsistent category_weight values"
                )
        categories = tuple(groups_by_category)

        # Selecting the class before rejection sampling makes the accepted
        # class distribution one-third each, independent of category weights.
        clearance_class = self._rng.choice(
            tuple(self.STARTING_CLEARANCE_CLASSES.keys())
        )
        for _ in range(self.MAX_SAMPLE_ATTEMPTS):
            category = self._rng.choices(
                categories,
                weights=[category_weights[name] for name in categories],
                k=1,
            )[0]
            variants = groups_by_category[category]
            group = self._rng.choices(
                variants,
                weights=[float(item.get("variant_weight", 1.0)) for item in variants],
                k=1,
            )[0]
            obstacles = self._sample_obstacles(group)
            start_clearance = self.starting_clearance(obstacles)
            if not self._clearance_is_in_class(start_clearance, clearance_class):
                continue

            goal_x, goal_y = self._sample_goal(group)
            scenario = ScenarioSpec(
                scenario_id=(
                    f"train_{self._sample_index + 1:06d}_{category}_"
                    f"{str(group.get('variant', 'default'))}"
                ),
                category=category,
                split="train",
                goal_x=goal_x,
                goal_y=goal_y,
                obstacles=obstacles,
                dynamic=self._dynamic_from_mapping(group.get("dynamic")),
                initial_yaw=self._sample_initial_yaw(group),
                starting_clearance_class=clearance_class,
                starting_clearance_m=start_clearance,
                variant=str(group.get("variant", "default")),
                curriculum_level=int(group.get("curriculum_level", 0)),
            )
            if not self._sampled_training_scenario_is_valid(scenario):
                continue
            self._validate_scenario(scenario)
            self._sample_index += 1
            return scenario

        raise RuntimeError(
            "unable to sample a valid training scenario for starting-clearance "
            f"class {clearance_class!r} at curriculum level "
            f"{max_curriculum_level!r} after {self.MAX_SAMPLE_ATTEMPTS} attempts"
        )

    def evaluation_cases(self) -> tuple[ScenarioSpec, ...]:
        result: list[ScenarioSpec] = []
        for case in self._eval_cases:
            goal = case["goal"]
            obstacles_data = case["obstacles"]
            obstacles = (
                self._obstacles_from_records(obstacles_data)
                if isinstance(obstacles_data, list)
                else self._obstacles_from_mapping(obstacles_data)
            )
            start = case.get("start", [0.0, 0.0, 0.0])
            scenario = ScenarioSpec(
                scenario_id=str(case["id"]),
                category=str(case["category"]),
                split="eval",
                goal_x=float(goal[0]),
                goal_y=float(goal[1]),
                obstacles=obstacles,
                dynamic=self._dynamic_from_mapping(case.get("dynamic")),
                initial_yaw=float(start[2]),
                start_x=float(start[0]),
                start_y=float(start[1]),
            )
            self._validate_scenario(scenario)
            result.append(scenario)
        return tuple(result)

    @staticmethod
    def _validate_scenario(scenario: ScenarioSpec) -> None:
        goal_distance = math.hypot(
            scenario.goal_x - scenario.start_x,
            scenario.goal_y - scenario.start_y,
        )
        if goal_distance < ScenarioSampler.MIN_START_GOAL_DISTANCE_M:
            raise ValueError(
                f"scenario {scenario.scenario_id} goal is too close to origin"
            )
        goal_limit = (
            ScenarioSampler.WORLD_HALF_EXTENT_M - ScenarioSampler.ROBOT_RADIUS_M
        )
        if max(abs(scenario.goal_x), abs(scenario.goal_y)) > goal_limit:
            raise ValueError(f"scenario {scenario.scenario_id} goal outside bounds")
        if not math.isfinite(scenario.initial_yaw):
            raise ValueError(f"scenario {scenario.scenario_id} initial yaw is invalid")
        if not scenario.obstacles:
            raise ValueError("at least one obstacle pose is required")
        for obstacle in scenario.obstacles:
            if max(abs(obstacle.x), abs(obstacle.y)) > 2.325:
                raise ValueError(
                    f"scenario {scenario.scenario_id} obstacle outside bounds"
                )
            # Keep reset configuration clear of the robot footprint.
            if (
                not obstacle.footprint
                and math.hypot(
                    obstacle.x - scenario.start_x,
                    obstacle.y - scenario.start_y,
                ) < 0.45
            ):
                raise ValueError(
                    f"scenario {scenario.scenario_id} obstacle too close to start"
                )
            for box in obstacle.footprint:
                if box.size_x <= 0.0 or box.size_y <= 0.0:
                    raise ValueError("obstacle footprint sizes must be positive")

    @classmethod
    def _goal_clearance(cls, scenario: ScenarioSpec) -> float:
        clearances = [
            cls._circle_to_box_clearance(
                circle_x=scenario.goal_x,
                circle_y=scenario.goal_y,
                circle_radius=cls.ROBOT_RADIUS_M,
                obstacle=obstacle,
            )
            for obstacle in scenario.obstacles
        ]
        if scenario.dynamic is not None:
            obstacle = next(
                item
                for item in scenario.obstacles
                if item.name == scenario.dynamic.obstacle
            )
            path = scenario.dynamic

            def clearance_at(alpha: float) -> float:
                return cls._circle_to_box_clearance(
                    circle_x=scenario.goal_x,
                    circle_y=scenario.goal_y,
                    circle_radius=cls.ROBOT_RADIUS_M,
                    obstacle=ObstaclePose(
                        obstacle.name,
                        path.start_x + alpha * (path.end_x - path.start_x),
                        path.start_y + alpha * (path.end_y - path.start_y),
                        obstacle.yaw,
                    ),
                )

            # Distance to a convex box translated along a line is convex in
            # path position. Golden-section minimization therefore checks the
            # entire continuous sweep rather than a few discrete poses.
            low = 0.0
            high = 1.0
            ratio = (math.sqrt(5.0) - 1.0) * 0.5
            left = high - ratio * (high - low)
            right = low + ratio * (high - low)
            left_value = clearance_at(left)
            right_value = clearance_at(right)
            for _ in range(64):
                if left_value <= right_value:
                    high = right
                    right = left
                    right_value = left_value
                    left = high - ratio * (high - low)
                    left_value = clearance_at(left)
                else:
                    low = left
                    left = right
                    left_value = right_value
                    right = low + ratio * (high - low)
                    right_value = clearance_at(right)
            clearances.extend(
                (
                    clearance_at(0.0),
                    clearance_at(1.0),
                    clearance_at(0.5 * (low + high)),
                )
            )
        return min(clearances)

    @classmethod
    def _matches_intended_scenario_type(cls, scenario: ScenarioSpec) -> bool:
        # Every listed navigation scenario is initially goal-forward. Sampling
        # yaw is allowed to change the approach angle, but not turn it into a
        # goal-behind-the-robot case.
        local_goal_x = (
            math.cos(scenario.initial_yaw) * scenario.goal_x
            + math.sin(scenario.initial_yaw) * scenario.goal_y
        )
        if local_goal_x < 0.50:
            return False

        obstacles = {obstacle.name: obstacle for obstacle in scenario.obstacles}
        primary = obstacles["obstacle_1"]
        if scenario.category in {"frontal_block", "left_block", "right_block"}:
            return scenario.goal_x > primary.x + 0.35
        if scenario.category == "narrow_gate":
            gate_x = max(obstacles["obstacle_1"].x, obstacles["obstacle_2"].x)
            return scenario.goal_x > gate_x + 0.35
        if scenario.category == "slalom":
            return scenario.goal_x > max(item.x for item in scenario.obstacles) + 0.05
        if scenario.category == "crossing_dynamic":
            assert scenario.dynamic is not None
            return scenario.goal_x > scenario.dynamic.start_x + 0.65
        if scenario.category == "approaching_dynamic":
            return scenario.goal_x >= 1.45 and scenario.goal_y >= 0.70
        if scenario.category == "open_space":
            return scenario.goal_x >= 1.10
        return False

    @classmethod
    def _sampled_training_scenario_is_valid(cls, scenario: ScenarioSpec) -> bool:
        goal_limit = cls.WORLD_HALF_EXTENT_M - cls.ROBOT_RADIUS_M
        if max(abs(scenario.goal_x), abs(scenario.goal_y)) > goal_limit:
            return False
        if (
            math.hypot(scenario.goal_x, scenario.goal_y)
            < cls.MIN_START_GOAL_DISTANCE_M
        ):
            return False
        if cls._goal_clearance(scenario) < cls.MIN_GOAL_OBSTACLE_CLEARANCE_M:
            return False
        if not cls._matches_intended_scenario_type(scenario):
            return False
        return True


def sample_randomized_spawn(
    *,
    scenario: ScenarioSpec,
    rng: random.Random,
    position_jitter_m: float,
    minimum_offset_m: float,
    sample_attempts: int,
    robot_radius_m: float,
    world_half_extent_m: float,
    obstacle_size_x_m: float,
    obstacle_size_y_m: float,
) -> Optional[tuple[float, float, float]]:
    """Sample a safe robot position while preserving scenario clearance class."""
    if position_jitter_m < 0.0 or minimum_offset_m < 0.0:
        raise ValueError("spawn jitter and minimum offset must be non-negative")
    if sample_attempts <= 0:
        raise ValueError("sample_attempts must be positive")

    def starting_clearance(spawn_x: float, spawn_y: float) -> float:
        clearances: list[float] = []
        for obstacle in scenario.obstacles:
            obstacle_x = obstacle.x
            obstacle_y = obstacle.y
            if (
                scenario.dynamic is not None
                and obstacle.name == scenario.dynamic.obstacle
            ):
                obstacle_x = scenario.dynamic.start_x
                obstacle_y = scenario.dynamic.start_y
            boxes = obstacle.footprint or (
                BoxFootprint(0.0, 0.0, 0.0, obstacle_size_x_m, obstacle_size_y_m),
            )
            obstacle_c = math.cos(obstacle.yaw)
            obstacle_s = math.sin(obstacle.yaw)
            for box in boxes:
                box_x = obstacle_x + obstacle_c * box.x - obstacle_s * box.y
                box_y = obstacle_y + obstacle_s * box.x + obstacle_c * box.y
                box_yaw = obstacle.yaw + box.yaw
                dx = spawn_x - box_x
                dy = spawn_y - box_y
                c = math.cos(box_yaw)
                s = math.sin(box_yaw)
                local_x = c * dx + s * dy
                local_y = -s * dx + c * dy
                outside_x = max(abs(local_x) - 0.5 * box.size_x, 0.0)
                outside_y = max(abs(local_y) - 0.5 * box.size_y, 0.0)
                clearances.append(math.hypot(outside_x, outside_y) - robot_radius_m)
        return min(clearances)

    if position_jitter_m == 0.0:
        clearance = starting_clearance(scenario.start_x, scenario.start_y)
        if (
            not all(math.isfinite(value) for value in (scenario.start_x, scenario.start_y, clearance))
            or abs(scenario.start_x) + robot_radius_m >= world_half_extent_m
            or abs(scenario.start_y) + robot_radius_m >= world_half_extent_m
            or clearance <= 0.0
        ):
            return None
        return (
            scenario.start_x,
            scenario.start_y,
            clearance,
        )

    for _ in range(sample_attempts):
        spawn_x = scenario.start_x + rng.uniform(-position_jitter_m, position_jitter_m)
        spawn_y = scenario.start_y + rng.uniform(-position_jitter_m, position_jitter_m)
        if math.hypot(spawn_x - scenario.start_x, spawn_y - scenario.start_y) < minimum_offset_m:
            continue
        if abs(spawn_x) + robot_radius_m >= world_half_extent_m:
            continue
        if abs(spawn_y) + robot_radius_m >= world_half_extent_m:
            continue
        goal_dx = scenario.goal_x - spawn_x
        goal_dy = scenario.goal_y - spawn_y
        if math.hypot(goal_dx, goal_dy) < ScenarioSampler.MIN_START_GOAL_DISTANCE_M:
            continue
        clearance = starting_clearance(spawn_x, spawn_y)
        if not math.isfinite(clearance) or clearance <= 0.0:
            continue
        if scenario.starting_clearance_class in ScenarioSampler.STARTING_CLEARANCE_CLASSES:
            if not ScenarioSampler._clearance_is_in_class(
                clearance, scenario.starting_clearance_class
            ):
                continue
        local_goal_x = (
            math.cos(scenario.initial_yaw) * goal_dx
            + math.sin(scenario.initial_yaw) * goal_dy
        )
        if local_goal_x < 0.50:
            continue
        return spawn_x, spawn_y, clearance
    return None


class EpisodeReplayBuffer:
    """Replay storage that never forms recurrent sequences across episodes."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._episodes: list[EpisodeRecord] = []
        self._transition_count = 0

    @property
    def transition_count(self) -> int:
        return self._transition_count

    @property
    def episode_count(self) -> int:
        return len(self._episodes)

    def add_episode(self, episode: EpisodeRecord) -> None:
        for transition in episode.transitions:
            transition.validate()
            if transition.episode_id != episode.episode_id:
                raise ValueError("transition episode_id does not match episode")
            if transition.scenario_id != episode.scenario.scenario_id:
                raise ValueError("transition scenario_id does not match episode")

        self._episodes.append(episode)
        self._transition_count += len(episode.transitions)

        while self._transition_count > self.capacity and self._episodes:
            removed = self._episodes.pop(0)
            self._transition_count -= len(removed.transitions)

    def coverage(self) -> dict[str, dict[str, int]]:
        report: dict[str, dict[str, int]] = {}
        for episode in self._episodes:
            category = episode.scenario.category
            row = report.setdefault(
                category,
                {
                    "episodes": 0,
                    "transitions": 0,
                    "success": 0,
                    "collision": 0,
                    "timeout": 0,
                    "invalid": 0,
                },
            )
            row["episodes"] += 1
            row["transitions"] += len(episode.transitions)
            if episode.outcome in row:
                row[episode.outcome] += 1
        return report

    def _valid_windows(self, history_length: int) -> list[tuple[int, int]]:
        if history_length <= 0:
            raise ValueError("history_length must be positive")
        windows: list[tuple[int, int]] = []
        for episode_index, episode in enumerate(self._episodes):
            # Window ends at transition i. Need H state observations before a_i.
            for i in range(history_length - 1, len(episode.transitions)):
                windows.append((episode_index, i))
        return windows

    def sample_contiguous(
        self,
        *,
        batch_size: int,
        history_length: int,
        rng: Optional[random.Random] = None,
    ) -> dict[str, np.ndarray]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        windows = self._valid_windows(history_length)
        if len(windows) < batch_size:
            raise ValueError(
                f"need {batch_size} valid recurrent windows, have {len(windows)}"
            )
        rng = rng or random.Random()
        chosen = rng.sample(windows, batch_size)

        state_sequences: list[np.ndarray] = []
        next_sequences: list[np.ndarray] = []
        current_states: list[np.ndarray] = []
        actions: list[np.ndarray] = []
        rewards: list[float] = []
        dones: list[float] = []
        episode_ids: list[int] = []
        scenario_ids: list[str] = []
        categories: list[str] = []

        for episode_index, end_index in chosen:
            episode = self._episodes[episode_index]
            start_index = end_index - history_length + 1
            window = episode.transitions[start_index : end_index + 1]
            state_sequence = np.stack([t.state for t in window], axis=0)
            final_transition = window[-1]
            next_sequence = np.concatenate(
                [state_sequence[1:], final_transition.next_state[None, :]],
                axis=0,
            )

            state_sequences.append(state_sequence)
            next_sequences.append(next_sequence)
            current_states.append(final_transition.state)
            actions.append(final_transition.action)
            rewards.append(float(final_transition.reward))
            dones.append(float(final_transition.done))
            episode_ids.append(final_transition.episode_id)
            scenario_ids.append(final_transition.scenario_id)
            categories.append(final_transition.scenario_category)

        return {
            "state_sequence": np.asarray(state_sequences, dtype=np.float32),
            "next_state_sequence": np.asarray(next_sequences, dtype=np.float32),
            "current_state": np.asarray(current_states, dtype=np.float32),
            "action": np.asarray(actions, dtype=np.float32),
            "reward": np.asarray(rewards, dtype=np.float32)[:, None],
            "done": np.asarray(dones, dtype=np.float32)[:, None],
            "episode_id": np.asarray(episode_ids, dtype=np.int64),
            "scenario_id": np.asarray(scenario_ids, dtype=str),
            "scenario_category": np.asarray(categories, dtype=str),
        }

    def save_npz(self, path: str | Path) -> Path:
        output = Path(path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)

        transitions = [
            transition
            for episode in self._episodes
            for transition in episode.transitions
        ]
        if not transitions:
            np.savez_compressed(
                output,
                state=np.empty((0, OBSERVATION_DIM), dtype=np.float32),
                action=np.empty((0, ACTION_DIM), dtype=np.float32),
                reward=np.empty((0,), dtype=np.float32),
                next_state=np.empty((0, OBSERVATION_DIM), dtype=np.float32),
                done=np.empty((0,), dtype=np.uint8),
                episode_id=np.empty((0,), dtype=np.int64),
                scenario_id=np.empty((0,), dtype=str),
                scenario_category=np.empty((0,), dtype=str),
                step_index=np.empty((0,), dtype=np.int64),
                outcome=np.empty((0,), dtype=str),
            )
            return output

        np.savez_compressed(
            output,
            state=np.stack([t.state for t in transitions]).astype(np.float32),
            action=np.stack([t.action for t in transitions]).astype(np.float32),
            reward=np.asarray([t.reward for t in transitions], dtype=np.float32),
            next_state=np.stack([t.next_state for t in transitions]).astype(
                np.float32
            ),
            done=np.asarray([t.done for t in transitions], dtype=np.uint8),
            episode_id=np.asarray([t.episode_id for t in transitions], dtype=np.int64),
            scenario_id=np.asarray([t.scenario_id for t in transitions], dtype=str),
            scenario_category=np.asarray(
                [t.scenario_category for t in transitions], dtype=str
            ),
            step_index=np.asarray([t.step_index for t in transitions], dtype=np.int64),
            outcome=np.asarray([t.outcome for t in transitions], dtype=str),
        )
        return output


def circle_intersects_oriented_box(
    *,
    circle_x: float,
    circle_y: float,
    circle_radius: float,
    box_x: float,
    box_y: float,
    box_yaw: float,
    box_size_x: float,
    box_size_y: float,
) -> bool:
    """Exact 2-D circle versus oriented rectangle intersection test."""
    dx = circle_x - box_x
    dy = circle_y - box_y
    c = math.cos(-box_yaw)
    s = math.sin(-box_yaw)
    local_x = c * dx - s * dy
    local_y = s * dx + c * dy

    half_x = box_size_x * 0.5
    half_y = box_size_y * 0.5
    closest_x = max(-half_x, min(half_x, local_x))
    closest_y = max(-half_y, min(half_y, local_y))
    err_x = local_x - closest_x
    err_y = local_y - closest_y
    return err_x * err_x + err_y * err_y <= circle_radius * circle_radius


def contact_collision_reason(
    collision_pairs: Iterable[tuple[str, str]], *, robot_base_collision: str
) -> Optional[str]:
    """Return deterministic evidence when the robot base is in a contact pair."""
    others: set[str] = set()
    for first, second in collision_pairs:
        if first == robot_base_collision and second:
            others.add(second)
        elif second == robot_base_collision and first:
            others.add(first)
    if not others:
        return None
    return "contact:" + ",".join(sorted(others))


def contact_matches_collision_geometry(
    contact_reason: str, geometry_reason: str | None
) -> bool:
    """Reject delayed Gazebo contact pairs that do not match current poses."""
    if geometry_reason is None:
        return False
    if geometry_reason.startswith("boundary:"):
        return True
    if not geometry_reason.startswith("obstacle:") or not contact_reason.startswith("contact:"):
        return False
    obstacle = geometry_reason.removeprefix("obstacle:")
    return any(
        name.startswith(obstacle + "::")
        for name in contact_reason.removeprefix("contact:").split(",")
    )


def nearest_dynamic_distance(
    robot_x: float,
    robot_y: float,
    scenario: ScenarioSpec,
    dynamic_xy: Optional[tuple[float, float]],
) -> Optional[float]:
    if scenario.dynamic is None or dynamic_xy is None:
        return None
    return math.hypot(robot_x - dynamic_xy[0], robot_y - dynamic_xy[1])
