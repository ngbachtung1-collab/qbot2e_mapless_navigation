"""Fail-closed authoritative Sim09 result for one accepted expert tick."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sim09_step_evaluator import depth_collision_guard, evaluate_sim09_step
from tld3_training_core import RewardConfig


@dataclass(frozen=True)
class Sim09ExpertAuthorityConfig:
    goal_threshold_m: float
    maximum_episode_steps: int
    reward_config: RewardConfig
    step_penalty: float
    reward_scale: float
    depth_near_range_m: float
    depth_far_range_m: float
    static_collision_distance_m: float
    static_safe_distance_m: float
    static_proximity_max_penalty: float


@dataclass(frozen=True)
class SuccessorEvidence:
    """One source-stamped observation retained across ROS topic reordering."""

    observation_source_stamp_ns: int
    goal_distance_m: float
    nearest_depth_normalized: float
    collision: bool


class SuccessorEvidenceBuffer:
    """Keep recent source facts so tick and observation topics need not race."""

    def __init__(self, maximum_entries: int = 128) -> None:
        if maximum_entries <= 0:
            raise ValueError("maximum_entries must be positive")
        self._maximum_entries = maximum_entries
        self._entries: dict[int, SuccessorEvidence] = {}

    def reset(self) -> None:
        self._entries.clear()

    def add(self, evidence: SuccessorEvidence) -> bool:
        """Store one source observation and report whether it was new.

        Collision is arrival-interval evidence, not an attribute of the raw
        source observation.  A transport replay of an already stored source
        frame can therefore legitimately arrive after a contact callback has
        set its collision flag.  Deduplicate that replay without consuming the
        flag; it belongs to the next genuinely newer source frame.
        """
        existing = self._entries.get(evidence.observation_source_stamp_ns)
        if existing is not None:
            if (evidence.goal_distance_m != existing.goal_distance_m
                    or evidence.nearest_depth_normalized
                    != existing.nearest_depth_normalized):
                raise ValueError(
                    "conflicting source observation timestamp "
                    f"stamp={evidence.observation_source_stamp_ns} "
                    f"existing=(goal={existing.goal_distance_m:.9g},"
                    f"nearest={existing.nearest_depth_normalized:.9g}) "
                    f"incoming=(goal={evidence.goal_distance_m:.9g},"
                    f"nearest={evidence.nearest_depth_normalized:.9g})")
            return False
        self._entries[evidence.observation_source_stamp_ns] = evidence
        if len(self._entries) > self._maximum_entries:
            del self._entries[min(self._entries)]
        return True

    def first_strictly_after(self, stamp_ns: int) -> SuccessorEvidence | None:
        eligible = [key for key in self._entries if key > stamp_ns]
        return None if not eligible else self._entries[min(eligible)]


class Sim09ExpertTickAuthority:
    """Match an accepted tick to exactly its first later observation.

    Dynamic-clearance values must be supplied together, or both omitted.  A
    ROS host must reject dynamic scenes when it has no independent source for
    those values.
    """

    def __init__(self, config: Sim09ExpertAuthorityConfig) -> None:
        if config.maximum_episode_steps <= 0:
            raise ValueError("maximum_episode_steps must be positive")
        self.config = config
        self._pending: dict[str, Any] | None = None
        self._completed_steps = 0

    @property
    def has_pending_tick(self) -> bool:
        return self._pending is not None

    @property
    def pending_tick(self) -> dict[str, Any]:
        if self._pending is None:
            raise RuntimeError("no accepted tick awaits a successor observation")
        return dict(self._pending)

    def accept_tick(self, tick: dict[str, Any]) -> None:
        if self._pending is not None:
            raise RuntimeError("a prior accepted tick lacks its successor observation")
        self._pending = dict(tick)

    def evaluate_successor(self, *, observation_source_stamp_ns: int,
                           goal_distance_m: float, nearest_depth_normalized: float,
                           collision: bool, previous_dynamic_distance_m: float | None = None,
                           current_dynamic_distance_m: float | None = None,
                           nearest_laser_distance_m: float | None = None,
                           laser_stamp_ns: int = 0, laser_status: str = "invalid") -> dict[str, object]:
        tick = self._pending
        if tick is None:
            raise RuntimeError("no accepted tick awaits a successor observation")
        if observation_source_stamp_ns <= int(tick["observation_source_stamp_ns"]):
            raise ValueError("successor observation must be strictly later than accepted tick observation")
        if (previous_dynamic_distance_m is None) != (current_dynamic_distance_m is None):
            raise ValueError("dynamic-clearance evidence must be present for both observations or neither")
        collision = bool(collision) or (self.config.reward_config.reward_mode == "SIMPLE_STATIC_V1" and depth_collision_guard(
            nearest_depth_normalized=float(nearest_depth_normalized),
            depth_near_range_m=self.config.depth_near_range_m,
            depth_far_range_m=self.config.depth_far_range_m,
            static_collision_distance_m=self.config.static_collision_distance_m,
        ))
        evaluation = evaluate_sim09_step(
            previous_goal_distance_m=float(tick["goal_distance_m"]),
            current_goal_distance_m=float(goal_distance_m), collision=collision,
            goal_threshold_m=self.config.goal_threshold_m,
            episode_step_limit=(self._completed_steps + 1) >= self.config.maximum_episode_steps,
            environment_step_limit=False, reward_config=self.config.reward_config,
            previous_dynamic_distance_m=previous_dynamic_distance_m,
            current_dynamic_distance_m=current_dynamic_distance_m,
            step_penalty=self.config.step_penalty, reward_scale=self.config.reward_scale,
            nearest_depth_normalized=float(nearest_depth_normalized),
            depth_near_range_m=self.config.depth_near_range_m,
            depth_far_range_m=self.config.depth_far_range_m,
            static_collision_distance_m=self.config.static_collision_distance_m,
            static_safe_distance_m=self.config.static_safe_distance_m,
            static_proximity_max_penalty=self.config.static_proximity_max_penalty,
            nearest_laser_distance_m=nearest_laser_distance_m,
            laser_stamp_ns=laser_stamp_ns, laser_status=laser_status,
        )
        self._pending = None
        self._completed_steps += 1
        return evaluation.recorder_result(observation_source_stamp_ns)

    def reset_episode(self) -> None:
        if self._pending is not None:
            raise RuntimeError("cannot reset while an accepted tick awaits its successor")
        self._completed_steps = 0
