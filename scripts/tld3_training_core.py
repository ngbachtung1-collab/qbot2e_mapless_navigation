#!/usr/bin/env python3
"""Scenario sampling, reward, and episode-safe replay for simulation_07."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional
import math
import random

import numpy as np
import yaml

from core.replay_buffer import ACTION_DIM, OBSERVATION_DIM, Transition, EpisodeRecord, EpisodeReplayBuffer
from core.scenario_manager import (BoxFootprint, ObstaclePose, DynamicPath, ScenarioSpec,
                                   ScenarioSampler, sample_randomized_spawn)
from core.reward import (RewardConfig, RewardResult, static_proximity_reward, goal_component, collision_component, progress_component, compute_reward)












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
