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












from core.gazebo_interface import (circle_intersects_oriented_box, contact_collision_reason,
                                    contact_matches_collision_geometry)
from core.scenario_manager import nearest_dynamic_distance
