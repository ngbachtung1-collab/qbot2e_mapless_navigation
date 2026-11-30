#!/usr/bin/env python3
"""Deterministic rectangle trace regression for the EH8 Sim09 handoff.

This is deliberately offline: it compares the frozen legacy scenario record
with the approved handler-bound runtime record while replaying the exact
Sim09 warm-up action and reward equations.  It neither starts Gazebo nor
inserts transitions into replay.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import yaml

from sim09_handler_binding import load_binding
from tld3_training_core import RewardConfig, compute_reward, static_proximity_reward


class TraceRegressionError(ValueError):
    pass


@dataclass(frozen=True)
class RectangleFixture:
    scenario_id: str
    start_x: float
    start_y: float
    start_yaw: float
    goal_x: float
    goal_y: float
    obstacle_id: str
    obstacle_x: float
    obstacle_y: float
    obstacle_yaw: float
    size_x: float
    size_y: float


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_ros_parameters(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        return dict(data["qbot_tld3_trainer"]["ros__parameters"])
    except (KeyError, TypeError) as exc:
        raise TraceRegressionError("invalid Sim09 parameter file") from exc


def load_legacy_rectangle(
    scenario_path: Path, library_path: Path, scenario_id: str
) -> RectangleFixture:
    scenarios = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
    rows = [row for row in scenarios.get("scenarios", []) if row.get("scenario_id") == scenario_id]
    if len(rows) != 1:
        raise TraceRegressionError(f"legacy scenario is not unique: {scenario_id}")
    row = rows[0]
    obstacles = row.get("obstacles", [])
    if len(obstacles) != 1:
        raise TraceRegressionError("rectangle regression requires exactly one obstacle")
    obstacle = obstacles[0]
    library = yaml.safe_load(library_path.read_text(encoding="utf-8")).get("obstacles", {})
    shape = library.get(obstacle.get("library_key"))
    if not isinstance(shape, dict) or shape.get("primitive") != "box":
        raise TraceRegressionError("rectangle regression requires a primitive box")
    size = shape.get("size_xyz")
    if not isinstance(size, list) or len(size) != 3:
        raise TraceRegressionError("legacy box has invalid dimensions")
    return RectangleFixture(
        scenario_id=str(row["scenario_id"]),
        start_x=float(row["start"]["x"]), start_y=float(row["start"]["y"]),
        start_yaw=float(row["start"]["yaw"]), goal_x=float(row["goal"]["x"]),
        goal_y=float(row["goal"]["y"]), obstacle_id=str(obstacle["obstacle_id"]),
        obstacle_x=float(obstacle["x"]), obstacle_y=float(obstacle["y"]),
        obstacle_yaw=float(obstacle["yaw"]), size_x=float(size[0]), size_y=float(size[1]),
    )


def _handler_rectangle(binding: Any) -> RectangleFixture:
    spec = binding.runtime.spec
    if len(spec.obstacles) != 1 or len(spec.obstacles[0].footprint) != 1:
        raise TraceRegressionError("handler fixture is not one rectangle")
    obstacle = spec.obstacles[0]
    box = obstacle.footprint[0]
    if any(abs(value) > 1.0e-15 for value in (box.x, box.y, box.yaw)):
        raise TraceRegressionError("handler rectangle has a nonzero compound-local pose")
    return RectangleFixture(
        scenario_id=spec.scenario_id,
        start_x=spec.start_x, start_y=spec.start_y, start_yaw=spec.initial_yaw,
        goal_x=spec.goal_x, goal_y=spec.goal_y, obstacle_id=obstacle.name,
        obstacle_x=obstacle.x, obstacle_y=obstacle.y, obstacle_yaw=obstacle.yaw,
        size_x=box.size_x, size_y=box.size_y,
    )


def _require_fixture_match(old: RectangleFixture, new: RectangleFixture) -> None:
    if old.scenario_id != new.scenario_id or old.obstacle_id != new.obstacle_id:
        raise TraceRegressionError("legacy and handler scenario identities differ")
    for field in (
        "start_x", "start_y", "start_yaw", "goal_x", "goal_y", "obstacle_x",
        "obstacle_y", "obstacle_yaw", "size_x", "size_y",
    ):
        if not math.isclose(getattr(old, field), getattr(new, field), rel_tol=0.0, abs_tol=1.0e-12):
            raise TraceRegressionError(f"legacy and handler geometry differ at {field}")


def _warmup_actions(*, seed: int, count: int, hold_steps: int,
                    minimum_speed: float, maximum_speed: float,
                    goal_angle_normalized: float) -> list[np.ndarray]:
    if maximum_speed <= 0.0 or hold_steps <= 0:
        raise TraceRegressionError("invalid action mapping parameters")
    rng = random.Random(seed)
    minimum_norm = minimum_speed / maximum_speed
    held: np.ndarray | None = None
    remaining = 0
    result: list[np.ndarray] = []
    for _ in range(count):
        if held is None or remaining <= 0:
            v_norm = rng.uniform(minimum_norm, 1.0)
            random_turn = rng.uniform(-1.0, 1.0)
            omega_norm = max(-1.0, min(1.0, 0.65 * goal_angle_normalized + 0.35 * random_turn))
            held = np.asarray([v_norm, omega_norm], dtype=np.float32)
            remaining = hold_steps
        remaining -= 1
        result.append(held.copy())
    return result


def _run_trace(fixture: RectangleFixture, parameters: dict[str, Any]) -> dict[str, Any]:
    step_count = 12
    initial_distance = math.hypot(fixture.goal_x - fixture.start_x, fixture.goal_y - fixture.start_y)
    final_distance = min(float(parameters["goal_threshold_m"]) * 0.5, 0.05)
    distances = np.linspace(initial_distance, final_distance, step_count + 1, dtype=np.float64)
    goal_bearing = math.atan2(fixture.goal_y - fixture.start_y, fixture.goal_x - fixture.start_x)
    heading_error = math.atan2(math.sin(goal_bearing - fixture.start_yaw), math.cos(goal_bearing - fixture.start_yaw))
    goal_angle_normalized = max(-1.0, min(1.0, heading_error / math.pi))
    actions = _warmup_actions(
        seed=int(parameters["exploration_seed"]), count=step_count,
        hold_steps=int(parameters["action_hold_steps"]),
        minimum_speed=float(parameters["minimum_linear_speed_mps"]),
        maximum_speed=float(parameters["maximum_linear_speed_mps"]),
        goal_angle_normalized=goal_angle_normalized,
    )
    reward_config = RewardConfig(
        goal_reward=float(parameters["reward_goal"]),
        collision_reward=float(parameters["reward_collision"]),
        progress_gain=float(parameters["reward_progress_gain"]),
        timeout_reward=float(parameters["reward_timeout"]),
        dynamic_clearance_gain=float(parameters["dynamic_clearance_gain"]),
        dynamic_influence_distance_m=float(parameters["dynamic_influence_distance_m"]),
    )
    rows: list[dict[str, Any]] = []
    for index, action in enumerate(actions):
        success = index == step_count - 1
        reward = compute_reward(
            previous_goal_distance_m=float(distances[index]),
            current_goal_distance_m=float(distances[index + 1]),
            success=success, collision=False, timeout=False, config=reward_config,
        )
        # Exercise both zero and nonzero proximity branches with fixed sensor
        # inputs. These are trace stimuli, not invented observations or data.
        depth_norm = 0.02 + 0.78 * index / (step_count - 1)
        nearest = float(parameters["depth_near_range_m"]) + depth_norm * (
            float(parameters["depth_far_range_m"]) - float(parameters["depth_near_range_m"])
        )
        proximity = 0.0 if success else static_proximity_reward(
            minimum_distance_m=nearest,
            collision_distance_m=float(parameters["static_collision_distance_m"]),
            safe_distance_m=float(parameters["static_safe_distance_m"]),
            maximum_penalty=float(parameters["static_proximity_max_penalty"]),
        )
        time_penalty = 0.0 if success else float(parameters["step_penalty"])
        real_reward = float(reward.total - time_penalty + proximity)
        training_reward = float(float(parameters["reward_scale"]) * real_reward)
        rows.append({
            "step_index": index,
            "normalized_action": [float(action[0]), float(action[1])],
            "physical_command": [
                float(action[0]) * float(parameters["maximum_linear_speed_mps"]),
                float(action[1]) * float(parameters["maximum_angular_speed_radps"]),
            ],
            "reward_components": {
                "environment_total": reward.total, "progress": reward.progress,
                "dynamic_clearance": reward.dynamic_clearance, "terminal": reward.terminal,
                "time_penalty": time_penalty, "static_proximity": proximity,
                "real_reward": real_reward, "training_reward": training_reward,
            },
            "outcome": "success" if success else "running",
        })
    return {
        "scenario_id": fixture.scenario_id,
        "steps": rows,
        "reward_total": float(sum(row["reward_components"]["training_reward"] for row in rows)),
        "outcome": rows[-1]["outcome"],
    }


def _compare_traces(old: dict[str, Any], new: dict[str, Any]) -> dict[str, float]:
    if old["scenario_id"] != new["scenario_id"] or old["outcome"] != new["outcome"]:
        raise TraceRegressionError("scenario identity or terminal outcome changed")
    if len(old["steps"]) != len(new["steps"]):
        raise TraceRegressionError("trace lengths differ")
    max_action_delta = 0.0
    max_reward_delta = 0.0
    for old_row, new_row in zip(old["steps"], new["steps"]):
        if old_row["outcome"] != new_row["outcome"]:
            raise TraceRegressionError("per-step terminal outcome changed")
        action_delta = float(np.max(np.abs(
            np.asarray(old_row["normalized_action"], dtype=np.float32)
            - np.asarray(new_row["normalized_action"], dtype=np.float32)
        )))
        max_action_delta = max(max_action_delta, action_delta)
        for name, old_value in old_row["reward_components"].items():
            max_reward_delta = max(max_reward_delta, abs(float(old_value) - float(new_row["reward_components"][name])))
    total_delta = abs(float(old["reward_total"]) - float(new["reward_total"]))
    # Actions are stored as float32 in production. Reward calculations use
    # Python binary64. These tolerances are tighter than one representable
    # unit at ordinary trace magnitudes and are reported with the evidence.
    action_tolerance = float(np.finfo(np.float32).eps)
    reward_tolerance = 1.0e-12
    if max_action_delta > action_tolerance or max_reward_delta > reward_tolerance or total_delta > reward_tolerance:
        raise TraceRegressionError("handler trace exceeds verified numeric tolerances")
    return {
        "action_abs_tolerance": action_tolerance,
        "reward_abs_tolerance": reward_tolerance,
        "max_normalized_action_delta": max_action_delta,
        "max_reward_component_delta": max_reward_delta,
        "reward_total_delta": total_delta,
    }


def run_regression(*, root: Path, scenario_instance_id: str) -> dict[str, Any]:
    root = root.resolve()
    handoff = root / "dataset/scenario_design/results/handoff_approved"
    manifest = handoff / "scenario_manifest.jsonl"
    handoff_index = handoff / "scenario_handoff_index.json"
    materializations = root / "dataset/scenario_design/generated/materialization_index.json"
    legacy_scenarios = root / "real_test/scenarios/scenarios.yaml"
    obstacle_library = root / "real_test/obstacle_library.yaml"
    parameter_path = root / "params/qbot2e_sim09_training.yaml"
    binding = load_binding(
        manifest_path=manifest, handoff_index_path=handoff_index,
        materialization_index_path=materializations,
        scenario_instance_id=scenario_instance_id, purpose="PILOT",
        request_id="EH8_RECTANGLE_TRACE_REGRESSION",
    )
    legacy = load_legacy_rectangle(legacy_scenarios, obstacle_library, binding.runtime.source_scenario_id)
    handler = _handler_rectangle(binding)
    _require_fixture_match(legacy, handler)
    parameters = _load_ros_parameters(parameter_path)
    old_trace = _run_trace(legacy, parameters)
    new_trace = _run_trace(handler, parameters)
    comparison = _compare_traces(old_trace, new_trace)
    return {
        "schema_version": "eh8-rectangle-trace-1.0",
        "status": "PASS_OFFLINE_DETERMINISTIC_REGRESSION",
        "does_not_authorize_collection_or_training": True,
        "scenario_instance_id": binding.runtime.scenario_instance_id,
        "source_scenario_id": binding.runtime.source_scenario_id,
        "catalog_sha256": binding.runtime.catalog_sha256,
        "configuration_hash": binding.runtime.configuration_hash,
        "source_hashes": {
            "legacy_scenarios_sha256": _sha256(legacy_scenarios),
            "obstacle_library_sha256": _sha256(obstacle_library),
            "sim09_parameters_sha256": _sha256(parameter_path),
            "world_sha256": binding.runtime.world_sha256,
        },
        "geometry": asdict(handler),
        "controller": {
            "kind": "SIM09_SEEDED_WARMUP_RULE",
            "seed": int(parameters["exploration_seed"]),
            "action_hold_steps": int(parameters["action_hold_steps"]),
        },
        "comparison": comparison,
        "legacy_trace": old_trace,
        "handler_trace": new_trace,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--scenario-instance-id", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_regression(root=args.root, scenario_instance_id=args.scenario_instance_id)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(rendered, encoding="utf-8")
        temporary.replace(args.output)
    print(rendered, end="")


if __name__ == "__main__":
    main()
