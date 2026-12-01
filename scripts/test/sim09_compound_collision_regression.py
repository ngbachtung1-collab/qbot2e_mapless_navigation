#!/usr/bin/env python3
"""Offline EH8 proof for Sim09 compound-obstacle collision geometry.

The check binds approved L and V scenarios, proves that their runtime box
components match the certified Gazebo materialization, and compares their
circle-union collision result with the retired single-rectangle fallback.
It does not start Gazebo, issue commands, create replay, collect data, or
train a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import yaml

from core.scenario_manager import load_binding
from core.reward import RewardConfig, compute_reward
from core.scenario_manager import BoxFootprint
from core.gazebo_interface import circle_intersects_oriented_box


class CompoundCollisionRegressionError(ValueError):
    pass


DEFAULT_FIXTURES = (
    ("CAND_bf92b3c18737355e", "PILOT", "L_SHAPE"),
    ("CAND_19b9ec3aeca39a12", "EVAL", "V_SHAPE"),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parameters(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        return dict(data["qbot_tld3_trainer"]["ros__parameters"])
    except (KeyError, TypeError) as exc:
        raise CompoundCollisionRegressionError("invalid Sim09 parameter file") from exc


def _component_intersects(x: float, y: float, radius: float, box: BoxFootprint) -> bool:
    return circle_intersects_oriented_box(
        circle_x=x, circle_y=y, circle_radius=radius,
        box_x=box.x, box_y=box.y, box_yaw=box.yaw,
        box_size_x=box.size_x, box_size_y=box.size_y,
    )


def compound_intersects(x: float, y: float, radius: float,
                        footprint: tuple[BoxFootprint, ...]) -> bool:
    """Production-equivalent union test in an obstacle's local frame."""
    return any(_component_intersects(x, y, radius, box) for box in footprint)


def _materialized_components(path: Path) -> tuple[BoxFootprint, ...]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    obstacles = manifest.get("obstacles", [])
    if len(obstacles) != 1:
        raise CompoundCollisionRegressionError("fixture must contain exactly one obstacle")
    components = obstacles[0].get("components", [])
    result = []
    for component in components:
        pose = component.get("pose")
        size = component.get("size")
        if not isinstance(pose, list) or len(pose) != 6 or not isinstance(size, list) or len(size) != 3:
            raise CompoundCollisionRegressionError("invalid materialized component")
        result.append(BoxFootprint(
            x=float(pose[0]), y=float(pose[1]), yaw=float(pose[5]),
            size_x=float(size[0]), size_y=float(size[1]),
        ))
    return tuple(result)


def _assert_materialization_match(runtime: tuple[BoxFootprint, ...],
                                  materialized: tuple[BoxFootprint, ...]) -> None:
    if len(runtime) != 2 or len(materialized) != 2:
        raise CompoundCollisionRegressionError("compound fixture must have two components")
    for index, (actual, expected) in enumerate(zip(runtime, materialized), start=1):
        for field in ("x", "y", "yaw", "size_x", "size_y"):
            if not math.isclose(getattr(actual, field), getattr(expected, field),
                                rel_tol=0.0, abs_tol=1.0e-12):
                raise CompoundCollisionRegressionError(
                    f"runtime/materialization mismatch: component {index} {field}"
                )


def _probe_grid(*, footprint: tuple[BoxFootprint, ...], radius: float,
                legacy_size_x: float, legacy_size_y: float) -> dict[str, Any]:
    step = 0.025
    extent = 1.25
    counts = {"both_clear": 0, "both_collision": 0,
              "legacy_false_negative": 0, "legacy_false_positive": 0}
    examples: dict[str, list[list[float]]] = {
        "legacy_false_negative": [], "legacy_false_positive": [],
    }
    limit = int(round(2.0 * extent / step))
    for ix in range(limit + 1):
        x = -extent + ix * step
        for iy in range(limit + 1):
            y = -extent + iy * step
            compound = compound_intersects(x, y, radius, footprint)
            legacy = circle_intersects_oriented_box(
                circle_x=x, circle_y=y, circle_radius=radius,
                box_x=0.0, box_y=0.0, box_yaw=0.0,
                box_size_x=legacy_size_x, box_size_y=legacy_size_y,
            )
            if compound and not legacy:
                key = "legacy_false_negative"
            elif legacy and not compound:
                key = "legacy_false_positive"
            elif compound:
                key = "both_collision"
            else:
                key = "both_clear"
            counts[key] += 1
            if key in examples and len(examples[key]) < 5:
                examples[key].append([round(x, 6), round(y, 6)])
    if counts["legacy_false_negative"] + counts["legacy_false_positive"] == 0:
        raise CompoundCollisionRegressionError("compound geometry is indistinguishable from fallback")
    arm_centers = []
    for box in footprint:
        hit = compound_intersects(box.x, box.y, radius, footprint)
        if not hit:
            raise CompoundCollisionRegressionError("component center was not collision-positive")
        arm_centers.append({"local_xy": [box.x, box.y], "collision": hit})
    return {
        "grid": {"extent_m": extent, "step_m": step, "sample_count": (limit + 1) ** 2},
        "classification_counts": counts,
        "mismatch_examples_local_xy_m": examples,
        "component_center_probes": arm_centers,
    }


def _collision_reward(parameters: dict[str, Any]) -> dict[str, float]:
    config = RewardConfig(
        goal_reward=float(parameters["reward_goal"]),
        collision_reward=float(parameters["reward_collision"]),
        progress_gain=float(parameters["reward_progress_gain"]),
        timeout_reward=float(parameters["reward_timeout"]),
        dynamic_clearance_gain=float(parameters["dynamic_clearance_gain"]),
        dynamic_influence_distance_m=float(parameters["dynamic_influence_distance_m"]),
    )
    reward = compute_reward(
        previous_goal_distance_m=1.0, current_goal_distance_m=0.9,
        success=False, collision=True, timeout=False, config=config,
    )
    expected = float(parameters["reward_collision"])
    if reward.terminal != expected or reward.total != expected:
        raise CompoundCollisionRegressionError("collision reward semantics changed")
    return {
        "terminal_reward": reward.terminal,
        "real_reward_before_nonterminal_terms": reward.total,
        "training_reward": reward.total * float(parameters["reward_scale"]),
    }


def run_regression(*, root: Path) -> dict[str, Any]:
    root = root.resolve()
    handoff = root / "dataset/scenario_design/results/handoff_approved"
    manifest = handoff / "scenario_manifest.jsonl"
    handoff_index = handoff / "scenario_handoff_index.json"
    materialization_index = root / "dataset/scenario_design/generated/materialization_index.json"
    parameter_path = root / "params/qbot2e_sim09_training.yaml"
    parameters = _parameters(parameter_path)
    radius = float(parameters["robot_radius_m"])
    fixtures = []
    for scenario_id, purpose, expected_variant in DEFAULT_FIXTURES:
        binding = load_binding(
            manifest_path=manifest, handoff_index_path=handoff_index,
            materialization_index_path=materialization_index,
            scenario_instance_id=scenario_id, purpose=purpose,
            request_id=f"EH8_COMPOUND_{expected_variant}",
        )
        spec = binding.runtime.spec
        if expected_variant not in spec.variant or len(spec.obstacles) != 1:
            raise CompoundCollisionRegressionError("unexpected compound fixture identity")
        footprint = spec.obstacles[0].footprint
        materialization_path = Path(binding.runtime.materialization_manifest_path)
        materialized = _materialized_components(materialization_path)
        _assert_materialization_match(footprint, materialized)
        probes = _probe_grid(
            footprint=footprint, radius=radius,
            legacy_size_x=float(parameters["obstacle_size_x_m"]),
            legacy_size_y=float(parameters["obstacle_size_y_m"]),
        )
        fixtures.append({
            "scenario_instance_id": scenario_id,
            "source_scenario_id": binding.runtime.source_scenario_id,
            "variant": expected_variant,
            "partition": binding.partition,
            "purpose": purpose,
            "training_eligible": binding.partition == "TRAIN_POOL",
            "world_sha256": binding.runtime.world_sha256,
            "materialization_manifest_sha256": _sha256(materialization_path),
            "runtime_components": [
                {"x": box.x, "y": box.y, "yaw_rad": box.yaw,
                 "size_x": box.size_x, "size_y": box.size_y}
                for box in footprint
            ],
            "runtime_matches_certified_materialization": True,
            "probes": probes,
        })
    return {
        "schema_version": "eh8-compound-collision-regression-1.0",
        "status": "PASS_OFFLINE_GEOMETRIC_REGRESSION",
        "scope": "SIM09_CIRCLE_VS_CERTIFIED_COMPONENT_UNION",
        "does_not_claim_live_contact_sensor_evidence": True,
        "does_not_authorize_collection_or_training": True,
        "robot_radius_m": radius,
        "retired_fallback_rectangle_m": [
            float(parameters["obstacle_size_x_m"]),
            float(parameters["obstacle_size_y_m"]),
        ],
        "collision_reward_semantics": _collision_reward(parameters),
        "source_hashes": {
            "scenario_manifest_sha256": _sha256(manifest),
            "handoff_index_sha256": _sha256(handoff_index),
            "materialization_index_sha256": _sha256(materialization_index),
            "sim09_parameters_sha256": _sha256(parameter_path),
        },
        "fixtures": fixtures,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_regression(root=args.root)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(rendered, encoding="utf-8")
        temporary.replace(args.output)
    print(rendered, end="")


if __name__ == "__main__":
    main()
