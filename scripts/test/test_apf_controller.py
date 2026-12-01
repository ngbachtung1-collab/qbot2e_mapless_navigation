#!/usr/bin/env python3
"""Run the APF software-surface acceptance rules without Gazebo."""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
import sys
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.controllers import (
    DEPTH_FAR_M,
    DEPTH_NEAR_M,
    FORCE_EPSILON,
    GOAL_THRESHOLD_M,
    OBSTACLE_INFLUENCE_M,
    SECTOR_COUNT,
    V_MAX_MPS,
    W_MAX_RADPS,
    APFController,
    compute_apf_command,
    reconstruct_depths,
)


OPEN_SECTORS = [1.0] * SECTOR_COUNT


def normalized_depth(distance_m: float) -> float:
    return (distance_m - DEPTH_NEAR_M) / (DEPTH_FAR_M - DEPTH_NEAR_M)


def obstacle_scene(indices: tuple[int, ...], distance_m: float) -> list[float]:
    sectors = OPEN_SECTORS.copy()
    for index in indices:
        sectors[index] = normalized_depth(distance_m)
    return sectors


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def require_raises(error_type: type[BaseException], operation: Callable[[], object]) -> None:
    try:
        operation()
    except error_type:
        return
    except Exception as error:
        raise AssertionError(
            f"expected {error_type.__name__}, received {type(error).__name__}"
        ) from error
    raise AssertionError(f"expected {error_type.__name__}, but no error was raised")


def rule_01_input_shape_and_range() -> None:
    require(len(reconstruct_depths(OPEN_SECTORS)) == 18, "valid input was rejected")
    require_raises(ValueError, lambda: reconstruct_depths([1.0] * 17))
    require_raises(ValueError, lambda: reconstruct_depths([1.0] * 19))
    for invalid in (-1.0e-9, 1.0 + 1.0e-9, math.nan, math.inf, -math.inf):
        sectors = OPEN_SECTORS.copy()
        sectors[4] = invalid
        require_raises(ValueError, lambda values=sectors: reconstruct_depths(values))


def rule_02_depth_reconstruction() -> None:
    near = reconstruct_depths([0.0] * SECTOR_COUNT)
    far = reconstruct_depths([1.0] * SECTOR_COUNT)
    require(all(value == 0.50 for value in near), "s=0 did not reconstruct to 0.50 m")
    require(all(value == 6.00 for value in far), "s=1 did not reconstruct to 6.00 m")
    sample = OPEN_SECTORS.copy()
    sample[0] = 0.20
    require(math.isclose(reconstruct_depths(sample)[0], 1.60), "reconstruction equation failed")


def rule_03_open_space_forward() -> None:
    result = compute_apf_command(OPEN_SECTORS, 2.0, 0.0)
    require(math.isclose(result.linear_velocity_mps, 0.50, abs_tol=1.0e-12), "v != 0.50")
    require(math.isclose(result.angular_velocity_radps, 0.0, abs_tol=1.0e-12), "omega != 0")


def rule_04_goal_left() -> None:
    result = compute_apf_command(OPEN_SECTORS, 2.0, math.radians(30.0))
    require(result.angular_velocity_radps > 0.0, "left goal did not cause a left turn")


def rule_05_goal_right() -> None:
    result = compute_apf_command(OPEN_SECTORS, 2.0, math.radians(-30.0))
    require(result.angular_velocity_radps < 0.0, "right goal did not cause a right turn")


def rule_06_left_obstacle() -> None:
    result = compute_apf_command(obstacle_scene((2, 3), 0.70), 2.0, 0.0)
    require(result.angular_velocity_radps < 0.0, "left obstacle did not cause a right turn")


def rule_07_right_obstacle() -> None:
    result = compute_apf_command(obstacle_scene((14, 15), 0.70), 2.0, 0.0)
    require(result.angular_velocity_radps > 0.0, "right obstacle did not cause a left turn")


def rule_08_symmetry() -> None:
    result = compute_apf_command(obstacle_scene((2, 15), 0.70), 2.0, 0.0)
    require(
        math.isclose(result.angular_velocity_radps, 0.0, abs_tol=1.0e-12),
        f"symmetric scene has omega={result.angular_velocity_radps}",
    )


def rule_09_influence_boundary() -> None:
    result = compute_apf_command(obstacle_scene((8,), 1.30), 2.0, 0.0)
    require(result.active_repulsive_sectors == 0, "1.30 m obstacle was active")
    require(result.repulsive_force_x == 0.0 and result.repulsive_force_y == 0.0, "repulsion was non-zero")


def rule_10_inside_influence() -> None:
    result = compute_apf_command(obstacle_scene((8,), 1.10), 2.0, 0.0)
    repulsive_norm = math.hypot(result.repulsive_force_x, result.repulsive_force_y)
    require(result.active_repulsive_sectors == 1, "inside obstacle was not active")
    require(repulsive_norm > 0.0, "inside obstacle produced zero repulsion")


def rule_11_frontal_slowdown() -> None:
    open_result = compute_apf_command(OPEN_SECTORS, 2.0, 0.0)
    blocked = compute_apf_command(obstacle_scene((8, 9), 0.80), 2.0, 0.0)
    require(
        blocked.linear_velocity_mps < open_result.linear_velocity_mps,
        "frontal obstacle did not reduce velocity",
    )


def rule_12_clearance_monotonicity() -> None:
    distances = (1.10, 0.90, 0.70, 0.55)
    velocities = [
        compute_apf_command(obstacle_scene((8, 9), distance), 2.0, 0.0).linear_velocity_mps
        for distance in distances
    ]
    require(
        all(later <= earlier + 1.0e-12 for earlier, later in zip(velocities, velocities[1:])),
        f"velocity increased as clearance fell: {velocities}",
    )


def rule_13_goal_completion() -> None:
    for distance in (0.0, GOAL_THRESHOLD_M):
        result = compute_apf_command(OPEN_SECTORS, distance, 0.7)
        require(
            result.linear_velocity_mps == 0.0 and result.angular_velocity_radps == 0.0,
            f"goal distance {distance} did not stop",
        )
        require(result.stop_reason == "goal_reached", "wrong goal stop reason")


def rule_14_local_equilibrium() -> None:
    lower = DEPTH_NEAR_M + 1.0e-9
    upper = OBSTACLE_INFLUENCE_M - 1.0e-9
    for _ in range(80):
        middle = (lower + upper) / 2.0
        result = compute_apf_command(obstacle_scene((8, 9), middle), 2.0, 0.0)
        if result.resultant_force_x < 0.0:
            lower = middle
        else:
            upper = middle
    equilibrium = compute_apf_command(
        obstacle_scene((8, 9), (lower + upper) / 2.0), 2.0, 0.0
    )
    require(equilibrium.resultant_force_norm < FORCE_EPSILON, "equilibrium was not constructed")
    require(equilibrium.stop_reason == "local_equilibrium", "equilibrium escape behavior detected")
    require(
        equilibrium.linear_velocity_mps == 0.0
        and equilibrium.angular_velocity_radps == 0.0,
        "local equilibrium did not command an exact stop",
    )


def valid_surface_samples() -> list[tuple[list[float], float, float]]:
    samples: list[tuple[list[float], float, float]] = []
    angles = (-math.pi, -1.2, -0.4, 0.0, 0.4, 1.2, math.pi)
    goal_distances = (0.0, 0.15, 0.16, 0.8, 2.0, 10.0)
    scenes = [OPEN_SECTORS]
    for index in range(SECTOR_COUNT):
        for obstacle_distance in (0.50, 0.70, 1.19, 1.20, 1.30):
            scenes.append(obstacle_scene((index,), obstacle_distance))
    for scene in scenes:
        for goal_distance in goal_distances:
            for angle in angles:
                samples.append((scene, goal_distance, angle))
    return samples


def rule_15_linear_bound() -> None:
    for sectors, distance, angle in valid_surface_samples():
        velocity = compute_apf_command(sectors, distance, angle).linear_velocity_mps
        require(0.0 <= velocity <= V_MAX_MPS, f"linear bound violated: {velocity}")


def rule_16_angular_bound() -> None:
    for sectors, distance, angle in valid_surface_samples():
        velocity = compute_apf_command(sectors, distance, angle).angular_velocity_radps
        require(-W_MAX_RADPS <= velocity <= W_MAX_RADPS, f"angular bound violated: {velocity}")


def rule_17_finite_outputs() -> None:
    for sectors, distance, angle in valid_surface_samples():
        result = compute_apf_command(sectors, distance, angle)
        require(math.isfinite(result.linear_velocity_mps), "linear output is non-finite")
        require(math.isfinite(result.angular_velocity_radps), "angular output is non-finite")


def rule_18_determinism() -> None:
    sectors = obstacle_scene((1, 5, 12), 0.73)
    first = compute_apf_command(sectors, 2.4, -0.37)
    for _ in range(20):
        require(compute_apf_command(sectors, 2.4, -0.37) == first, "output changed")


def rule_19_no_hidden_information() -> None:
    parameters = tuple(inspect.signature(compute_apf_command).parameters)
    require(
        parameters == ("depth_sectors", "goal_distance_m", "goal_angle_rad"),
        f"policy API exposes non-permitted inputs: {parameters}",
    )

    source_path = Path(inspect.getsourcefile(APFController) or "")
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    controller_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "APFController"
    )
    observation_callback = next(
        node
        for node in controller_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "_on_observation"
    )
    observed_fields: set[str] = set()
    for node in ast.walk(observation_callback):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "message"
        ):
            observed_fields.add(node.attr)
    permitted = {"depth_sectors", "goal_distance_m", "goal_angle_rad"}
    require(
        observed_fields <= permitted,
        f"controller reads forbidden observation fields: {sorted(observed_fields - permitted)}",
    )
    require(observed_fields == permitted, f"controller input fields differ: {observed_fields}")


RULES: tuple[tuple[str, Callable[[], None]], ...] = (
    ("Input shape and normalized range", rule_01_input_shape_and_range),
    ("Depth reconstruction", rule_02_depth_reconstruction),
    ("Open-space forward motion", rule_03_open_space_forward),
    ("Goal-left response", rule_04_goal_left),
    ("Goal-right response", rule_05_goal_right),
    ("Left-obstacle avoidance", rule_06_left_obstacle),
    ("Right-obstacle avoidance", rule_07_right_obstacle),
    ("Symmetry", rule_08_symmetry),
    ("Obstacle influence boundary", rule_09_influence_boundary),
    ("Obstacle inside influence range", rule_10_inside_influence),
    ("Frontal obstacle slowdown", rule_11_frontal_slowdown),
    ("Clearance monotonicity", rule_12_clearance_monotonicity),
    ("Goal completion", rule_13_goal_completion),
    ("Local equilibrium", rule_14_local_equilibrium),
    ("Linear-velocity bound", rule_15_linear_bound),
    ("Angular-velocity bound", rule_16_angular_bound),
    ("Finite-output rule", rule_17_finite_outputs),
    ("Determinism", rule_18_determinism),
    ("No hidden information", rule_19_no_hidden_information),
)


def main() -> int:
    failures: list[str] = []
    for number, (name, test) in enumerate(RULES, start=1):
        try:
            test()
        except Exception as error:
            failures.append(f"Rule {number}: {name}: {type(error).__name__}: {error}")
            print(f"FAIL {number:02d} - {name}: {type(error).__name__}: {error}")
        else:
            print(f"PASS {number:02d} - {name}")

    if failures:
        print(f"FAIL 20 - Pass condition ({len(failures)} rule(s) failed)")
        return 1
    print("PASS 20 - Pass condition: all APF software-surface rules passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
