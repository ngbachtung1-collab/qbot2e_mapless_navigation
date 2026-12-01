#!/usr/bin/env python3
"""Run all DWA software-surface acceptance rules without Gazebo."""

from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
import sys
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.controllers import (
    A_V_MAX_MPS2,
    CONTROL_DT_S,
    DEPTH_FAR_M,
    DEPTH_NEAR_M,
    GOAL_THRESHOLD_M,
    SAFE_RADIUS_M,
    SECTOR_COUNT,
    V_MAX_MPS,
    V_SAMPLES,
    W_MAX_RADPS,
    W_SAMPLES,
    CandidateEvaluation,
    DWAController,
    Pose2D,
    braking_distance,
    build_dynamic_window,
    clearance_score,
    combined_score,
    compute_dwa_command,
    evaluate_candidate,
    goal_point,
    goal_score,
    predict_trajectory,
    dwa_reconstruct_depths as reconstruct_depths,
    reconstruct_obstacle_points,
    sample_candidate_controls,
    search_dynamic_window,
    dwa_sector_angle_rad as sector_angle_rad,
    velocity_score,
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


def require_close(actual: float, expected: float, tolerance: float = 1.0e-9) -> None:
    require(
        math.isclose(actual, expected, rel_tol=0.0, abs_tol=tolerance),
        f"expected {expected}, received {actual}",
    )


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


def rule_01_input_shape() -> None:
    require(len(reconstruct_depths(OPEN_SECTORS)) == 18, "valid sectors rejected")
    require_raises(ValueError, lambda: reconstruct_depths([1.0] * 17))
    require_raises(ValueError, lambda: reconstruct_depths([1.0] * 19))
    for invalid in (-1.0e-9, 1.0 + 1.0e-9, math.nan, math.inf, -math.inf):
        sectors = OPEN_SECTORS.copy()
        sectors[3] = invalid
        require_raises(ValueError, lambda values=sectors: reconstruct_depths(values))
    require_raises(
        ValueError,
        lambda: compute_dwa_command(OPEN_SECTORS, math.nan, 0.0, 0.0, 0.0),
    )
    require_raises(
        ValueError,
        lambda: compute_dwa_command(OPEN_SECTORS, 2.0, 0.0, math.inf, 0.0),
    )


def rule_02_depth_reconstruction() -> None:
    for normalized, expected in ((0.0, 0.50), (1.0, 6.00), (0.5, 3.25)):
        distances = reconstruct_depths([normalized] * SECTOR_COUNT)
        require(all(value == expected for value in distances), "depth conversion failed")


def rule_03_sector_angles() -> None:
    require(sector_angle_rad(0) > 0.0, "sector 0 is not left")
    require(sector_angle_rad(17) < 0.0, "sector 17 is not right")
    require_close(sector_angle_rad(0), -sector_angle_rad(17), 1.0e-15)


def rule_04_obstacle_points() -> None:
    points = reconstruct_obstacle_points([normalized_depth(1.0)] * SECTOR_COUNT)
    require(points[0][1] > 0.0, "left obstacle has non-positive y")
    require(points[17][1] < 0.0, "right obstacle has non-negative y")
    for index in (8, 9):
        require(points[index][0] > 0.99, "central obstacle is not primarily +x")
        require(abs(points[index][1]) < 0.04, "central obstacle has excessive y")


def rule_05_linear_window() -> None:
    window = build_dynamic_window(0.30, 0.0)
    require_close(window.linear_low_mps, 0.25)
    require_close(window.linear_high_mps, 0.35)


def rule_06_angular_window() -> None:
    window = build_dynamic_window(0.0, 0.50)
    require_close(window.angular_low_radps, 0.30)
    require_close(window.angular_high_radps, 0.70)


def rule_07_global_saturation() -> None:
    high = build_dynamic_window(0.49, 1.50)
    require(high.linear_high_mps <= 0.50, "linear high exceeds limit")
    require(high.angular_high_radps <= 1.57, "angular high exceeds limit")
    low = build_dynamic_window(0.01, -1.50)
    require(low.linear_low_mps >= 0.0, "linear low is negative")
    require(low.angular_low_radps >= -1.57, "angular low exceeds limit")


def rule_08_candidate_count() -> None:
    controls = sample_candidate_controls(build_dynamic_window(0.30, 0.50))
    require(len(controls) == V_SAMPLES * W_SAMPLES == 231, "wrong candidate count")
    require(len(set(controls)) == 231, "nominal candidates contain duplicates")


def rule_09_straight_prediction() -> None:
    final = predict_trajectory(0.50, 0.0)[-1]
    require_close(final.x_m, 1.0, 1.0e-12)
    require_close(final.y_m, 0.0, 1.0e-12)
    require_close(final.heading_rad, 0.0, 1.0e-12)


def rule_10_rotation_prediction() -> None:
    final = predict_trajectory(0.0, 1.0)[-1]
    require_close(final.x_m, 0.0, 1.0e-12)
    require_close(final.y_m, 0.0, 1.0e-12)
    require_close(final.heading_rad, 2.0, 1.0e-12)


def rule_11_curved_prediction() -> None:
    left = predict_trajectory(0.30, 0.50)[-1]
    right = predict_trajectory(0.30, -0.50)[-1]
    require(left.y_m > 0.0, "positive omega did not curve left")
    require(right.y_m < 0.0, "negative omega did not curve right")


def rule_12_safety_rejection() -> None:
    candidate = evaluate_candidate(0.50, 0.0, ((0.50, 0.0),), (2.0, 0.0))
    require(not candidate.admissible, "collision candidate survived")
    require(candidate.rejection_reason == "collision", "wrong rejection stage")
    require(candidate.minimum_clearance_m <= SAFE_RADIUS_M, "clearance mismatch")


def rule_13_safe_acceptance() -> None:
    candidate = evaluate_candidate(0.20, 0.0, ((3.0, 3.0),), (2.0, 0.0))
    require(candidate.admissible, f"safe candidate rejected: {candidate.rejection_reason}")


def rule_14_braking_distance() -> None:
    require_close(braking_distance(0.50), 0.25)
    require_close(A_V_MAX_MPS2, 0.50)


def rule_15_non_stoppable_rejection() -> None:
    candidate = evaluate_candidate(0.50, 0.0, ((1.40, 0.0),), (2.0, 0.0))
    require(not candidate.admissible, "non-stoppable candidate survived")
    require(candidate.rejection_reason == "non_stoppable", "wrong rejection reason")
    require(candidate.minimum_clearance_m > SAFE_RADIUS_M, "candidate was collision-unsafe")


def rule_16_goal_coordinates() -> None:
    ahead = goal_point(2.0, 0.0)
    left = goal_point(2.0, math.pi / 2.0)
    require_close(ahead[0], 2.0)
    require_close(ahead[1], 0.0)
    require_close(left[0], 0.0, 1.0e-12)
    require_close(left[1], 2.0, 1.0e-12)


def rule_17_goal_score_ordering() -> None:
    local_goal = (2.0, 0.0)
    closer = goal_score(Pose2D(1.0, 0.0, 0.0), local_goal)
    farther = goal_score(Pose2D(0.0, 0.0, 0.0), local_goal)
    require(closer > farther, "goal score is not ordered by remaining distance")


def rule_18_clearance_score_ordering() -> None:
    require_close(clearance_score(0.26), 0.0)
    require_close(clearance_score(1.20), 1.0)
    require_close(clearance_score(2.0), 1.0)
    values = [clearance_score(value) for value in (0.26, 0.50, 0.90, 1.20)]
    require(values == sorted(values), "clearance score is not monotonic")


def rule_19_velocity_score_ordering() -> None:
    require_close(velocity_score(0.00), 0.0)
    require_close(velocity_score(0.25), 0.5)
    require_close(velocity_score(0.50), 1.0)


def rule_20_combined_score_and_selection() -> None:
    require_close(combined_score(0.4, 0.6, 0.8), 0.50 * 0.4 + 0.35 * 0.6 + 0.15 * 0.8)
    result = compute_dwa_command(OPEN_SECTORS, 2.0, 0.0, 0.0, 0.0)
    require(result.selected_candidate is not None, "no candidate selected")
    points = reconstruct_obstacle_points(OPEN_SECTORS)
    controls = sample_candidate_controls(result.dynamic_window)
    admissible = [
        evaluate_candidate(v, w, points, (2.0, 0.0))
        for v, w in controls
        if v > 0.0
    ]
    scores = [item.total_score for item in admissible if item.admissible]
    require(all(score is not None for score in scores), "admissible score missing")
    selected_score = result.selected_candidate.total_score
    require(selected_score == max(scores), "selected candidate is not maximum-score")


def rule_21_open_space_ahead() -> None:
    result = compute_dwa_command(OPEN_SECTORS, 2.0, 0.0, 0.0, 0.0)
    require(result.linear_velocity_mps > 0.0, "open-space command did not move")
    require(abs(result.angular_velocity_radps) <= 1.0e-12, "open-space command turns")


def rule_22_goal_left() -> None:
    result = compute_dwa_command(OPEN_SECTORS, 2.0, math.radians(30.0), 0.0, 0.0)
    require(result.angular_velocity_radps > 0.0, "left goal did not select left turn")


def rule_23_goal_right() -> None:
    result = compute_dwa_command(OPEN_SECTORS, 2.0, math.radians(-30.0), 0.0, 0.0)
    require(result.angular_velocity_radps < 0.0, "right goal did not select right turn")


def rule_24_frontal_obstacle() -> None:
    scene = obstacle_scene((8, 9), 0.50)
    points = reconstruct_obstacle_points(scene)
    straight_collision = evaluate_candidate(0.50, 0.0, points, (2.0, 0.0))
    require(not straight_collision.admissible, "known straight collision survived")
    result = compute_dwa_command(scene, 2.0, 0.0, 0.0, 0.0)
    require(
        abs(result.angular_velocity_radps) > 0.0 or result.linear_velocity_mps == 0.0,
        "frontal obstacle selected an unmodified straight command",
    )
    if result.selected_candidate is not None:
        require(result.selected_candidate.admissible, "selected candidate is unsafe")


def rule_25_left_obstacle() -> None:
    result = compute_dwa_command(obstacle_scene((2, 3), 0.50), 2.0, 0.0, 0.0, 0.0)
    require(result.angular_velocity_radps < 0.0, "left obstacle did not prefer right")


def rule_26_right_obstacle() -> None:
    result = compute_dwa_command(obstacle_scene((14, 15), 0.50), 2.0, 0.0, 0.0, 0.0)
    require(result.angular_velocity_radps > 0.0, "right obstacle did not prefer left")


def rule_27_narrow_gap() -> None:
    candidate = evaluate_candidate(
        0.50, 0.0, ((0.80, 0.20), (0.80, -0.20)), (2.0, 0.0)
    )
    require(not candidate.admissible, "sub-0.52 m gap was accepted")
    require(candidate.rejection_reason == "collision", "narrow gap failed wrong stage")


def rule_28_wide_gap() -> None:
    candidate = evaluate_candidate(
        0.50, 0.0, ((0.80, 0.60), (0.80, -0.60)), (2.0, 0.0)
    )
    require(candidate.admissible, f"wide gap rejected: {candidate.rejection_reason}")


def rule_29_goal_completion() -> None:
    for distance in (0.0, GOAL_THRESHOLD_M):
        result = compute_dwa_command(OPEN_SECTORS, distance, 0.8, 0.0, 0.0)
        require(result.linear_velocity_mps == 0.0, "goal stop has nonzero v")
        require(result.angular_velocity_radps == 0.0, "goal stop has nonzero omega")
        require(result.stop_reason == "goal_reached", "wrong goal stop reason")


def rule_30_no_moving_candidate() -> None:
    result = search_dynamic_window(
        ((SAFE_RADIUS_M + 1.0e-5, 0.0),),
        (0.0, 2.0),
        math.pi / 2.0,
        0.0,
        0.0,
    )
    require(result.admissible_moving_count == 0, "moving candidate unexpectedly survived")
    require(result.admissible_rotation_count > 0, "safe rotations were not evaluated")
    require(result.stop_reason == "rotation_fallback", "rotation fallback not used")
    require(result.linear_velocity_mps == 0.0, "fallback is not in-place")
    require(result.angular_velocity_radps > 0.0, "fallback did not rotate toward goal")


def representative_results() -> tuple[object, ...]:
    return (
        compute_dwa_command(OPEN_SECTORS, 2.0, 0.0, 0.0, 0.0),
        compute_dwa_command(OPEN_SECTORS, 2.0, 0.8, 0.25, 0.30),
        compute_dwa_command(obstacle_scene((2, 3), 0.50), 2.0, 0.0, 0.0, 0.0),
        compute_dwa_command(obstacle_scene((14, 15), 0.70), 1.0, -0.2, 0.10, -0.4),
    )


def rule_31_linear_bound() -> None:
    for result in representative_results():
        require(0.0 <= result.linear_velocity_mps <= V_MAX_MPS, "linear bound violated")


def rule_32_angular_bound() -> None:
    for result in representative_results():
        require(-W_MAX_RADPS <= result.angular_velocity_radps <= W_MAX_RADPS, "angular bound violated")


def rule_33_reachability() -> None:
    for result in representative_results():
        window = result.dynamic_window
        require(
            window.linear_low_mps <= result.linear_velocity_mps <= window.linear_high_mps,
            "selected linear command is unreachable",
        )
        require(
            window.angular_low_radps <= result.angular_velocity_radps <= window.angular_high_radps,
            "selected angular command is unreachable",
        )


def rule_34_finite_values() -> None:
    for result in representative_results():
        require(math.isfinite(result.linear_velocity_mps), "non-finite linear output")
        require(math.isfinite(result.angular_velocity_radps), "non-finite angular output")
        candidate = result.selected_candidate
        if candidate is not None:
            quantities = (
                candidate.minimum_clearance_m,
                candidate.braking_distance_m,
                candidate.goal_score,
                candidate.clearance_score,
                candidate.velocity_score,
                candidate.total_score,
            )
            require(all(value is not None and math.isfinite(value) for value in quantities), "non-finite score")


def rule_35_determinism() -> None:
    sectors = obstacle_scene((3, 8, 15), 0.83)
    first = compute_dwa_command(sectors, 2.3, -0.27, 0.11, 0.18)
    for _ in range(10):
        require(compute_dwa_command(sectors, 2.3, -0.27, 0.11, 0.18) == first, "result changed")


def rule_36_no_hidden_information() -> None:
    parameters = tuple(inspect.signature(compute_dwa_command).parameters)
    permitted = (
        "depth_sectors",
        "goal_distance_m",
        "goal_angle_rad",
        "current_linear_velocity_mps",
        "current_angular_velocity_radps",
    )
    require(parameters == permitted, f"policy API differs: {parameters}")
    source_path = Path(inspect.getsourcefile(DWAController) or "")
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    controller_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DWAController"
    )
    observation_callback = next(
        node
        for node in controller_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "_on_observation"
    )
    observed_fields: set[str] = set()
    for node in ast.walk(observation_callback):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "message":
            observed_fields.add(node.attr)
    expected_fields = {
        "depth_sectors",
        "goal_distance_m",
        "goal_angle_rad",
        "linear_velocity_mps",
        "angular_velocity_radps",
    }
    require(observed_fields == expected_fields, f"observation fields differ: {observed_fields}")


def rule_37_rejection_precedence() -> None:
    collision = evaluate_candidate(0.50, 0.0, ((0.50, 0.0),), (2.0, 0.0))
    non_stoppable = evaluate_candidate(0.50, 0.0, ((1.40, 0.0),), (2.0, 0.0))
    for candidate, expected in ((collision, "collision"), (non_stoppable, "non_stoppable")):
        require(candidate.rejection_reason == expected, "wrong rejection precedence")
        require(candidate.total_score is None, "rejected candidate was scored")
        require(candidate.goal_score is None, "rejected candidate has goal score")


RULES: tuple[tuple[str, Callable[[], None]], ...] = (
    ("Input shape and finite inputs", rule_01_input_shape),
    ("Depth reconstruction", rule_02_depth_reconstruction),
    ("Sector-angle reconstruction", rule_03_sector_angles),
    ("Obstacle-point reconstruction", rule_04_obstacle_points),
    ("Dynamic-window linear bound", rule_05_linear_window),
    ("Dynamic-window angular bound", rule_06_angular_window),
    ("Global-limit saturation", rule_07_global_saturation),
    ("Candidate count", rule_08_candidate_count),
    ("Straight-line trajectory prediction", rule_09_straight_prediction),
    ("Pure rotation prediction", rule_10_rotation_prediction),
    ("Curved trajectory prediction", rule_11_curved_prediction),
    ("Safety-radius rejection", rule_12_safety_rejection),
    ("Safe trajectory acceptance", rule_13_safe_acceptance),
    ("Braking-distance calculation", rule_14_braking_distance),
    ("Non-stoppable trajectory rejection", rule_15_non_stoppable_rejection),
    ("Goal-coordinate reconstruction", rule_16_goal_coordinates),
    ("Goal-score ordering", rule_17_goal_score_ordering),
    ("Clearance-score ordering", rule_18_clearance_score_ordering),
    ("Velocity-score ordering", rule_19_velocity_score_ordering),
    ("Combined score and maximum selection", rule_20_combined_score_and_selection),
    ("Open-space goal-ahead behavior", rule_21_open_space_ahead),
    ("Goal-left behavior", rule_22_goal_left),
    ("Goal-right behavior", rule_23_goal_right),
    ("Frontal obstacle avoidance", rule_24_frontal_obstacle),
    ("Left-obstacle response", rule_25_left_obstacle),
    ("Right-obstacle response", rule_26_right_obstacle),
    ("Narrow-gap rejection", rule_27_narrow_gap),
    ("Wide-gap acceptance", rule_28_wide_gap),
    ("Goal completion", rule_29_goal_completion),
    ("No-admissible-moving-candidate fallback", rule_30_no_moving_candidate),
    ("Linear command bound", rule_31_linear_bound),
    ("Angular command bound", rule_32_angular_bound),
    ("Reachability", rule_33_reachability),
    ("Finite outputs and scores", rule_34_finite_values),
    ("Determinism", rule_35_determinism),
    ("No hidden information", rule_36_no_hidden_information),
    ("Candidate rejection precedence", rule_37_rejection_precedence),
)


def main() -> int:
    failures: list[str] = []
    for number, (name, test) in enumerate(RULES, start=1):
        try:
            test()
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            failures.append(f"Rule {number}: {name}: {message}")
            print(f"FAIL {number:02d} - {name}: {message}")
        else:
            print(f"PASS {number:02d} - {name}")
    if failures:
        print(f"FAIL 38 - Pass condition ({len(failures)} rule(s) failed)")
        return 1
    print("PASS 38 - Pass condition: all DWA software-surface rules passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
