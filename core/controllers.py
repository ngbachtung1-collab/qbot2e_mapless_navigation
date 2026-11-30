#!/usr/bin/env python3
"""Deterministic artificial-potential-field controller for QBot 2e.

The policy surface is deliberately limited to the 18 normalized depth
sectors, metric goal distance, and goal-relative angle carried by
``QbotObservation``.  It does not use the observation vector, odometry, a map,
simulator state, or random behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys
import traceback
from typing import Optional, Sequence

import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ros_gz_interfaces.msg import Contacts

from qbot2e_sim.msg import QbotObservation
from planner_timing import PlannerTimingPublisher


SECTOR_COUNT = 18
CAMERA_HFOV_RAD = 0.9948376736

DEPTH_NEAR_M = 0.50
DEPTH_FAR_M = 6.00
OBSTACLE_INFLUENCE_M = 1.20

GOAL_THRESHOLD_M = 0.15
FORCE_EPSILON = 1.0e-3

K_ATT = 1.0
K_REP = 0.15
K_OMEGA = 1.5

V_MAX_MPS = 0.50
W_MAX_RADPS = 1.57


@dataclass(frozen=True)
class APFResult:
    """One APF evaluation, including values needed for surface verification."""

    linear_velocity_mps: float
    angular_velocity_radps: float
    attractive_force_x: float
    attractive_force_y: float
    repulsive_force_x: float
    repulsive_force_y: float
    resultant_force_x: float
    resultant_force_y: float
    resultant_force_norm: float
    desired_heading_rad: float
    nearest_obstacle_m: float
    sector_distances_m: tuple[float, ...]
    active_repulsive_sectors: int
    stop_reason: Optional[str]


def clamp(value: float, lower: float, upper: float) -> float:
    """Clamp a finite scalar to a closed interval."""
    return max(lower, min(upper, value))


def reconstruct_depths(depth_sectors: Sequence[float]) -> tuple[float, ...]:
    """Validate 18 normalized sectors and reconstruct metric clearances."""
    if len(depth_sectors) != SECTOR_COUNT:
        raise ValueError(
            f"expected exactly {SECTOR_COUNT} depth sectors, "
            f"received {len(depth_sectors)}"
        )

    distances: list[float] = []
    depth_span = DEPTH_FAR_M - DEPTH_NEAR_M
    for index, raw_value in enumerate(depth_sectors):
        value = float(raw_value)
        if not math.isfinite(value):
            raise ValueError(f"depth sector {index} is not finite")
        if value < 0.0 or value > 1.0:
            raise ValueError(
                f"depth sector {index}={value} lies outside [0, 1]"
            )
        distances.append(DEPTH_NEAR_M + depth_span * value)
    return tuple(distances)


def sector_angle_rad(index: int) -> float:
    """Return the center angle of a sector; positive angles are robot-left."""
    if index < 0 or index >= SECTOR_COUNT:
        raise IndexError(f"sector index {index} lies outside [0, 17]")
    sector_width = CAMERA_HFOV_RAD / SECTOR_COUNT
    return CAMERA_HFOV_RAD / 2.0 - (index + 0.5) * sector_width


def _stopped_result(
    *,
    distances: tuple[float, ...],
    attractive_x: float,
    attractive_y: float,
    repulsive_x: float,
    repulsive_y: float,
    resultant_x: float,
    resultant_y: float,
    resultant_norm: float,
    reason: str,
) -> APFResult:
    return APFResult(
        linear_velocity_mps=0.0,
        angular_velocity_radps=0.0,
        attractive_force_x=attractive_x,
        attractive_force_y=attractive_y,
        repulsive_force_x=repulsive_x,
        repulsive_force_y=repulsive_y,
        resultant_force_x=resultant_x,
        resultant_force_y=resultant_y,
        resultant_force_norm=resultant_norm,
        desired_heading_rad=0.0,
        nearest_obstacle_m=min(distances),
        sector_distances_m=distances,
        active_repulsive_sectors=sum(
            distance < OBSTACLE_INFLUENCE_M for distance in distances
        ),
        stop_reason=reason,
    )


def compute_apf_command(
    depth_sectors: Sequence[float],
    goal_distance_m: float,
    goal_angle_rad: float,
) -> APFResult:
    """Compute a bounded command from only the permitted APF observation data."""
    distances = reconstruct_depths(depth_sectors)
    goal_distance = float(goal_distance_m)
    goal_angle = float(goal_angle_rad)
    if not math.isfinite(goal_distance) or goal_distance < 0.0:
        raise ValueError("goal_distance_m must be finite and non-negative")
    if not math.isfinite(goal_angle):
        raise ValueError("goal_angle_rad must be finite")
    goal_angle = math.atan2(math.sin(goal_angle), math.cos(goal_angle))

    if goal_distance <= GOAL_THRESHOLD_M:
        return _stopped_result(
            distances=distances,
            attractive_x=0.0,
            attractive_y=0.0,
            repulsive_x=0.0,
            repulsive_y=0.0,
            resultant_x=0.0,
            resultant_y=0.0,
            resultant_norm=0.0,
            reason="goal_reached",
        )

    attractive_magnitude = K_ATT * min(goal_distance, 1.0)
    attractive_x = attractive_magnitude * math.cos(goal_angle)
    attractive_y = attractive_magnitude * math.sin(goal_angle)

    repulsive_x = 0.0
    repulsive_y = 0.0
    active_repulsive_sectors = 0
    for index, distance in enumerate(distances):
        if distance >= OBSTACLE_INFLUENCE_M:
            continue
        magnitude = (
            K_REP
            * (1.0 / distance - 1.0 / OBSTACLE_INFLUENCE_M)
            / (distance * distance)
        )
        angle = sector_angle_rad(index)
        repulsive_x -= magnitude * math.cos(angle)
        repulsive_y -= magnitude * math.sin(angle)
        active_repulsive_sectors += 1

    resultant_x = attractive_x + repulsive_x
    resultant_y = attractive_y + repulsive_y
    resultant_norm = math.hypot(resultant_x, resultant_y)
    if resultant_norm < FORCE_EPSILON:
        return _stopped_result(
            distances=distances,
            attractive_x=attractive_x,
            attractive_y=attractive_y,
            repulsive_x=repulsive_x,
            repulsive_y=repulsive_y,
            resultant_x=resultant_x,
            resultant_y=resultant_y,
            resultant_norm=resultant_norm,
            reason="local_equilibrium",
        )

    desired_heading = math.atan2(resultant_y, resultant_x)
    angular_velocity = clamp(
        K_OMEGA * desired_heading,
        -W_MAX_RADPS,
        W_MAX_RADPS,
    )
    nearest_obstacle = min(distances)
    heading_factor = max(0.0, math.cos(desired_heading))
    clearance_factor = clamp(
        (nearest_obstacle - DEPTH_NEAR_M)
        / (OBSTACLE_INFLUENCE_M - DEPTH_NEAR_M),
        0.0,
        1.0,
    )
    linear_velocity = clamp(
        V_MAX_MPS * heading_factor * clearance_factor,
        0.0,
        V_MAX_MPS,
    )

    values = (
        linear_velocity,
        angular_velocity,
        attractive_x,
        attractive_y,
        repulsive_x,
        repulsive_y,
        resultant_x,
        resultant_y,
        resultant_norm,
        desired_heading,
    )
    if not all(math.isfinite(value) for value in values):
        raise ArithmeticError("APF calculation produced a non-finite value")

    return APFResult(
        linear_velocity_mps=linear_velocity,
        angular_velocity_radps=angular_velocity,
        attractive_force_x=attractive_x,
        attractive_force_y=attractive_y,
        repulsive_force_x=repulsive_x,
        repulsive_force_y=repulsive_y,
        resultant_force_x=resultant_x,
        resultant_force_y=resultant_y,
        resultant_force_norm=resultant_norm,
        desired_heading_rad=desired_heading,
        nearest_obstacle_m=nearest_obstacle,
        sector_distances_m=distances,
        active_repulsive_sectors=active_repulsive_sectors,
        stop_reason=None,
    )


class APFController(Node):
    """Convert each QbotObservation directly into one APF Twist command."""

    def __init__(self) -> None:
        super().__init__("qbot_apf_controller")
        self.declare_parameter("observation_topic", "/qbot2e/observation")
        self.declare_parameter("command_topic", "/qbot2e/policy_cmd_vel")
        self.declare_parameter("contact_topic", "/qbot2e/contacts")
        self.declare_parameter("terminate_on_collision", True)
        self.declare_parameter("log_every_n_commands", 10)

        self._observation_topic = str(
            self.get_parameter("observation_topic").value
        )
        self._command_topic = str(self.get_parameter("command_topic").value)
        self._contact_topic = str(self.get_parameter("contact_topic").value)
        self._terminate_on_collision = bool(
            self.get_parameter("terminate_on_collision").value
        )
        self._log_every = max(
            1, int(self.get_parameter("log_every_n_commands").value)
        )
        self._command_count = 0
        self._collision_terminated = False
        self._shutdown_timer = None
        self._planner_timing = PlannerTimingPublisher(self, "apf")

        self._publisher = self.create_publisher(Twist, self._command_topic, 10)
        self._subscription = self.create_subscription(
            QbotObservation,
            self._observation_topic,
            self._on_observation_guarded,
            qos_profile_sensor_data,
        )
        self._contact_subscription = None
        if self._terminate_on_collision:
            self._contact_subscription = self.create_subscription(
                Contacts,
                self._contact_topic,
                self._on_contact,
                qos_profile_sensor_data,
            )
        self.get_logger().info(
            "[startup][apf-controller][ready] "
            f"observation={self._observation_topic}, command={self._command_topic}, "
            f"sectors={SECTOR_COUNT}, hfov={CAMERA_HFOV_RAD:.10f} rad, "
            f"collision_termination={self._terminate_on_collision}"
        )

    def _publish_stop(self) -> None:
        self._publisher.publish(Twist())

    def _on_contact(self, message: Contacts) -> None:
        """Stop immediately and end this process after the first base contact."""
        if self._collision_terminated or not message.contacts:
            return
        self._collision_terminated = True
        self._publish_stop()
        names = sorted(
            {
                name
                for contact in message.contacts
                for name in (contact.collision1.name, contact.collision2.name)
                if name
            }
        )
        self.get_logger().fatal(
            "[safety][contact][collision] Physical collision detected; "
            f"publishing zero Twist and terminating. collisions={names}"
        )
        self._shutdown_timer = self.create_timer(
            0.10, self._shutdown_after_collision
        )

    def _shutdown_after_collision(self) -> None:
        self._publish_stop()
        if rclpy.ok():
            rclpy.shutdown()

    def _on_observation_guarded(self, message: QbotObservation) -> None:
        try:
            self._on_observation(message)
        except Exception as error:
            trace = " | ".join(
                line.strip()
                for line in traceback.format_exception(
                    type(error), error, error.__traceback__
                )
                if line.strip()
            )
            self.get_logger().error(
                "[process][observation][rejected] "
                f"{type(error).__name__}: {error}; traceback={trace}"
            )
            self._publish_stop()

    def _on_observation(self, message: QbotObservation) -> None:
        if self._collision_terminated:
            return
        result, compute_time_ms = self._planner_timing.measure(
            lambda: compute_apf_command(
                message.depth_sectors,
                message.goal_distance_m,
                message.goal_angle_rad,
            )
        )
        self._planner_timing.publish_sample(compute_time_ms)
        command = Twist()
        command.linear.x = result.linear_velocity_mps
        command.angular.z = result.angular_velocity_radps
        self._publisher.publish(command)
        self._command_count += 1

        if self._command_count == 1 or self._command_count % self._log_every == 0:
            self.get_logger().info(
                "[policy][apf-command][published] "
                f"v={result.linear_velocity_mps:.4f} m/s, "
                f"omega={result.angular_velocity_radps:.4f} rad/s, "
                f"nearest={result.nearest_obstacle_m:.3f} m, "
                f"active_repulsion={result.active_repulsive_sectors}, "
                f"stop={result.stop_reason or 'no'}"
            )


def apf_main(args: Optional[list[str]] = None) -> None:
    rclpy.init(args=args)
    node: Optional[APFController] = None
    try:
        node = APFController()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()




V_MIN_MPS = 0.00


W_MIN_RADPS = -1.57


A_V_MAX_MPS2 = 0.50


A_W_MAX_RADPS2 = 2.00


CONTROL_DT_S = 0.10


PREDICTION_HORIZON_S = 2.0


SIM_DT_S = 0.10


V_SAMPLES = 11


W_SAMPLES = 21


ROBOT_RADIUS_M = 0.16


SAFETY_MARGIN_M = 0.10


SAFE_RADIUS_M = ROBOT_RADIUS_M + SAFETY_MARGIN_M


CLEARANCE_SCORE_DISTANCE_M = 1.20


W_GOAL = 0.50


W_CLEARANCE = 0.35


W_VELOCITY = 0.15


Point = tuple[float, float]


@dataclass(frozen=True)
class DynamicWindow:
    linear_low_mps: float
    linear_high_mps: float
    angular_low_radps: float
    angular_high_radps: float


@dataclass(frozen=True)
class Pose2D:
    x_m: float
    y_m: float
    heading_rad: float


@dataclass(frozen=True)
class CandidateEvaluation:
    linear_velocity_mps: float
    angular_velocity_radps: float
    trajectory: tuple[Pose2D, ...]
    minimum_clearance_m: float
    braking_distance_m: float
    admissible: bool
    rejection_reason: Optional[str]
    goal_score: Optional[float]
    clearance_score: Optional[float]
    velocity_score: Optional[float]
    total_score: Optional[float]


@dataclass(frozen=True)
class DWAResult:
    linear_velocity_mps: float
    angular_velocity_radps: float
    dynamic_window: DynamicWindow
    selected_candidate: Optional[CandidateEvaluation]
    generated_candidate_count: int
    admissible_moving_count: int
    admissible_rotation_count: int
    stop_reason: Optional[str]


def dwa_clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def wrap_to_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def dwa_reconstruct_depths(depth_sectors: Sequence[float]) -> tuple[float, ...]:
    """Validate and convert normalized depth sectors to metric distance."""
    if len(depth_sectors) != SECTOR_COUNT:
        raise ValueError(
            f"expected exactly {SECTOR_COUNT} depth sectors, "
            f"received {len(depth_sectors)}"
        )
    span = DEPTH_FAR_M - DEPTH_NEAR_M
    distances: list[float] = []
    for index, raw_value in enumerate(depth_sectors):
        value = float(raw_value)
        if not math.isfinite(value):
            raise ValueError(f"depth sector {index} is not finite")
        if value < 0.0 or value > 1.0:
            raise ValueError(
                f"depth sector {index}={value} lies outside [0, 1]"
            )
        distances.append(DEPTH_NEAR_M + span * value)
    return tuple(distances)


def dwa_sector_angle_rad(index: int) -> float:
    """Return sector center angle; robot-left is positive."""
    if index < 0 or index >= SECTOR_COUNT:
        raise IndexError(f"sector index {index} lies outside [0, 17]")
    width = CAMERA_HFOV_RAD / SECTOR_COUNT
    return CAMERA_HFOV_RAD / 2.0 - (index + 0.5) * width


def reconstruct_obstacle_points(
    depth_sectors: Sequence[float],
) -> tuple[Point, ...]:
    distances = dwa_reconstruct_depths(depth_sectors)
    return tuple(
        (
            distance * math.cos(dwa_sector_angle_rad(index)),
            distance * math.sin(dwa_sector_angle_rad(index)),
        )
        for index, distance in enumerate(distances)
    )


def goal_point(goal_distance_m: float, goal_angle_rad: float) -> Point:
    distance = float(goal_distance_m)
    angle = float(goal_angle_rad)
    if not math.isfinite(distance) or distance < 0.0:
        raise ValueError("goal_distance_m must be finite and non-negative")
    if not math.isfinite(angle):
        raise ValueError("goal_angle_rad must be finite")
    angle = wrap_to_pi(angle)
    return distance * math.cos(angle), distance * math.sin(angle)


def build_dynamic_window(
    current_linear_velocity_mps: float,
    current_angular_velocity_radps: float,
) -> DynamicWindow:
    current_v = float(current_linear_velocity_mps)
    current_w = float(current_angular_velocity_radps)
    if not math.isfinite(current_v) or not math.isfinite(current_w):
        raise ValueError("current velocities must be finite")

    # Clamp sensor overshoot to the physical command envelope before applying
    # the one-control-interval acceleration limits.
    current_v = dwa_clamp(current_v, V_MIN_MPS, V_MAX_MPS)
    current_w = dwa_clamp(current_w, W_MIN_RADPS, W_MAX_RADPS)
    return DynamicWindow(
        linear_low_mps=max(
            V_MIN_MPS, current_v - A_V_MAX_MPS2 * CONTROL_DT_S
        ),
        linear_high_mps=min(
            V_MAX_MPS, current_v + A_V_MAX_MPS2 * CONTROL_DT_S
        ),
        angular_low_radps=max(
            W_MIN_RADPS, current_w - A_W_MAX_RADPS2 * CONTROL_DT_S
        ),
        angular_high_radps=min(
            W_MAX_RADPS, current_w + A_W_MAX_RADPS2 * CONTROL_DT_S
        ),
    )


def _sample_interval(lower: float, upper: float, count: int) -> tuple[float, ...]:
    if count <= 0:
        raise ValueError("sample count must be positive")
    if upper < lower:
        raise ValueError("sample interval is inverted")
    if count == 1 or math.isclose(lower, upper, abs_tol=1.0e-15):
        return (lower,)
    step = (upper - lower) / (count - 1)
    return tuple(lower + index * step for index in range(count))


def sample_candidate_controls(
    window: DynamicWindow,
) -> tuple[tuple[float, float], ...]:
    linear_values = _sample_interval(
        window.linear_low_mps, window.linear_high_mps, V_SAMPLES
    )
    angular_values = _sample_interval(
        window.angular_low_radps, window.angular_high_radps, W_SAMPLES
    )
    return tuple(
        (linear_velocity, angular_velocity)
        for linear_velocity in linear_values
        for angular_velocity in angular_values
    )


def predict_trajectory(
    linear_velocity_mps: float,
    angular_velocity_radps: float,
) -> tuple[Pose2D, ...]:
    linear_velocity = float(linear_velocity_mps)
    angular_velocity = float(angular_velocity_radps)
    if not math.isfinite(linear_velocity) or not math.isfinite(angular_velocity):
        raise ValueError("candidate velocities must be finite")
    steps = int(round(PREDICTION_HORIZON_S / SIM_DT_S))
    x = 0.0
    y = 0.0
    heading = 0.0
    trajectory = [Pose2D(x, y, heading)]
    for _ in range(steps):
        x += linear_velocity * math.cos(heading) * SIM_DT_S
        y += linear_velocity * math.sin(heading) * SIM_DT_S
        heading += angular_velocity * SIM_DT_S
        trajectory.append(Pose2D(x, y, heading))
    return tuple(trajectory)


def minimum_trajectory_clearance(
    trajectory: Sequence[Pose2D],
    obstacle_points: Sequence[Point],
) -> float:
    if not trajectory:
        raise ValueError("trajectory must not be empty")
    if not obstacle_points:
        raise ValueError("obstacle_points must not be empty")
    minimum = math.inf
    for pose in trajectory:
        for obstacle_x, obstacle_y in obstacle_points:
            distance = math.hypot(pose.x_m - obstacle_x, pose.y_m - obstacle_y)
            minimum = min(minimum, distance)
    if not math.isfinite(minimum):
        raise ArithmeticError("minimum trajectory clearance is not finite")
    return minimum


def braking_distance(linear_velocity_mps: float) -> float:
    velocity = float(linear_velocity_mps)
    if not math.isfinite(velocity) or velocity < 0.0:
        raise ValueError("linear velocity must be finite and non-negative")
    return velocity * velocity / (2.0 * A_V_MAX_MPS2)


def goal_score(final_pose: Pose2D, local_goal: Point) -> float:
    remaining = math.hypot(
        local_goal[0] - final_pose.x_m,
        local_goal[1] - final_pose.y_m,
    )
    return 1.0 / (1.0 + remaining)


def clearance_score(minimum_clearance_m: float) -> float:
    return dwa_clamp(
        (minimum_clearance_m - SAFE_RADIUS_M)
        / (CLEARANCE_SCORE_DISTANCE_M - SAFE_RADIUS_M),
        0.0,
        1.0,
    )


def velocity_score(linear_velocity_mps: float) -> float:
    return float(linear_velocity_mps) / V_MAX_MPS


def combined_score(goal: float, clearance: float, velocity: float) -> float:
    return W_GOAL * goal + W_CLEARANCE * clearance + W_VELOCITY * velocity


def evaluate_candidate(
    linear_velocity_mps: float,
    angular_velocity_radps: float,
    obstacle_points: Sequence[Point],
    local_goal: Point,
) -> CandidateEvaluation:
    """Apply prediction, safety, braking, then scoring in required order."""
    trajectory = predict_trajectory(
        linear_velocity_mps, angular_velocity_radps
    )
    minimum_clearance = minimum_trajectory_clearance(
        trajectory, obstacle_points
    )
    stopping_distance = braking_distance(linear_velocity_mps)

    if minimum_clearance <= SAFE_RADIUS_M:
        return CandidateEvaluation(
            linear_velocity_mps,
            angular_velocity_radps,
            trajectory,
            minimum_clearance,
            stopping_distance,
            False,
            "collision",
            None,
            None,
            None,
            None,
        )

    available_clearance = minimum_clearance - SAFE_RADIUS_M
    if available_clearance <= stopping_distance:
        return CandidateEvaluation(
            linear_velocity_mps,
            angular_velocity_radps,
            trajectory,
            minimum_clearance,
            stopping_distance,
            False,
            "non_stoppable",
            None,
            None,
            None,
            None,
        )

    candidate_goal_score = goal_score(trajectory[-1], local_goal)
    candidate_clearance_score = clearance_score(minimum_clearance)
    candidate_velocity_score = velocity_score(linear_velocity_mps)
    total = combined_score(
        candidate_goal_score,
        candidate_clearance_score,
        candidate_velocity_score,
    )
    scores = (
        candidate_goal_score,
        candidate_clearance_score,
        candidate_velocity_score,
        total,
    )
    if not all(math.isfinite(value) for value in scores):
        raise ArithmeticError("candidate scoring produced a non-finite value")
    return CandidateEvaluation(
        linear_velocity_mps,
        angular_velocity_radps,
        trajectory,
        minimum_clearance,
        stopping_distance,
        True,
        None,
        candidate_goal_score,
        candidate_clearance_score,
        candidate_velocity_score,
        total,
    )


def _best_candidate(
    candidates: Sequence[CandidateEvaluation],
    goal_angle_rad: float,
) -> CandidateEvaluation:
    if not candidates:
        raise ValueError("cannot select from an empty candidate list")

    def key(candidate: CandidateEvaluation) -> tuple[float, float, float, float]:
        assert candidate.total_score is not None
        final_heading = candidate.trajectory[-1].heading_rad
        heading_error = abs(wrap_to_pi(goal_angle_rad - final_heading))
        return (
            candidate.total_score,
            -heading_error,
            candidate.linear_velocity_mps,
            -abs(candidate.angular_velocity_radps),
        )

    return max(candidates, key=key)


def search_dynamic_window(
    obstacle_points: Sequence[Point],
    local_goal: Point,
    goal_angle_rad: float,
    current_linear_velocity_mps: float,
    current_angular_velocity_radps: float,
) -> DWAResult:
    """Search moving controls first, then safe reachable in-place rotations."""
    window = build_dynamic_window(
        current_linear_velocity_mps, current_angular_velocity_radps
    )
    controls = sample_candidate_controls(window)
    moving_evaluations = [
        evaluate_candidate(v, w, obstacle_points, local_goal)
        for v, w in controls
        if v > 1.0e-12
    ]
    admissible_moving = [
        candidate for candidate in moving_evaluations if candidate.admissible
    ]
    if admissible_moving:
        best = _best_candidate(admissible_moving, goal_angle_rad)
        return DWAResult(
            best.linear_velocity_mps,
            best.angular_velocity_radps,
            window,
            best,
            len(controls),
            len(admissible_moving),
            0,
            None,
        )

    rotation_evaluations = [
        evaluate_candidate(v, w, obstacle_points, local_goal)
        for v, w in controls
        if abs(v) <= 1.0e-12
    ]
    admissible_rotations = [
        candidate for candidate in rotation_evaluations if candidate.admissible
    ]
    if admissible_rotations:
        best = _best_candidate(admissible_rotations, goal_angle_rad)
        return DWAResult(
            best.linear_velocity_mps,
            best.angular_velocity_radps,
            window,
            best,
            len(controls),
            0,
            len(admissible_rotations),
            "rotation_fallback",
        )

    return DWAResult(
        0.0,
        0.0,
        window,
        None,
        len(controls),
        0,
        0,
        "no_admissible_candidate",
    )


def compute_dwa_command(
    depth_sectors: Sequence[float],
    goal_distance_m: float,
    goal_angle_rad: float,
    current_linear_velocity_mps: float,
    current_angular_velocity_radps: float,
) -> DWAResult:
    """Compute DWA output from only the five permitted observation fields."""
    obstacle_points = reconstruct_obstacle_points(depth_sectors)
    local_goal = goal_point(goal_distance_m, goal_angle_rad)
    window = build_dynamic_window(
        current_linear_velocity_mps, current_angular_velocity_radps
    )
    goal_distance = float(goal_distance_m)
    goal_angle = wrap_to_pi(float(goal_angle_rad))
    if goal_distance <= GOAL_THRESHOLD_M:
        return DWAResult(
            0.0,
            0.0,
            window,
            None,
            0,
            0,
            0,
            "goal_reached",
        )
    return search_dynamic_window(
        obstacle_points,
        local_goal,
        goal_angle,
        current_linear_velocity_mps,
        current_angular_velocity_radps,
    )


class DWAController(Node):
    """Evaluate one deterministic dynamic-window search per observation."""

    def __init__(self) -> None:
        super().__init__("qbot_dwa_controller")
        self.declare_parameter("observation_topic", "/qbot2e/observation")
        self.declare_parameter("command_topic", "/qbot2e/policy_cmd_vel")
        self.declare_parameter("contact_topic", "/qbot2e/contacts")
        self.declare_parameter("terminate_on_collision", True)
        self.declare_parameter("log_every_n_commands", 10)

        self._observation_topic = str(
            self.get_parameter("observation_topic").value
        )
        self._command_topic = str(self.get_parameter("command_topic").value)
        self._contact_topic = str(self.get_parameter("contact_topic").value)
        self._terminate_on_collision = bool(
            self.get_parameter("terminate_on_collision").value
        )
        self._log_every = max(
            1, int(self.get_parameter("log_every_n_commands").value)
        )
        self._command_count = 0
        self._collision_terminated = False
        self._shutdown_timer = None
        self._planner_timing = PlannerTimingPublisher(self, "dwa")
        self._publisher = self.create_publisher(Twist, self._command_topic, 10)
        self._subscription = self.create_subscription(
            QbotObservation,
            self._observation_topic,
            self._on_observation_guarded,
            qos_profile_sensor_data,
        )
        self._contact_subscription = None
        if self._terminate_on_collision:
            self._contact_subscription = self.create_subscription(
                Contacts,
                self._contact_topic,
                self._on_contact,
                qos_profile_sensor_data,
            )
        self.get_logger().info(
            "[startup][dwa-controller][ready] "
            f"observation={self._observation_topic}, command={self._command_topic}, "
            f"candidates={V_SAMPLES * W_SAMPLES}, "
            f"horizon={PREDICTION_HORIZON_S:.1f}s, "
            f"collision_termination={self._terminate_on_collision}"
        )

    def _publish_stop(self) -> None:
        self._publisher.publish(Twist())

    def _on_contact(self, message: Contacts) -> None:
        """Stop immediately and end this process after the first base contact."""
        if self._collision_terminated or not message.contacts:
            return
        self._collision_terminated = True
        self._publish_stop()
        names = sorted(
            {
                name
                for contact in message.contacts
                for name in (contact.collision1.name, contact.collision2.name)
                if name
            }
        )
        self.get_logger().fatal(
            "[safety][contact][collision] Physical collision detected; "
            f"publishing zero Twist and terminating. collisions={names}"
        )
        self._shutdown_timer = self.create_timer(
            0.10, self._shutdown_after_collision
        )

    def _shutdown_after_collision(self) -> None:
        self._publish_stop()
        if rclpy.ok():
            rclpy.shutdown()

    def _on_observation_guarded(self, message: QbotObservation) -> None:
        try:
            self._on_observation(message)
        except Exception as error:
            trace = " | ".join(
                line.strip()
                for line in traceback.format_exception(
                    type(error), error, error.__traceback__
                )
                if line.strip()
            )
            self.get_logger().error(
                "[process][observation][rejected] "
                f"{type(error).__name__}: {error}; traceback={trace}"
            )
            self._publish_stop()

    def _on_observation(self, message: QbotObservation) -> None:
        if self._collision_terminated:
            return
        result, compute_time_ms = self._planner_timing.measure(
            lambda: compute_dwa_command(
                message.depth_sectors,
                message.goal_distance_m,
                message.goal_angle_rad,
                message.linear_velocity_mps,
                message.angular_velocity_radps,
            )
        )
        self._planner_timing.publish_sample(compute_time_ms)
        command = Twist()
        command.linear.x = result.linear_velocity_mps
        command.angular.z = result.angular_velocity_radps
        self._publisher.publish(command)
        self._command_count += 1
        if self._command_count == 1 or self._command_count % self._log_every == 0:
            selected = result.selected_candidate
            clearance = (
                f"{selected.minimum_clearance_m:.3f}"
                if selected is not None
                else "n/a"
            )
            self.get_logger().info(
                "[policy][dwa-command][published] "
                f"v={result.linear_velocity_mps:.4f} m/s, "
                f"omega={result.angular_velocity_radps:.4f} rad/s, "
                f"clearance={clearance} m, "
                f"moving_admissible={result.admissible_moving_count}, "
                f"stop={result.stop_reason or 'no'}"
            )


def dwa_main(args: Optional[list[str]] = None) -> None:
    rclpy.init(args=args)
    node: Optional[DWAController] = None
    try:
        node = DWAController()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
