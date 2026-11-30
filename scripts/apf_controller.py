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


def main(args: Optional[list[str]] = None) -> None:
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


if __name__ == "__main__":
    main(sys.argv)
