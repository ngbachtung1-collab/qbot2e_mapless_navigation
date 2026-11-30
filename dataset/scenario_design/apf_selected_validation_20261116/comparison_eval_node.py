#!/usr/bin/env python3
"""One-trial experiment adapter around the existing fail-closed Sim09 evaluator.

The TLD3 mode uses the frozen actor unchanged. The APF mode calls the existing
APF controller function on the current observation and reuses the evaluator's
episode reset, terminal handshake, and trajectory recorder. Both modes stop
after one terminal receipt and never write replay or training updates.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "dataset/scenario_design/experimental_extra_hard_20261028"))

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from qbot2e_sim.msg import QbotObservation

import scenario_handler_runtime
scenario_handler_runtime.PRIMARY_FAMILIES.add("EXPERIMENTAL_OBSTACLE_AVOIDANCE")
import train_pool_eval_contract as contract
import tld3_eval_node_sim09 as evaluator
from apf_controller import compute_apf_command

evaluator.load_validation_protocol = contract.load_validation_protocol
evaluator.select_validation_case = contract.select_validation_case

_original_observation = evaluator.TLD3Simulation09EvaluationNode._on_observation
_original_finish = evaluator.TLD3Simulation09EvaluationNode._finish_episode


def _remember_observation(self, message: QbotObservation) -> None:
    self._l_corner_apf_observation = message
    _original_observation(self, message)


def _choose_apf_action(self) -> np.ndarray:
    message = getattr(self, "_l_corner_apf_observation", None)
    if message is None:
        raise RuntimeError("APF action requested without a current observation")

    result, elapsed_ms = self._planner_timing.measure(
        lambda: compute_apf_command(
            message.depth_sectors,
            message.goal_distance_m,
            message.goal_angle_rad,
        )
    )
    self._planner_timing.publish_sample(elapsed_ms)
    command = Twist()
    command.linear.x = result.linear_velocity_mps
    command.angular.z = result.angular_velocity_radps
    self._command_publisher.publish(command)
    self._latest_command_v = command.linear.x
    self._latest_command_w = command.angular.z
    action = np.asarray(
        [command.linear.x / self._v_max, command.angular.z / self._w_max],
        dtype=np.float32,
    )
    self._l_corner_apf_command_count = getattr(self, "_l_corner_apf_command_count", 0) + 1
    if self._l_corner_apf_command_count == 1 or self._l_corner_apf_command_count % 10 == 0:
        self._log(
            "info", "policy", "apf-command", "published",
            (f"count={self._l_corner_apf_command_count}; "
             f"v={command.linear.x:.4f}m/s; omega={command.angular.z:.4f}rad/s; "
             f"nearest={result.nearest_obstacle_m:.3f}m; "
             f"active_sectors={result.active_repulsive_sectors}; "
             f"stop={result.stop_reason or 'no'}"),
        )
    return action


def _finish_one_trial(self, outcome: str) -> None:
    _original_finish(self, outcome)
    if self._episode_id >= self._maximum_episodes:
        self._next_episode_due = float("inf")
        # Allow DDS to deliver the terminal lifecycle event before shutdown.
        time.sleep(0.5)
        if rclpy.ok():
            rclpy.shutdown()


def main() -> None:
    controller = os.environ.get("QBOT_L_CORNER_CONTROLLER", "tld3").strip().lower()
    if controller not in {"apf", "tld3"}:
        raise ValueError(f"unsupported L-corner controller: {controller!r}")
    node_class = evaluator.TLD3Simulation09EvaluationNode
    node_class._finish_episode = _finish_one_trial
    if controller == "apf":
        node_class._on_observation = _remember_observation
        node_class._choose_eval_action = _choose_apf_action
    print(
        f"[L-CORNER-EXPERIMENT] controller={controller}; "
        "one trial; terminal handshake required; no replay admission",
        flush=True,
    )
    evaluator.main()


if __name__ == "__main__":
    main()
