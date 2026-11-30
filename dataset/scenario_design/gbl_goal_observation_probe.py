#!/usr/bin/env python3
"""Check the live Sim09 world-goal observation without issuing robot actions."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

import rclpy
from geometry_msgs.msg import Point, Pose2D
from nav_msgs.msg import Odometry
from qbot2e_sim.msg import QbotObservation
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data


class GoalProbe(Node):
    def __init__(self, row):
        super().__init__("gbl_goal_observation_probe")
        self.row = row
        self.odom = None
        self.observation = None
        durable = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.goal = self.create_publisher(Point, "/qbot2e/training_goal_world", durable)
        self.origin = self.create_publisher(Pose2D, "/qbot2e/episode_odom_origin", durable)
        self.create_subscription(Odometry, "/odom", self.odom_callback, qos_profile_sensor_data)
        self.create_subscription(QbotObservation, "/qbot2e/observation", self.observation_callback, 10)
        self.create_timer(.25, self.publish_references)

    def odom_callback(self, msg):
        self.odom = msg

    def publish_references(self):
        if self.odom is None:
            return
        q = self.odom.pose.pose.orientation
        yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        p = self.odom.pose.pose.position
        self.origin.publish(Pose2D(x=float(p.x), y=float(p.y), theta=yaw))
        self.goal.publish(Point(x=float(self.row["goal"]["x"]), y=float(self.row["goal"]["y"]), z=0.0))

    def observation_callback(self, msg):
        if self.odom is not None and self.observation is None:
            self.observation = msg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--staged-root", type=Path, required=True)
    parser.add_argument("--resource-path", type=Path, required=True)
    parser.add_argument("--bridge-config", type=Path, required=True)
    parser.add_argument("--observation-executable", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--timeout", type=float, default=40.0)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.catalog.read_text().splitlines() if line.strip()]
    matches = [row for row in rows if row["source_scenario_id"] == args.scene]
    if len(matches) != 1:
        raise ValueError("scene ID must uniquely match one staged candidate")
    row = matches[0]
    manifest = json.loads((args.staged_root / row["scenario_instance_id"] / "materialization_manifest.json").read_text())
    if manifest.get("status") != "GAZEBO_CERTIFIED" or manifest["configuration_hash"] != row["configuration_hash"]:
        raise ValueError("staged scene lacks matching smoke certificate")
    if args.output.exists():
        raise FileExistsError(args.output)
    env = dict(os.environ)
    env["GZ_PARTITION"] = f"gbl_goal_{os.getpid()}"
    env["GZ_SIM_RESOURCE_PATH"] = str(args.resource_path.resolve())
    processes = []
    commands = [
        ["gz", "sim", "-s", "-r", "-v", "1", manifest["generated_world_path"]],
        ["ros2", "run", "ros_gz_bridge", "parameter_bridge", "--ros-args", "-p", f"config_file:={args.bridge_config.resolve()}"],
        ["ros2", "run", "ros_gz_image", "image_bridge", "/qbot2e/depth/image_raw"],
        [str(args.observation_executable.resolve()), "--ros-args", "-p", "goal_topic:=/qbot2e/training_goal_world",
         "-p", "gazebo_pose_topic:=/world/lab/pose/info", "-p", "gazebo_robot_entity_name:=qbot2e",
         "-p", "require_episode_references:=true", "-p", "use_sim_time:=true"],
    ]
    try:
        for command in commands:
            processes.append(subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL,
                                              stderr=subprocess.DEVNULL, start_new_session=True))
        # ROS uses DDS, Gazebo uses its own partition.  This node only uses ROS.
        rclpy.init()
        node = GoalProbe(row)
        try:
            deadline = time.monotonic() + args.timeout
            while node.observation is None and time.monotonic() < deadline:
                if any(proc.poll() is not None for proc in processes):
                    raise RuntimeError("a required simulation/observation process exited")
                rclpy.spin_once(node, timeout_sec=.2)
            if node.observation is None:
                raise TimeoutError("no goal-aware observation received")
            actual = float(node.observation.goal_distance_m)
            expected = math.dist((row["start"]["x"], row["start"]["y"]),
                                 (row["goal"]["x"], row["goal"]["y"]))
            result = {"source_scenario_id": row["source_scenario_id"],
                      "scenario_instance_id": row["scenario_instance_id"],
                      "configuration_hash": row["configuration_hash"],
                      "world_sha256": manifest["generated_world_sha256"],
                      "expected_start_goal_distance_m": expected,
                      "observed_goal_distance_m": actual,
                      "absolute_error_m": abs(actual - expected),
                      "tolerance_m": .05, "observation_vector_length": len(node.observation.vector),
                      "status": "PASS_REAL" if abs(actual - expected) <= .05 and len(node.observation.vector) == 22 else "FAIL_REAL",
                      "limitations": ["no motion", "one start pose", "goal published by test probe"]}
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as out:
                json.dump(result, out, indent=2, sort_keys=True)
                out.write("\n")
            print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        finally:
            node.destroy_node()
            rclpy.shutdown()
    finally:
        for proc in reversed(processes):
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)


if __name__ == "__main__":
    main()
