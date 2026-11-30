#!/usr/bin/env python3
"""Drive one staged training scene along its audited route; never train TLD3."""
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
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ros_gz_interfaces.msg import Contacts
from rosgraph_msgs.msg import Clock

from geometry_feasibility import geometric_path_check


def route_waypoints(path, goal):
    """Keep every grid-route turn, plus the exact requested goal."""
    result = []
    for i in range(1, len(path) - 1):
        a, b, c = path[i - 1], path[i], path[i + 1]
        u = (round(b[0] - a[0], 6), round(b[1] - a[1], 6))
        v = (round(c[0] - b[0], 6), round(c[1] - b[1], 6))
        if u != v:
            result.append((float(b[0]), float(b[1])))
    result.append((float(goal["x"]), float(goal["y"])))
    return result


class DetourProbe(Node):
    def __init__(self, waypoints):
        super().__init__("gbl_detour_feasibility_probe")
        self.waypoints = waypoints
        self.index = 0
        self.pose = None
        self.pose_receipt = 0.0
        self.clock = None
        self.collision = []
        self.command = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Clock, "/clock", self.on_clock, qos_profile_sensor_data)
        self.create_subscription(Contacts, "/qbot2e/contacts", self.on_contact, qos_profile_sensor_data)

    def on_clock(self, msg):
        self.clock = float(msg.clock.sec) + msg.clock.nanosec / 1e9

    def on_contact(self, msg):
        for contact in msg.contacts:
            self.collision.append([contact.collision1.name, contact.collision2.name])

    def on_pose(self, msg):
        for pose in msg.pose:
            if pose.name == "qbot2e":
                q = pose.orientation
                yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
                self.pose = (float(pose.position.x), float(pose.position.y), yaw)
                self.pose_receipt = time.monotonic()
                return

    def stop(self):
        self.command.publish(Twist())

    def tick(self):
        if self.pose is None or time.monotonic() - self.pose_receipt > 1.0:
            self.stop()
            return
        x, y, yaw = self.pose
        while self.index < len(self.waypoints) - 1 and math.dist((x, y), self.waypoints[self.index]) < .10:
            self.index += 1
        tx, ty = self.waypoints[self.index]
        error = math.atan2(math.sin(math.atan2(ty-y, tx-x)-yaw), math.cos(math.atan2(ty-y, tx-x)-yaw))
        cmd = Twist()
        cmd.angular.z = max(-1.2, min(1.2, 2.5 * error))
        cmd.linear.x = .35 if abs(error) < .35 else 0.0
        self.command.publish(cmd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--partitions", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--staged-root", type=Path, required=True)
    parser.add_argument("--resource-path", type=Path, required=True)
    parser.add_argument("--bridge-config", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sim-time-limit", type=float, default=40.0)
    parser.add_argument("--wall-time-limit", type=float, default=100.0)
    parser.add_argument("--route-clearance-m", type=float, default=0.20,
                        help="inflate the planned path beyond the robot radius by this margin")
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.catalog.read_text().splitlines() if line.strip()]
    row = next(item for item in rows if item["source_scenario_id"] == args.scene)
    partition = next(item for item in map(json.loads, args.partitions.read_text().splitlines())
                     if item["scenario_instance_id"] == row["scenario_instance_id"])
    if partition["partition"] != "TRAIN_POOL":
        raise ValueError("detour tuning probe is forbidden on held-out scenes")
    proof = next(item for item in map(json.loads, args.evidence.read_text().splitlines())
                 if item["scenario_instance_id"] == row["scenario_instance_id"])
    if not proof["passed"] or proof["configuration_hash"] != row["configuration_hash"]:
        raise ValueError("missing geometry evidence")
    manifest = json.loads((args.staged_root / row["scenario_instance_id"] / "materialization_manifest.json").read_text())
    if manifest.get("status") != "GAZEBO_CERTIFIED" or manifest["configuration_hash"] != row["configuration_hash"]:
        raise ValueError("scene has no matching Gazebo smoke certificate")
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ["GZ_PARTITION"] = f"gbl_detour_{os.getpid()}"
    os.environ["GZ_SIM_RESOURCE_PATH"] = str(args.resource_path.resolve())
    # System Gazebo Python transport bindings are installed in dist-packages.
    import sys
    sys.path.append("/usr/lib/python3/dist-packages")
    from gz.transport13 import Node as GazeboNode
    from gz.msgs10.pose_v_pb2 import Pose_V
    planned = geometric_path_check(row, 2.5, .175, .05, args.route_clearance_m)
    if not planned["GEOMETRIC_PATH_EXISTS"]:
        raise ValueError(f"no reference route with requested clearance: {planned['reason']}")
    waypoints = route_waypoints(planned["path_xy"], row["goal"])
    processes = []
    try:
        gz_args = ["gz", "sim", "-r", "-v", "1", manifest["generated_world_path"]]
        if not args.gui:
            gz_args.insert(2, "-s")
        for cmd in (gz_args, ["ros2", "run", "ros_gz_bridge", "parameter_bridge", "--ros-args", "-p", f"config_file:={args.bridge_config.resolve()}"]):
            processes.append(subprocess.Popen(cmd, env=dict(os.environ), stdout=subprocess.DEVNULL,
                                              stderr=subprocess.DEVNULL, start_new_session=True))
        rclpy.init()
        node = DetourProbe(waypoints)
        transport = GazeboNode()
        if not transport.subscribe(Pose_V, "/world/lab/pose/info", node.on_pose):
            raise RuntimeError("Gazebo world-pose subscription failed")
        start_wall = time.monotonic()
        start_sim = None
        trace = []
        status = "WALL_TIMEOUT"
        try:
            while time.monotonic() - start_wall < args.wall_time_limit:
                if any(proc.poll() is not None for proc in processes):
                    status = "SIMULATION_PROCESS_EXITED"
                    break
                rclpy.spin_once(node, timeout_sec=.05)
                if node.pose is None or node.clock is None:
                    continue
                if start_sim is None:
                    start_sim = node.clock
                elapsed = node.clock - start_sim
                trace.append({"sim_s": elapsed, "pose": list(node.pose), "waypoint_index": node.index})
                if node.collision:
                    status = "CONTACT"
                    break
                if math.dist(node.pose[:2], (row["goal"]["x"], row["goal"]["y"])) <= .15:
                    status = "GOAL_REACHED"
                    break
                if elapsed >= args.sim_time_limit:
                    status = "SIM_TIME_LIMIT"
                    break
                node.tick()
        finally:
            node.stop()
            for _ in range(3):
                rclpy.spin_once(node, timeout_sec=.05)
            node.destroy_node()
            rclpy.shutdown()
        result = {"source_scenario_id": row["source_scenario_id"], "scenario_instance_id": row["scenario_instance_id"],
                  "configuration_hash": row["configuration_hash"], "world_sha256": manifest["generated_world_sha256"],
                  "partition": partition["partition"], "status": status,
                  "sim_time_limit_s": args.sim_time_limit, "wall_time_limit_s": args.wall_time_limit,
                  "planned_clearance_m": args.route_clearance_m,
                  "elapsed_sim_s": None if start_sim is None or node.clock is None else node.clock-start_sim,
                  "goal_threshold_m": .15, "waypoints": waypoints, "contact_pairs": node.collision,
                  "trace": trace, "gui": args.gui,
                  "limitations": ["privileged grid-route follower", "not TLD3 evaluation", "not training", "one run"]}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2, sort_keys=True)
            out.write("\n")
        print(json.dumps({key: value for key, value in result.items() if key not in {"trace", "waypoints"}}, indent=2), flush=True)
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
