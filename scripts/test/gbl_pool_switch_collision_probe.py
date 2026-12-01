#!/usr/bin/env python3
"""One GUI-only Gazebo scene-replacement and base-contact probe.

No TLD3 process, training updates, replay, or collection are started. The probe
loads the existing approved bootstrap world, replaces O01 with the staged GBL
model through the same Gazebo create/remove services used by the pool handler,
then drives the robot slowly into that model and records the bridged contact.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ros_gz_interfaces.msg import Contacts

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "scripts"))
from core.gazebo_interface import contact_collision_reason, contact_matches_collision_geometry


class Probe(Node):
    def __init__(self):
        super().__init__("gbl_pool_switch_collision_probe")
        self.contacts: list[list[str]] = []
        self.contact_message_count = 0
        self.odom_xy: list[list[float]] = []
        self.cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Contacts, "/qbot2e/contacts", self.on_contacts,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)

    def on_odom(self, message: Odometry) -> None:
        self.odom_xy.append([float(message.pose.pose.position.x),
                             float(message.pose.pose.position.y)])

    def on_contacts(self, message: Contacts) -> None:
        self.contact_message_count += 1
        for contact in message.contacts:
            self.contacts.append([contact.collision1.name, contact.collision2.name])
            self.cmd.publish(Twist())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui", action="store_true", help="show the Gazebo GUI")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--drive-timeout-s", type=float, default=8.0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    bootstrap = ROOT / "dataset/scenario_design/generated_contact_v2/CAND_2e53ed6a3e6ed2b5/world.sdf"
    candidate = ROOT / "dataset/scenario_design/generated_gbl_provisional_20261028/CAND_03d5c430747b7f83/world.sdf"
    bridge = ROOT / "params/qbot2e_bridge.yaml"
    for path in (bootstrap, candidate, bridge):
        if not path.is_file():
            raise FileNotFoundError(path)

    old_world = ET.parse(bootstrap).getroot().find("world")
    new_world = ET.parse(candidate).getroot().find("world")
    model = next((item for item in new_world.findall("model") if item.get("name") == "O01"), None)
    if model is None:
        raise ValueError("staged GBL world lacks the expected O01 model")
    sdf_root = ET.Element("sdf", {"version": "1.9"})
    sdf_root.append(model)
    obstacle_sdf = ET.tostring(sdf_root, encoding="unicode")

    env = dict(os.environ)
    env["GZ_PARTITION"] = f"gbl_pool_switch_{os.getpid()}"
    env["GZ_SIM_RESOURCE_PATH"] = str((ROOT / "models").resolve())
    os.environ["GZ_PARTITION"] = env["GZ_PARTITION"]
    os.environ["GZ_SIM_RESOURCE_PATH"] = env["GZ_SIM_RESOURCE_PATH"]
    sys.path.append("/usr/lib/python3/dist-packages")
    from gz.transport13 import Node as GazeboNode
    from gz.msgs10.entity_pb2 import Entity
    from gz.msgs10.entity_factory_pb2 import EntityFactory
    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.pose_v_pb2 import Pose_V

    processes = []
    result = {"status": "FAILED", "gui": bool(args.gui), "training_started": False,
              "data_collection_started": False, "bootstrap_world": str(bootstrap),
              "replacement_world": str(candidate), "replacement_model": "O01",
              "collision_pairs": [], "production_contact_reason": None,
              "production_geometry_match": False}
    node = transport = None
    try:
        gz_cmd = ["gz", "sim", "-r", "-v", "2", str(bootstrap)]
        if not args.gui:
            gz_cmd.insert(2, "-s")
        for command in (gz_cmd, ["ros2", "run", "ros_gz_bridge", "parameter_bridge",
                                 "--ros-args", "-p", f"config_file:={bridge.resolve()}"]):
            processes.append(subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL,
                                              stderr=subprocess.DEVNULL, start_new_session=True))

        transport = GazeboNode()
        world_poses = {}
        pose_sequence = [0]
        def on_world_pose(message):
            world_poses.clear()
            for item in message.pose:
                world_poses[item.name] = [float(item.position.x), float(item.position.y),
                                          float(item.position.z)]
            pose_sequence[0] += 1
        if not transport.subscribe(Pose_V, "/world/lab/pose/info", on_world_pose):
            raise RuntimeError("Gazebo world-pose subscription failed")
        rclpy.init()
        node = Probe()

        def request(service, req, req_type):
            deadline = time.monotonic() + 20.0
            last = None
            while time.monotonic() < deadline:
                ok, response = transport.request(service, req, req_type, Boolean, 1000)
                if ok and response.data:
                    return
                last = response
                time.sleep(.25)
            raise TimeoutError(f"Gazebo request failed: {service}; response={last}")

        def wait_world_pose(predicate, after_sequence, timeout_s=5.0):
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.05)
                if pose_sequence[0] > after_sequence and predicate(world_poses):
                    return dict(world_poses)
                time.sleep(.02)
            return None

        # Remove the bootstrap obstacle and install the staged GBL model.
        removed_after = pose_sequence[0]
        request("/world/lab/remove", Entity(name="O01", type=Entity.MODEL), Entity)
        if wait_world_pose(lambda poses: "O01" not in poses, removed_after) is None:
            raise TimeoutError("remove reply arrived but fresh world poses still showed O01")
        result["old_obstacle_removal_observed"] = True
        created_after = pose_sequence[0]
        request("/world/lab/create", EntityFactory(sdf=obstacle_sdf, allow_renaming=False), EntityFactory)
        result["replacement_services"] = ["/world/lab/remove", "/world/lab/create"]
        observed = wait_world_pose(
            lambda poses: ("O01" in poses and abs(poses["O01"][0] - .85) < .02
                           and abs(poses["O01"][1]) < .02),
            created_after,
        )
        result["inserted_obstacle_world_pose"] = None if observed is None else observed.get("O01")
        if observed is None:
            result["status"] = "REPLACEMENT_MODEL_POSE_MISMATCH"
            raise RuntimeError(result["status"])
        result["replacement_pose_observed"] = True

        # Align the robot with the recorded GBL_A_01 start pose before contact.
        reset = Pose_V()
        pose = reset.pose.add()
        pose.name = "qbot2e"
        pose.position.x, pose.position.y, pose.position.z = 0.0, 0.0, 0.01
        pose.orientation.w = 1.0
        request("/world/lab/set_pose_vector", reset, Pose_V)

        ready_deadline = time.monotonic() + 10.0
        while time.monotonic() < ready_deadline and (node.count_publishers("/odom") == 0
                                                       or node.count_publishers("/qbot2e/contacts") == 0):
            rclpy.spin_once(node, timeout_sec=.1)
        result["bridge_publishers"] = {"odom": node.count_publishers("/odom"),
                                       "contacts": node.count_publishers("/qbot2e/contacts")}
        deadline = time.monotonic() + args.drive_timeout_s
        command = Twist()
        command.linear.x = .12
        while time.monotonic() < deadline and not node.contacts:
            if any(process.poll() is not None for process in processes):
                raise RuntimeError("Gazebo or ROS-Gazebo bridge exited during the probe")
            node.cmd.publish(command)
            rclpy.spin_once(node, timeout_sec=.05)
        node.cmd.publish(Twist())
        for _ in range(5):
            rclpy.spin_once(node, timeout_sec=.05)

        result["collision_pairs"] = node.contacts
        result["contact_message_count"] = node.contact_message_count
        result["robot_world_pose_at_end"] = world_poses.get("qbot2e")
        result["odom_samples"] = len(node.odom_xy)
        result["odom_start_xy"] = node.odom_xy[0] if node.odom_xy else None
        result["odom_end_xy"] = node.odom_xy[-1] if node.odom_xy else None
        result["odom_distance_m"] = (math.dist(node.odom_xy[0], node.odom_xy[-1])
                                     if len(node.odom_xy) >= 2 else None)
        reason = contact_collision_reason(
            (tuple(pair) for pair in node.contacts),
            robot_base_collision="qbot2e::base_link::base_collision",
        )
        result["production_contact_reason"] = reason
        result["production_geometry_match"] = bool(
            reason and contact_matches_collision_geometry(reason, "obstacle:O01"))
        result["status"] = "CONTACT_RECEIVED_AND_MATCHED" if result["production_geometry_match"] \
            else "CONTACT_NOT_CONFIRMED"
        result["limitations"] = [
            "isolated Gazebo/ROS bridge only; TLD3 episode terminal callback was not launched",
            "single GBL_A_01 obstacle replacement and contact, not repeated robustness",
            "no training, optimizer updates, replay, or dataset collection",
        ]
    finally:
        if node is not None:
            node.cmd.publish(Twist())
            node.destroy_node()
            rclpy.shutdown()
        for proc in reversed(processes):
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return 0 if result["status"] == "CONTACT_RECEIVED_AND_MATCHED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
