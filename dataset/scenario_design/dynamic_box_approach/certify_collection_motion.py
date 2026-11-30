#!/usr/bin/env python3
"""Verify a staged moving-box world in isolated Gazebo, without collection."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.append("/usr/lib/python3/dist-packages")
from gz.transport13 import Node
from gz.msgs10.contacts_pb2 import Contacts
from gz.msgs10.image_pb2 import Image
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.twist_pb2 import Twist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STAGED = HERE / "collection_staged"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("left", "right", "frontal"), required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in (STAGED / "candidate_catalog.jsonl").read_text().splitlines() if line.strip()]
    row = next(item for item in rows if item["dynamic_motion"]["preview_side"] == args.side)
    index = json.loads((STAGED / "generated/materialization_index.json").read_text())
    entry = next(item for item in index["entries"] if item["scenario_instance_id"] == row["scenario_instance_id"])
    manifest = json.loads(Path(entry["manifest_path"]).read_text())
    world = Path(manifest["generated_world_path"])
    digest = hashlib.sha256(world.read_bytes()).hexdigest()
    if (entry["status"] != "GAZEBO_CERTIFIED" or manifest["status"] != "GAZEBO_CERTIFIED"
            or digest != entry["generated_world_sha256"] or digest != manifest["generated_world_sha256"]
            or manifest.get("dynamic_motion") != row["dynamic_motion"]):
        raise ValueError("stationary startup certificate or motion identity does not match the world")

    env = os.environ.copy()
    env["GZ_PARTITION"] = f"qbot_dynamic_cert_{args.side}_{os.getpid()}"
    env["GZ_SIM_RESOURCE_PATH"] = str(ROOT / "models")
    os.environ["GZ_PARTITION"] = env["GZ_PARTITION"]
    node = Node()
    poses: list[tuple[float, float, float, float]] = []
    contact_pairs: list[tuple[str, str]] = []
    images: list[list[int]] = []

    def on_pose(message: Pose_V) -> None:
        names = {pose.name for pose in message.pose}
        if not {"qbot2e", "O01"}.issubset(names):
            return
        obstacle = next(pose for pose in message.pose if pose.name == "O01")
        stamp = message.header.stamp.sec + message.header.stamp.nsec / 1e9
        poses.append((stamp, obstacle.position.x, obstacle.position.y, time.monotonic()))

    def on_contact(message: Contacts) -> None:
        for item in message.contact:
            pair = (item.collision1.name, item.collision2.name)
            if "O01::" in " ".join(pair) and "qbot2e::base_link::base_collision" in pair:
                contact_pairs.append(pair)

    def on_image(message: Image) -> None:
        if not images:
            images.append([int(message.width), int(message.height), len(message.data)])

    node.subscribe(Pose_V, "/world/lab/dynamic_pose/info", on_pose)
    node.subscribe(Contacts, "/qbot2e/contacts", on_contact)
    node.subscribe(Image, "/qbot2e/depth/image_raw", on_image)
    publisher = node.advertise("/model/O01/cmd_vel", Twist)
    log_path = world.parent / "dynamic_motion_certification.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(["gz", "sim", "-s", "-r", "-v", "2", str(world)],
                                   env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Gazebo exited; see {log_path}")
                if publisher.has_connections() and len(poses) >= 10 and poses[-1][0] - poses[0][0] >= 0.5 and images:
                    break
                time.sleep(.05)
            else:
                raise TimeoutError("moving-box controller, initial poses, or camera did not become ready")
            start, held = poses[0], poses[-1]
            stationary_displacement = math.hypot(held[1] - start[1], held[2] - start[2])
            expected_pose = row["obstacles"][0]["pose"]
            if stationary_displacement > 0.002 or math.hypot(held[1] - expected_pose["x_m"], held[2] - expected_pose["y_m"]) > 0.01:
                raise RuntimeError("box did not remain at its certified start while waiting")
            if contact_pairs:
                raise RuntimeError("box was already touching the robot before motion")
            velocity = row["dynamic_motion"]["velocity_world_mps"]
            command = Twist()
            command.linear.x, command.linear.y, command.linear.z = velocity
            published = time.monotonic()
            for _ in range(5):
                publisher.publish(command)
                time.sleep(.05)
            deadline = time.monotonic() + 35
            while time.monotonic() < deadline:
                after = [pose for pose in poses if pose[3] >= published + .3]
                if contact_pairs and after and after[-1][0] - after[0][0] >= 1.0:
                    break
                if process.poll() is not None:
                    raise RuntimeError("Gazebo exited during motion")
                time.sleep(.05)
            else:
                raise TimeoutError("moving obstacle did not produce the expected contact")
            first = after[0]
            last = next(pose for pose in after if pose[0] - first[0] >= 1.0)
            dt = last[0] - first[0]
            measured = [(last[1] - first[1]) / dt, (last[2] - first[2]) / dt]
            if math.hypot(measured[0] - velocity[0], measured[1] - velocity[1]) > .01:
                raise RuntimeError(f"observed velocity differs from the scenario: {measured}")
            evidence = {
                "schema_version": "dynamic-box-gazebo-motion-evidence-1.0",
                "status": "PASS_REAL", "execution_mode": "ISOLATED_NO_COLLECTION_NO_TRAINING",
                "scenario_instance_id": row["scenario_instance_id"],
                "configuration_hash": row["configuration_hash"], "world_sha256": digest,
                "stationary_start_displacement_m": stationary_displacement,
                "commanded_velocity_world_mps": velocity,
                "observed_velocity_xy_mps": measured,
                "observed_speed_mps": math.hypot(*measured),
                "measurement_sim_duration_s": dt,
                "depth_frame_width_height_bytes": images[0],
                "robot_base_contact_pair": list(contact_pairs[0]),
            }
            path = world.parent / "dynamic_motion_evidence.json"
            path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
            print(json.dumps(evidence, indent=2, sort_keys=True), flush=True)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)


if __name__ == "__main__":
    main()
