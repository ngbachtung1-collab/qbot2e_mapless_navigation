#!/usr/bin/env python3
"""Bounded no-motion Gazebo depth probe for staged blockage candidates."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from geometry_classifier import obstacle_boxes


def box_ray_depth(box, origin, yaw, slope):
    """Ray is parametrized by optical-axis depth, not radial distance."""
    bx, by = box["x"], box["y"]
    c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
    dx, dy = origin[0] - bx, origin[1] - by
    ox, oy = c * dx + s * dy, -s * dx + c * dy
    # Positive pixel offset points to the camera's right (negative local Y).
    wx = math.cos(yaw) + slope * math.sin(yaw)
    wy = math.sin(yaw) - slope * math.cos(yaw)
    vx, vy = c * wx + s * wy, -s * wx + c * wy
    low, high = 0.0, float("inf")
    for p, v, half in ((ox, vx, box["length"] / 2), (oy, vy, box["width"] / 2)):
        if abs(v) < 1e-12:
            if abs(p) > half:
                return None
        else:
            a, b = sorted(((-half - p) / v, (half - p) / v))
            low, high = max(low, a), min(high, b)
    return low if low <= high and high >= 0.15 and low <= 6.0 else None


class ImageProbe(Node):
    def __init__(self):
        super().__init__("gbl_depth_visibility_probe")
        self.image = None
        self.create_subscription(Image, "/qbot2e/depth/image_raw", self.receive, qos_profile_sensor_data)

    def receive(self, message):
        if self.image is None and message.encoding == "32FC1" and message.width == 640 and message.height == 480:
            self.image = message


def probe(row, manifest, resource_path, timeout):
    env = dict(os.environ)
    env["GZ_PARTITION"] = f"gbl_depth_{os.getpid()}"
    env["GZ_SIM_RESOURCE_PATH"] = str(resource_path.resolve())
    # The bridge process receives the same isolated transport partition.
    server = bridge = None
    try:
        server = subprocess.Popen(["gz", "sim", "-s", "-r", "-v", "1", manifest["generated_world_path"]],
                                  env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  start_new_session=True)
        bridge = subprocess.Popen(["ros2", "run", "ros_gz_image", "image_bridge", "/qbot2e/depth/image_raw"],
                                  env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  start_new_session=True)
        rclpy.init()
        node = ImageProbe()
        try:
            deadline = time.monotonic() + timeout
            while node.image is None and time.monotonic() < deadline:
                if server.poll() is not None or bridge.poll() is not None:
                    raise RuntimeError("Gazebo server or depth bridge exited before first image")
                rclpy.spin_once(node, timeout_sec=.2)
            if node.image is None:
                raise TimeoutError("No 640x480 32FC1 depth frame received")
            msg = node.image
            endian = ">f4" if msg.is_bigendian else "<f4"
            pixels = np.frombuffer(bytes(msg.data), dtype=endian).reshape(msg.height, msg.step // 4)[:, :msg.width]
            yaw = float(row["start"]["yaw"])
            origin = (float(row["start"]["x"]) + .09 * math.cos(yaw),
                      float(row["start"]["y"]) + .09 * math.sin(yaw))
            boxes = [box for obstacle in row["obstacles"] for box in obstacle_boxes(obstacle, 0)]
            focal = msg.width / (2 * math.tan(.9948376736 / 2))
            matches, geometric, valid = 0, 0, 0
            for col in range(0, msg.width, 4):
                slope = (col + .5 - msg.width / 2) / focal
                candidates = [distance for box in boxes if (distance := box_ray_depth(box, origin, yaw, slope)) is not None]
                if not candidates:
                    continue
                geometric += 1
                observed = float(pixels[msg.height // 2, col])
                if math.isfinite(observed):
                    valid += 1
                    if abs(observed - min(candidates)) <= .08:
                        matches += 1
            return {"scenario_instance_id": row["scenario_instance_id"], "source_scenario_id": row["source_scenario_id"],
                    "configuration_hash": row["configuration_hash"], "world_sha256": manifest["generated_world_sha256"],
                    "image_width": msg.width, "image_height": msg.height, "encoding": msg.encoding,
                    "stamp_sec": msg.header.stamp.sec, "stamp_nanosec": msg.header.stamp.nanosec,
                    "sampled_columns": 160, "geometric_obstacle_columns": geometric,
                    "finite_geometric_columns": valid, "depth_matched_columns": matches,
                    "depth_match_tolerance_m": .08,
                    "status": "DEPTH_CONFIRMED" if matches else "NO_DEPTH_MATCH",
                    "limitations": ["single spawn frame", "horizontal center row only", "not a navigation test"]}
        finally:
            node.destroy_node()
            rclpy.shutdown()
    finally:
        for proc in (bridge, server):
            if proc and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--staged-root", type=Path, required=True)
    parser.add_argument("--resource-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.catalog.read_text().splitlines() if line.strip()]
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", buffering=1) as out:
        for row in rows[:args.limit]:
            manifest_path = args.staged_root / row["scenario_instance_id"] / "materialization_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("status") != "GAZEBO_CERTIFIED" or manifest["configuration_hash"] != row["configuration_hash"]:
                raise ValueError(f"uncertified or mismatched scene: {row['scenario_instance_id']}")
            result = probe(row, manifest, args.resource_path, args.timeout)
            out.write(json.dumps(result, sort_keys=True) + "\n")
            print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
