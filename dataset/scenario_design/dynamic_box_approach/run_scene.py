#!/usr/bin/env python3
"""Prepare and preview moving-box variants of the last GBL scene.

The preview is isolated from the collection and training systems.  Gazebo's
velocity-control system drives a physical collision box at the chosen speed.
The world starts paused so that the operator can see it before motion begins.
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


ROOT = Path(__file__).resolve().parents[3]
DIRECTORY = Path(__file__).resolve().parent
SOURCE_WORLD = ROOT / "dataset/scenario_design/generated_gbl_farther_start_040_20261029/CAND_5e3a6861fe14f3c7/world.sdf"
GUI_CONFIG = Path("/home/tung/qbot2e_path_planning/install/qbot2e_sim/share/qbot2e_sim/gui/teleop.config")
GUI_PLUGIN_DIR = Path("/home/tung/qbot2e_path_planning/install/qbot2e_sim/lib/qbot2e_sim")
SPEED_MPS = 0.3
ANGLE_DEG = 70.0
FRONTAL_START_OFFSET_M = 0.5
CAMERA_FORWARD_OFFSET_M = 0.09
CAMERA_HORIZONTAL_FOV_RAD = 0.9948376736


def prepare_scene(side: str, reference: str) -> dict:
    """Create a separate world without changing the certified source scene."""
    tree = ET.parse(SOURCE_WORLD)
    world = tree.getroot().find("world")
    if world is None:
        raise ValueError("Source world is missing its world element")
    robot = next(item for item in world.findall("include") if item.findtext("name") == "qbot2e")
    box = next(item for item in world.findall("model") if item.get("name") == "O01")
    robot_pose = [float(value) for value in robot.findtext("pose").split()]
    box_pose = [float(value) for value in box.findtext("pose").split()]
    if side == "frontal":
        box_pose[0] += FRONTAL_START_OFFSET_M
    if abs(robot_pose[5]) > 1e-9 or abs(box_pose[5]) > 1e-9:
        raise ValueError("This preview expects the source robot and box to face along world X")
    link = box.find("link")
    collision = link.find("collision")
    size = [float(value) for value in collision.findtext("geometry/box/size").split()]
    if size != [0.5, 0.5, 0.5]:
        raise ValueError("Source obstacle is not the expected 0.5 m box")

    forward_angle = 0.0 if side == "frontal" else (ANGLE_DEG if reference == "forward" else 90.0 - ANGLE_DEG)
    angle = math.radians(forward_angle)
    toward_speed = SPEED_MPS * math.cos(angle)
    sideways_speed = SPEED_MPS * math.sin(angle)
    side_sign = 1.0 if side == "left" else -1.0
    forward_separation = box_pose[0] - robot_pose[0]
    camera_depth = box_pose[0] - robot_pose[0] - CAMERA_FORWARD_OFFSET_M
    # Keep the centre inside the camera's initial field of view.  At a steep
    # sideways angle a direct collision course is geometrically incompatible
    # with that field of view; retain the requested heading and camera view.
    camera_limit = camera_depth * math.tan(CAMERA_HORIZONTAL_FOV_RAD / 2.0) * 0.8
    lateral_offset = min(forward_separation * math.tan(angle), camera_limit)
    box_pose[1] = robot_pose[1] + side_sign * lateral_offset
    box.find("pose").text = " ".join(f"{v:.12g}" for v in box_pose)
    box.find("static").text = "false"

    # The static source has no inertia.  SDFormat's default dynamic mass is
    # 1 kg; use the corresponding solid-box inertia at its centre of mass.
    mass = 1.0
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "pose").text = "0 0 0.25 0 0 0"
    ET.SubElement(inertial, "mass").text = str(mass)
    inertia = ET.SubElement(inertial, "inertia")
    for name, value in (("ixx", mass * (size[1] ** 2 + size[2] ** 2) / 12),
                        ("iyy", mass * (size[0] ** 2 + size[2] ** 2) / 12),
                        ("izz", mass * (size[0] ** 2 + size[1] ** 2) / 12),
                        ("ixy", 0), ("ixz", 0), ("iyz", 0)):
        ET.SubElement(inertia, name).text = f"{value:.12g}"

    # A driven slider must not lose speed to the ground contact solver.  Keep
    # gravity and the collision geometry, and use zero surface friction.
    surface = ET.SubElement(collision, "surface")
    friction = ET.SubElement(surface, "friction")
    ode = ET.SubElement(friction, "ode")
    ET.SubElement(ode, "mu").text = "0"
    ET.SubElement(ode, "mu2").text = "0"
    bullet = ET.SubElement(friction, "bullet")
    ET.SubElement(bullet, "friction").text = "0"
    ET.SubElement(bullet, "friction2").text = "0"

    velocity = [-toward_speed, -side_sign * sideways_speed, 0.0]
    plugin = ET.SubElement(box, "plugin", {
        "filename": "gz-sim-velocity-control-system",
        "name": "gz::sim::systems::VelocityControl",
    })
    ET.SubElement(plugin, "link_name").text = "geometry"
    ET.SubElement(plugin, "initial_linear").text = " ".join(f"{v:.12g}" for v in velocity)
    ET.SubElement(plugin, "initial_angular").text = "0 0 0"

    destination = DIRECTORY / f"{reference}_{side}"
    destination.mkdir(parents=True, exist_ok=True)
    world_path = destination / "world.sdf"
    ET.indent(tree, space="  ")
    tree.write(world_path, encoding="utf-8", xml_declaration=True)
    metadata = {
        "source_world": str(SOURCE_WORLD),
        "world": str(world_path),
        "side_seen_by_robot": side,
        "angle_degrees": 0.0 if side == "frontal" else ANGLE_DEG,
        "angle_reference": "forward" if side == "frontal" else reference,
        "angle_from_approach_axis_degrees": forward_angle,
        "velocity_world_mps": velocity,
        "speed_mps": SPEED_MPS,
        "box_start_xyz": box_pose[:3],
        "robot_start_xyz": robot_pose[:3],
        "initial_camera_bearing_degrees": math.degrees(math.atan2(box_pose[1] - robot_pose[1], camera_depth)),
        "camera_horizontal_fov_degrees": math.degrees(CAMERA_HORIZONTAL_FOV_RAD),
        "box_size_m": size,
        "mass_kg": mass,
        "box_surface_friction": 0.0,
        "gravity_enabled": True,
        "collection_enabled": False,
        "training_enabled": False,
        "status": "PREVIEW_NOT_COLLECTION_CERTIFIED",
    }
    (destination / "scene.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


def run_scene(metadata: dict) -> None:
    if not GUI_CONFIG.is_file() or not GUI_PLUGIN_DIR.is_dir():
        raise FileNotFoundError("The installed Gazebo GUI configuration or Teleop observer is missing")
    sys.path.append("/usr/lib/python3/dist-packages")
    from gz.transport13 import Node
    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.world_control_pb2 import WorldControl

    env = os.environ.copy()
    env["GZ_PARTITION"] = f"qbot_dynamic_box_{os.getpid()}"
    env["GZ_SIM_RESOURCE_PATH"] = str((ROOT / "models").resolve())
    env["GZ_GUI_PLUGIN_PATH"] = str(GUI_PLUGIN_DIR)
    os.environ["GZ_PARTITION"] = env["GZ_PARTITION"]
    node = Node()
    log_path = Path(metadata["world"]).parent / "preview.log"
    with log_path.open("w", encoding="utf-8") as log:
        # Gazebo starts paused; it cannot move through its entire approach
        # while the GUI is still opening.
        process = subprocess.Popen(
            ["gz", "sim", "-v", "3", "--gui-config", str(GUI_CONFIG), metadata["world"]],
            env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Gazebo exited before readiness; see {log_path}")
                if "/world/lab/control" in node.service_list():
                    break
                time.sleep(.2)
            else:
                raise TimeoutError(f"Gazebo world control did not appear; see {log_path}")
            print(f"READY {metadata['side_seen_by_robot']} scene, PAUSED. Commands: start | pause | quit", flush=True)
            for line in sys.stdin:
                command = line.strip().lower()
                if command in {"start", "pause"}:
                    req = WorldControl(pause=command == "pause")
                    ok, response = node.request("/world/lab/control", req, WorldControl, Boolean, 5000)
                    if not ok or not response.data:
                        print(f"FAILED: {command} request rejected", flush=True)
                    else:
                        print("RUNNING" if command == "start" else "PAUSED", flush=True)
                elif command in {"quit", "exit"}:
                    break
                else:
                    print("Commands: start | pause | quit", flush=True)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angle-reference", choices=("lateral", "forward"), required=True,
                        help="measure 70 degrees from the camera's left-right axis or its straight approach axis")
    parser.add_argument("--side", choices=("left", "right", "frontal"), default="left")
    parser.add_argument("--prepare-only", action="store_true", help="create the worlds without starting Gazebo")
    args = parser.parse_args()
    scenes = {side: prepare_scene(side, args.angle_reference) for side in ("left", "right", "frontal")}
    print(json.dumps(scenes, indent=2, sort_keys=True), flush=True)
    if not args.prepare_only:
        run_scene(scenes[args.side])


if __name__ == "__main__":
    main()
