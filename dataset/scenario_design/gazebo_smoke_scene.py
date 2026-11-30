#!/usr/bin/env python3
"""Isolated S4-B Gazebo smoke runner; never starts training or collection."""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import xml.etree.ElementTree as ET
from typing import Any

from scenario_materializer import (refresh_materialization_index, verify_gazebo_evidence,
                                   verify_materialization)


EXECUTION_MODE = "ISOLATED_HEADLESS_NO_TRAINING_NO_INFERENCE_NO_COLLECTION"


def parse_named_pose(text: str, name: str) -> dict[str, list[float]]:
    """Extract one top-level named pose from ``gz topic`` protobuf text."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.strip() != f'name: "{name}"':
            continue
        position = {"x": 0.0, "y": 0.0, "z": 0.0}
        orientation = {"x": 0.0, "y": 0.0, "z": 0.0, "w": 0.0}
        section = None
        depth = 0
        for current in lines[index + 1:]:
            stripped = current.strip()
            if stripped in {"position {", "orientation {"}:
                section = stripped.split()[0]
                depth += 1
                continue
            if stripped == "}":
                if depth == 0:
                    break
                depth -= 1
                if depth == 0:
                    section = None
                continue
            if section and ":" in stripped:
                key, value = stripped.split(":", 1)
                target = position if section == "position" else orientation
                if key in target:
                    target[key] = float(value.strip())
        return {"position": [position["x"], position["y"], position["z"]],
                "orientation_xyzw": [orientation["x"], orientation["y"], orientation["z"], orientation["w"]]}
    raise ValueError(f"pose for {name!r} not found")


def parse_string_message(text: str) -> str:
    marker = "data:"
    start = text.find(marker)
    if start < 0:
        raise ValueError("Gazebo StringMsg response lacks data field")
    literal = text[start + len(marker):].strip()
    value = ast.literal_eval(literal)
    if not isinstance(value, str):
        raise ValueError("Gazebo StringMsg data is not text")
    return value


def live_components(world_sdf: str, object_id: str) -> list[dict[str, Any]]:
    world = ET.fromstring(world_sdf).find("world")
    if world is None:
        raise ValueError("live generated SDF has no world")
    model = next((item for item in world.findall("model") if item.get("name") == object_id), None)
    if model is None:
        raise ValueError(f"live generated SDF lacks {object_id}")
    result = []
    for collision in model.find("link").findall("collision"):
        name = collision.get("name", "")
        if name.endswith("_collision"):
            name = name[:-10]
        result.append({"name": name,
                       "pose": [float(value) for value in collision.findtext("pose").split()],
                       "size": [float(value) for value in collision.findtext("geometry/box/size").split()]})
    return result


def live_model_names(world_sdf: str) -> list[str]:
    world = ET.fromstring(world_sdf).find("world")
    if world is None:
        raise ValueError("live generated SDF has no world")
    names = [model.get("name") for model in world.findall("model")]
    if any(not name for name in names) or len(names) != len(set(names)):
        raise ValueError("live generated SDF has missing or duplicate model names")
    return sorted(names)


def _run(command: list[str], environment: dict[str, str], timeout_s: float) -> str:
    """Run a Gazebo client, retrying only its observed transient glibc abort."""
    completed = None
    for attempt in range(1, 4):
        completed = subprocess.run(command, env=environment, text=True, capture_output=True,
                                   timeout=timeout_s, check=False)
        if completed.returncode == 0:
            return completed.stdout
        transient_glibc_abort = (
            completed.returncode < 0
            and "__pthread_tpp_change_priority" in completed.stderr
            and "assertion failed" in completed.stderr
        )
        # Harmonic's short-lived transport client has also occasionally
        # exited with SIGSEGV during discovery, before it produced any scene
        # evidence.  Treat only that client-side failure as retryable; all
        # nonzero service replies and every evidence mismatch remain fatal.
        transient_topic_client_crash = (
            command[:2] == ["gz", "topic"] and completed.returncode == -11
        )
        if not (transient_glibc_abort or transient_topic_client_crash) or attempt == 3:
            break
        time.sleep(.2)
    assert completed is not None
    raise RuntimeError(f"command failed ({completed.returncode}): {' '.join(command)}\n{completed.stderr}")


def request_generated_sdf(service: str, environment: dict[str, str], attempts: int = 4) -> str:
    """Request generated SDF, tolerating a briefly ready-but-empty service."""
    if attempts < 1:
        raise ValueError("attempts must be positive")
    command = ["gz", "service", "-s", service,
               "--reqtype", "gz.msgs.SdfGeneratorConfig", "--reptype", "gz.msgs.StringMsg",
               "--timeout", "20000", "--req",
               "global_entity_gen_config { expand_include_tags { data: true } }"]
    last_stdout = ""
    last_stderr = ""
    for attempt in range(1, attempts + 1):
        completed = subprocess.run(command, env=environment, text=True, capture_output=True,
                                   timeout=25.0, check=False)
        last_stdout, last_stderr = completed.stdout, completed.stderr
        if completed.returncode == 0:
            for reply in (last_stdout, last_stderr):
                try:
                    return parse_string_message(reply)
                except (ValueError, SyntaxError):
                    pass
        if attempt < attempts:
            time.sleep(.25)
    raise RuntimeError(
        f"Gazebo service {service} returned no valid StringMsg data after {attempts} attempts; "
        f"returncode={completed.returncode}; last stdout={last_stdout[:500]!r}; "
        f"last stderr={last_stderr[:500]!r}"
    )


def smoke_scene(manifest_path: Path, resource_path: Path, partition: str,
                startup_timeout_s: float = 20.0) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    offline = verify_materialization(manifest)
    if offline["status"] != "PASS_SYNTHETIC":
        raise RuntimeError(f"offline verification failed: {offline['issues']}")
    world_name = manifest["preserved_interface_signature"]["world_name"]
    robot_name = manifest["preserved_interface_signature"]["robot_entity_name"]
    goal_name = manifest["preserved_interface_signature"]["goal_entity_name"]
    object_ids = [item["object_id"] for item in manifest["obstacles"]]
    if not object_ids or len(object_ids) != len(set(object_ids)):
        raise RuntimeError("smoke-scene requires one or more unique logical obstacle IDs")
    environment = os.environ.copy()
    environment["GZ_PARTITION"] = partition
    environment["GZ_SIM_RESOURCE_PATH"] = str(resource_path.resolve())
    server_log_path = manifest_path.parent / "gazebo_smoke_server.log"
    server_log = server_log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(["gz", "sim", "-s", "-r", "-v", "3", manifest["generated_world_path"]],
                               env=environment, text=True, stdout=server_log,
                               stderr=subprocess.STDOUT, start_new_session=True)
    control = f"/world/{world_name}/control"
    generate_world_sdf = f"/world/{world_name}/generate_world_sdf"
    try:
        deadline = time.monotonic() + startup_timeout_s
        while time.monotonic() < deadline:
            services = _run(["gz", "service", "-l"], environment, 5.0)
            available = set(services.splitlines())
            if {control, generate_world_sdf}.issubset(available):
                break
            if process.poll() is not None:
                raise RuntimeError("Gazebo exited before world control became available")
            time.sleep(.2)
        else:
            raise TimeoutError(
                f"Gazebo services did not both appear: {control}, {generate_world_sdf}"
            )

        pose_topic = f"/world/{world_name}/pose/info"
        initial_text = _run(["gz", "topic", "-e", "-t", pose_topic, "-n", "1"], environment, 40.0)
        initial = {object_id: parse_named_pose(initial_text, object_id) for object_id in object_ids}
        interface_initial = {name: parse_named_pose(initial_text, name) for name in (robot_name, goal_name)}
        generated_sdf = request_generated_sdf(generate_world_sdf, environment)
        model_names = live_model_names(generated_sdf)
        queried_obstacles = [{
            "object_id": item["object_id"],
            "pose": item["model_pose"],
            "initial_live_position": initial[item["object_id"]]["position"],
            "initial_live_orientation_zw": initial[item["object_id"]]["orientation_xyzw"][2:],
            "components_from_live_generated_world_sdf": live_components(generated_sdf, item["object_id"]),
        } for item in manifest["obstacles"]]
        reset_checks = []
        for sequence in (1, 2):
            reply = _run(["gz", "service", "-s", control, "--reqtype", "gz.msgs.WorldControl",
                          "--reptype", "gz.msgs.Boolean", "--timeout", "5000",
                          "--req", "reset: {all: true}"], environment, 10.0)
            if "data: true" not in reply:
                raise RuntimeError(f"reset {sequence} did not return true")
            pose_text = _run(["gz", "topic", "-e", "-t", pose_topic, "-n", "1"],
                             environment, 40.0)
            poses_after = {}
            for object_id in object_ids:
                pose = parse_named_pose(pose_text, object_id)
                poses_after[object_id] = {"position": pose["position"],
                                          "orientation_zw": pose["orientation_xyzw"][2:]}
            interface_after = {}
            for name in (robot_name, goal_name):
                pose = parse_named_pose(pose_text, name)
                interface_after[name] = {"position": pose["position"],
                                         "orientation_zw": pose["orientation_xyzw"][2:]}
            reset_checks.append({"sequence": sequence, "request": "reset: {all: true}",
                                 "service_reply": True,
                                 "obstacle_poses_after": poses_after,
                                 "interface_poses_after": interface_after})
        evidence = {
            "schema_version": "scenario-gazebo-smoke-evidence-2.0",
            "scenario_instance_id": manifest["scenario_instance_id"],
            "configuration_hash": manifest["configuration_hash"],
            "generated_world_sha256": manifest["generated_world_sha256"],
            "gazebo_version": _run(["gz", "sim", "--versions"], environment, 5.0).strip(),
            "execution_mode": EXECUTION_MODE, "partition": partition, "world_name": world_name,
            "live_model_names": model_names,
            "unexpected_placeholder_obstacles": [name for name in model_names if name.startswith("obstacle_")],
            "queried_interface_poses": {
                name: {"position": pose["position"], "orientation_zw": pose["orientation_xyzw"][2:]}
                for name, pose in interface_initial.items()
            },
            "queried_obstacles": queried_obstacles,
            "reset_checks": reset_checks, "reset_result": "PASS_REAL", "status": "PASS_REAL",
        }
        verified = verify_gazebo_evidence(manifest, evidence)
        if verified["status"] != "PASS_REAL":
            raise RuntimeError(f"live evidence verification failed: {verified['issues']}")
        evidence_path = manifest_path.parent / "gazebo_smoke_evidence.json"
        evidence_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        manifest["gazebo_evidence_path"] = str(evidence_path.resolve())
        manifest["status"] = "GAZEBO_CERTIFIED"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        refresh_materialization_index(manifest_path.parent.parent)
        return evidence
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5.0)
        server_log.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one isolated S4-B Gazebo smoke scene")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--resource-path", type=Path, required=True)
    parser.add_argument("--partition", required=True)
    args = parser.parse_args()
    print(json.dumps(smoke_scene(args.manifest, args.resource_path, args.partition), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
