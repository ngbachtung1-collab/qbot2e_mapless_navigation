#!/usr/bin/env python3
"""Offline S4-B candidate-to-SDF materialization and independent verification.

This module never starts Gazebo and never upgrades a candidate to live-verified.
Generated files are isolated beneath ``generated/<scenario_instance_id>/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from math import cos, isclose, pi, sin
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from typing import Any


SAFE_SCENARIO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
CONTACT_SYSTEM_NAME = "gz::sim::systems::Contact"
SENSORS_SYSTEM_NAME = "gz::sim::systems::Sensors"
USER_COMMANDS_SYSTEM_NAME = "gz::sim::systems::UserCommands"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _numbers(values: list[float]) -> str:
    return " ".join(f"{float(value):.12g}" for value in values)


def _box(parent: ET.Element, kind: str, name: str, size: list[float], pose: list[float]) -> None:
    element = ET.SubElement(parent, kind, {"name": name})
    ET.SubElement(element, "pose").text = _numbers(pose)
    geometry = ET.SubElement(element, "geometry")
    box = ET.SubElement(geometry, "box")
    ET.SubElement(box, "size").text = _numbers(size)
    if kind == "visual":
        material = ET.SubElement(element, "material")
        ET.SubElement(material, "ambient").text = "0.65 0.25 0.18 1"
        ET.SubElement(material, "diffuse").text = "0.78 0.32 0.22 1"


def _component_specs(obstacle: dict[str, Any]) -> list[dict[str, Any]]:
    dimensions = obstacle.get("dimensions_m")
    if dimensions:
        length, width, height = [float(value) for value in dimensions]
        return [{"name": "body", "size": [length, width, height],
                 "pose": [0.0, 0.0, height / 2.0, 0.0, 0.0, 0.0]}]
    result = []
    for index, component in enumerate(obstacle.get("components", [])):
        local = [float(value) for value in component["local_pose"]]
        yaw_deg = float(component.get("local_yaw_deg", local[5]))
        result.append({"name": f"component_{index + 1}",
                       "size": [float(value) for value in component["size_xyz"]],
                       "pose": [local[0], local[1], local[2], local[3] * pi / 180.0,
                                local[4] * pi / 180.0, yaw_deg * pi / 180.0]})
    if not result:
        raise ValueError(f"obstacle {obstacle.get('object_id')} has no physical geometry")
    return result


def materialize_candidate(record: dict[str, Any], base_world: Path, generated_root: Path) -> dict[str, Any]:
    scenario_id = record.get("scenario_instance_id")
    if not isinstance(scenario_id, str) or SAFE_SCENARIO_ID.fullmatch(scenario_id) is None:
        raise ValueError("scenario_instance_id must be a safe path component")
    if not base_world.is_file():
        raise FileNotFoundError(base_world)
    tree = ET.parse(base_world)
    world = tree.getroot().find("world")
    if world is None:
        raise ValueError("base SDF has no world")
    plugin_names = [plugin.get("name") for plugin in world.findall("plugin")]
    if CONTACT_SYSTEM_NAME not in plugin_names:
        raise ValueError("base world lacks required Gazebo Contact system")
    if SENSORS_SYSTEM_NAME not in plugin_names:
        raise ValueError("base world lacks required Gazebo Sensors system")
    if USER_COMMANDS_SYSTEM_NAME not in plugin_names:
        raise ValueError("base world lacks required Gazebo UserCommands system")
    required_plugins = (USER_COMMANDS_SYSTEM_NAME, CONTACT_SYSTEM_NAME, SENSORS_SYSTEM_NAME)
    required_order = [plugin_names.index(name) for name in required_plugins]
    if required_order != sorted(required_order):
        raise ValueError("Gazebo systems must be ordered UserCommands before Contact before Sensors")
    interface_signature = {
        "world_name": world.get("name"),
        "plugin_names": plugin_names,
        "robot_entity_name": "qbot2e",
        "goal_entity_name": "goal_marker",
    }

    # Remove only the known production placeholder obstacles. All plugins,
    # boundaries, sensors, markers and the QBot include remain unchanged.
    for include in list(world.findall("include")):
        name = include.findtext("name", "")
        if name.startswith("obstacle_"):
            world.remove(include)

    robot = next((item for item in world.findall("include") if item.findtext("name") == "qbot2e"), None)
    goal_marker = next((item for item in world.findall("model") if item.get("name") == "goal_marker"), None)
    if robot is None or goal_marker is None:
        raise ValueError("base world lacks qbot2e or goal_marker interface")
    start, goal = record["start"], record["goal"]
    robot.find("pose").text = _numbers([start["x"], start["y"], .01, 0, 0, start.get("yaw", 0)])
    goal_marker.find("pose").text = _numbers([goal["x"], goal["y"], .045, 0, 0, 0])

    manifest_obstacles = []
    for obstacle in record["obstacles"]:
        object_id = str(obstacle["object_id"])
        model = ET.SubElement(world, "model", {"name": object_id})
        ET.SubElement(model, "static").text = "true"
        pose = obstacle["pose"]
        ET.SubElement(model, "pose").text = _numbers([pose["x_m"], pose["y_m"], 0, 0, 0, pose["yaw_rad"]])
        link = ET.SubElement(model, "link", {"name": "geometry"})
        components = _component_specs(obstacle)
        for component in components:
            _box(link, "collision", f"{component['name']}_collision", component["size"], component["pose"])
            _box(link, "visual", f"{component['name']}_visual", component["size"], component["pose"])
        manifest_obstacles.append({"object_id": object_id, "model_pose": [float(pose["x_m"]), float(pose["y_m"]), 0.0, 0.0, 0.0, float(pose["yaw_rad"])],
                                   "components": components})

    ET.indent(tree, space="  ")
    world_bytes = ET.tostring(tree.getroot(), encoding="utf-8", xml_declaration=True)
    world_hash = hashlib.sha256(world_bytes).hexdigest()
    destination = generated_root / scenario_id
    manifest_path = destination / "materialization_manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("status") == "GAZEBO_CERTIFIED":
            unchanged = (
                existing.get("scenario_instance_id") == scenario_id
                and existing.get("configuration_hash") == record["configuration_hash"]
                and existing.get("base_world_sha256") == _sha256(base_world)
                and existing.get("generated_world_sha256") == world_hash
            )
            if not unchanged:
                raise RuntimeError(
                    "refusing to overwrite GAZEBO_CERTIFIED materialization with changed bytes"
                )
            return existing

    destination.mkdir(parents=True, exist_ok=True)
    sdf_path = destination / "world.sdf"
    sdf_path.write_bytes(world_bytes)
    manifest = {
        "schema_version": "scenario-materialization-1.0",
        "scenario_instance_id": scenario_id,
        "configuration_hash": record["configuration_hash"],
        "base_world_path": str(base_world.resolve()),
        "base_world_sha256": _sha256(base_world),
        "generated_world_path": str(sdf_path.resolve()),
        "generated_world_sha256": world_hash,
        "preserved_interface_signature": interface_signature,
        "obstacles": manifest_obstacles,
        "status": "OFFLINE_MATERIALIZED_NOT_GAZEBO_VERIFIED",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_materialization(manifest: dict[str, Any], tolerance: float = 1e-9) -> dict[str, Any]:
    sdf_path = Path(manifest["generated_world_path"])
    if _sha256(sdf_path) != manifest["generated_world_sha256"]:
        return {"status": "OFFLINE_VERIFICATION_FAIL", "issues": ["SDF_HASH_MISMATCH"]}
    world = ET.parse(sdf_path).getroot().find("world")
    issues: list[str] = []
    signature = manifest["preserved_interface_signature"]
    actual_signature = {
        "world_name": world.get("name"),
        "plugin_names": [plugin.get("name") for plugin in world.findall("plugin")],
        "robot_entity_name": "qbot2e" if any(item.findtext("name") == "qbot2e" for item in world.findall("include")) else None,
        "goal_entity_name": "goal_marker" if any(item.get("name") == "goal_marker" for item in world.findall("model")) else None,
    }
    if actual_signature != signature:
        issues.append("DEPLOYMENT_INTERFACE_MISMATCH")
    if any(item.findtext("name", "").startswith("obstacle_") for item in world.findall("include")):
        issues.append("PLACEHOLDER_OBSTACLE_RETAINED")
    models = {model.get("name"): model for model in world.findall("model")}
    for expected in manifest["obstacles"]:
        model = models.get(expected["object_id"])
        if model is None:
            issues.append(f"MISSING_MODEL:{expected['object_id']}")
            continue
        actual_pose = [float(value) for value in model.findtext("pose").split()]
        if len(actual_pose) != 6 or any(abs(a - b) > tolerance for a, b in zip(actual_pose, expected["model_pose"])):
            issues.append(f"MODEL_POSE_MISMATCH:{expected['object_id']}")
        collisions = model.find("link").findall("collision")
        if len(collisions) != len(expected["components"]):
            issues.append(f"COMPONENT_COUNT_MISMATCH:{expected['object_id']}")
            continue
        for collision, component in zip(collisions, expected["components"]):
            size = [float(value) for value in collision.findtext("geometry/box/size").split()]
            pose = [float(value) for value in collision.findtext("pose").split()]
            if any(abs(a - b) > tolerance for a, b in zip(size, component["size"])):
                issues.append(f"COMPONENT_SIZE_MISMATCH:{expected['object_id']}:{component['name']}")
            if any(abs(a - b) > tolerance for a, b in zip(pose, component["pose"])):
                issues.append(f"COMPONENT_POSE_MISMATCH:{expected['object_id']}:{component['name']}")
    return {"status": "PASS_SYNTHETIC" if not issues else "OFFLINE_VERIFICATION_FAIL", "issues": issues,
            "gazebo_verified": False, "scenario_instance_id": manifest["scenario_instance_id"]}


def verify_gazebo_evidence(manifest: dict[str, Any], evidence: dict[str, Any],
                           tolerance: float = 1e-8) -> dict[str, Any]:
    """Validate a live S4-B certificate without starting or trusting Gazebo.

    This is deliberately stricter than :func:`verify_materialization`: live
    certification must bind the immutable scenario and generated-world hashes,
    prove an isolated non-collection run, and contain two successful resets to
    each declared obstacle pose. Quaternion sign is irrelevant because ``q``
    and ``-q`` encode the same rotation.
    """
    issues: list[str] = []
    if evidence.get("scenario_instance_id") != manifest.get("scenario_instance_id"):
        issues.append("SCENARIO_ID_MISMATCH")
    if evidence.get("configuration_hash") != manifest.get("configuration_hash"):
        issues.append("CONFIGURATION_HASH_MISMATCH")
    if evidence.get("generated_world_sha256") != manifest.get("generated_world_sha256"):
        issues.append("GENERATED_WORLD_HASH_MISMATCH")
    generated_path = Path(str(manifest.get("generated_world_path", "")))
    generated_world_valid = (generated_path.is_file()
                             and _sha256(generated_path) == manifest.get("generated_world_sha256"))
    if not generated_world_valid:
        issues.append("GENERATED_WORLD_FILE_HASH_MISMATCH")
    if evidence.get("execution_mode") != "ISOLATED_HEADLESS_NO_TRAINING_NO_INFERENCE_NO_COLLECTION":
        issues.append("UNSAFE_OR_AMBIGUOUS_EXECUTION_MODE")
    if evidence.get("status") != "PASS_REAL" or evidence.get("reset_result") != "PASS_REAL":
        issues.append("LIVE_STATUS_NOT_PASS_REAL")

    declared = {item["object_id"]: item for item in manifest.get("obstacles", [])}
    live_names = evidence.get("live_model_names", evidence.get("expected_model_names", []))
    required_names = set(declared) | {
        manifest.get("preserved_interface_signature", {}).get("robot_entity_name"),
        manifest.get("preserved_interface_signature", {}).get("goal_entity_name"),
    }
    required_names.discard(None)
    if not isinstance(live_names, list) or not required_names.issubset(set(live_names)):
        issues.append("REQUIRED_LIVE_MODEL_MISSING")
    placeholders = evidence.get("unexpected_placeholder_obstacles")
    if placeholders is None:
        placeholders = [name for name in live_names if isinstance(name, str) and name.startswith("obstacle_")]
    if placeholders:
        issues.append("PLACEHOLDER_OBSTACLE_PRESENT")

    if evidence.get("schema_version") == "scenario-gazebo-smoke-evidence-2.0" and generated_world_valid:
        world = ET.parse(generated_path).getroot().find("world")
        robot_name = manifest["preserved_interface_signature"]["robot_entity_name"]
        goal_name = manifest["preserved_interface_signature"]["goal_entity_name"]
        robot = next((item for item in world.findall("include") if item.findtext("name") == robot_name), None)
        goal = next((item for item in world.findall("model") if item.get("name") == goal_name), None)
        if robot is None or goal is None:
            issues.append("INTERFACE_EXPECTATION_MISSING_FROM_WORLD")
            interface_expected = {}
        else:
            interface_expected = {
                robot_name: [float(value) for value in robot.findtext("pose").split()],
                goal_name: [float(value) for value in goal.findtext("pose").split()],
            }
        interface_initial = evidence.get("queried_interface_poses", {})
        if set(interface_initial) != set(interface_expected):
            issues.append("INITIAL_INTERFACE_SET_MISMATCH")
        else:
            for name, expected_pose in interface_expected.items():
                _compare_live_pose(
                    interface_initial[name], expected_pose, tolerance,
                    f"INITIAL_INTERFACE:{name}", issues,
                    position_axes=(0, 1) if name == robot_name else (0, 1, 2),
                )
    else:
        interface_expected = {}
    queried_items = evidence.get("queried_obstacles")
    legacy_single_obstacle = queried_items is None
    if legacy_single_obstacle:
        legacy = evidence.get("queried_obstacle")
        queried_items = [legacy] if isinstance(legacy, dict) else []
    queried = {item.get("object_id"): item for item in queried_items if isinstance(item, dict)}
    if set(queried) != set(declared) or None in queried:
        issues.append("QUERIED_OBSTACLE_SET_MISMATCH")
    for object_id, expected in declared.items():
        live = queried.get(object_id)
        if live is None:
            continue
        if legacy_single_obstacle:
            legacy_pose = live.get("pose", [])
            initial_position = legacy_pose[:3] if len(legacy_pose) == 6 else []
            initial_zw = ([sin(float(legacy_pose[5]) / 2.0), cos(float(legacy_pose[5]) / 2.0)]
                          if len(legacy_pose) == 6 else [])
        else:
            initial_position = live.get("initial_live_position", [])
            initial_zw = live.get("initial_live_orientation_zw", [])
        expected_position = expected["model_pose"][:3]
        expected_yaw = expected["model_pose"][5]
        expected_zw = [sin(expected_yaw / 2.0), cos(expected_yaw / 2.0)]
        if len(initial_position) != 3 or any(
            not isclose(float(a), float(b), abs_tol=tolerance)
            for a, b in zip(initial_position, expected_position)
        ):
            issues.append(f"INITIAL_POSITION_MISMATCH:{object_id}")
        initial_same = len(initial_zw) == 2 and all(
            isclose(float(a), float(b), abs_tol=tolerance) for a, b in zip(initial_zw, expected_zw)
        )
        initial_negated = len(initial_zw) == 2 and all(
            isclose(float(a), -float(b), abs_tol=tolerance) for a, b in zip(initial_zw, expected_zw)
        )
        if not (initial_same or initial_negated):
            issues.append(f"INITIAL_ORIENTATION_MISMATCH:{object_id}")
        live_components = live.get("components_from_live_generated_world_sdf", [])
        expected_components = expected.get("components", [])
        components_match = len(live_components) == len(expected_components)
        if components_match:
            for live, declared_component in zip(live_components, expected_components):
                if live.get("name") != declared_component.get("name"):
                    components_match = False
                    break
                for field in ("pose", "size"):
                    actual_values = live.get(field, [])
                    expected_values = declared_component.get(field, [])
                    if len(actual_values) != len(expected_values) or any(
                        not isclose(float(a), float(b), abs_tol=tolerance)
                        for a, b in zip(actual_values, expected_values)
                    ):
                        components_match = False
                        break
                if not components_match:
                    break
        if not components_match:
            issues.append(f"LIVE_COMPONENT_GEOMETRY_MISMATCH:{object_id}")

    resets = evidence.get("reset_checks", [])
    if len(resets) != 2:
        issues.append("EXACTLY_TWO_RESETS_REQUIRED")
    for index, reset in enumerate(resets, start=1):
        if reset.get("sequence") != index or reset.get("service_reply") is not True:
            issues.append(f"RESET_{index}_NOT_CONFIRMED")
            continue
        poses_after = reset.get("obstacle_poses_after")
        if poses_after is None and len(declared) == 1:
            only_id = next(iter(declared))
            poses_after = {only_id: {
                "position": reset.get("obstacle_position_after", []),
                "orientation_zw": reset.get("obstacle_orientation_zw_after", []),
            }}
        if not isinstance(poses_after, dict) or set(poses_after) != set(declared):
            issues.append(f"RESET_{index}_OBSTACLE_SET_MISMATCH")
            continue
        for object_id, expected in declared.items():
            actual = poses_after[object_id]
            position = actual.get("position", [])
            actual_zw = actual.get("orientation_zw", [])
            expected_position = expected["model_pose"][:3]
            expected_yaw = expected["model_pose"][5]
            expected_zw = [sin(expected_yaw / 2.0), cos(expected_yaw / 2.0)]
            if len(position) != 3 or any(not isclose(float(a), float(b), abs_tol=tolerance)
                                         for a, b in zip(position, expected_position)):
                issues.append(f"RESET_{index}_POSITION_MISMATCH:{object_id}")
            same = len(actual_zw) == 2 and all(isclose(float(a), float(b), abs_tol=tolerance)
                                                for a, b in zip(actual_zw, expected_zw))
            negated = len(actual_zw) == 2 and all(isclose(float(a), -float(b), abs_tol=tolerance)
                                                   for a, b in zip(actual_zw, expected_zw))
            if not (same or negated):
                issues.append(f"RESET_{index}_ORIENTATION_MISMATCH:{object_id}")
        if interface_expected:
            interface_after = reset.get("interface_poses_after", {})
            if set(interface_after) != set(interface_expected):
                issues.append(f"RESET_{index}_INTERFACE_SET_MISMATCH")
            else:
                for name, expected_pose in interface_expected.items():
                    _compare_live_pose(
                        interface_after[name], expected_pose, tolerance,
                        f"RESET_{index}_INTERFACE:{name}", issues,
                        position_axes=(0, 1) if name == robot_name else (0, 1, 2),
                    )
    return {
        "status": "PASS_REAL" if not issues else "LIVE_VERIFICATION_FAIL",
        "issues": issues,
        "gazebo_verified": not issues,
        "scenario_instance_id": manifest.get("scenario_instance_id"),
    }


def _compare_live_pose(actual: dict[str, Any], expected_pose: list[float], tolerance: float,
                       prefix: str, issues: list[str],
                       position_axes: tuple[int, ...] = (0, 1, 2)) -> None:
    position = actual.get("position", [])
    orientation_zw = actual.get("orientation_zw", [])
    expected_position = expected_pose[:3]
    expected_zw = [sin(float(expected_pose[5]) / 2.0), cos(float(expected_pose[5]) / 2.0)]
    if len(position) != 3 or any(
        not isclose(float(position[axis]), float(expected_position[axis]), abs_tol=tolerance)
        for axis in position_axes
    ):
        issues.append(f"{prefix}_POSITION_MISMATCH")
    same = len(orientation_zw) == 2 and all(isclose(float(a), float(b), abs_tol=tolerance)
                                             for a, b in zip(orientation_zw, expected_zw))
    negated = len(orientation_zw) == 2 and all(isclose(float(a), -float(b), abs_tol=tolerance)
                                                for a, b in zip(orientation_zw, expected_zw))
    if not (same or negated):
        issues.append(f"{prefix}_ORIENTATION_MISMATCH")


def read_candidate(catalog_path: Path, scenario_instance_id: str) -> dict[str, Any]:
    """Select exactly one immutable candidate without silently taking a fallback."""
    if SAFE_SCENARIO_ID.fullmatch(scenario_instance_id) is None:
        raise ValueError("scenario_instance_id must be a safe path component")
    matches = []
    with catalog_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid candidate JSON at line {line_number}") from error
            if record.get("scenario_instance_id") == scenario_instance_id:
                matches.append(record)
    if len(matches) != 1:
        raise ValueError(f"expected exactly one candidate {scenario_instance_id!r}, found {len(matches)}")
    return matches[0]


def refresh_materialization_index(generated_root: Path) -> dict[str, Any]:
    """Refresh mutable certification states from immutable per-scene manifests.

    Configuration and generated-world hashes must still agree with the index;
    certification is never allowed to hide a changed materialization.
    """
    index_path = generated_root / "materialization_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    for entry in index.get("entries", []):
        manifest_path = Path(entry["manifest_path"])
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for field in ("scenario_instance_id", "configuration_hash", "generated_world_sha256"):
            if manifest.get(field) != entry.get(field):
                raise RuntimeError(f"materialization index mismatch for {entry.get('scenario_instance_id')}: {field}")
        entry["status"] = manifest["status"]
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    if len(index.get("entries", [])) != index.get("scenario_count"):
        raise RuntimeError("materialization index scenario count mismatch")
    index["status_counts"] = dict(sorted(counts.items()))
    temporary_path = index_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary_path.replace(index_path)
    return index


def materialize_catalog(catalog_path: Path, base_world: Path,
                        generated_root: Path) -> dict[str, Any]:
    """Materialize every unique candidate without starting Gazebo.

    Existing live-certified assets are preserved by ``materialize_candidate``.
    The batch summary distinguishes offline assets from retained certificates.
    """
    records = [json.loads(line) for line in catalog_path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    identifiers = [record.get("scenario_instance_id") for record in records]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("duplicate scenario_instance_id in candidate catalog")
    manifests = [materialize_candidate(record, base_world, generated_root) for record in records]
    status_counts: dict[str, int] = {}
    for manifest in manifests:
        status = str(manifest["status"])
        status_counts[status] = status_counts.get(status, 0) + 1
    index = {
        "schema_version": "scenario-materialization-index-1.0",
        "source_catalog_path": str(catalog_path.resolve()),
        "source_catalog_sha256": _sha256(catalog_path),
        "base_world_path": str(base_world.resolve()),
        "base_world_sha256": _sha256(base_world),
        "scenario_count": len(manifests),
        "status_counts": dict(sorted(status_counts.items())),
        "entries": [{
            "scenario_instance_id": manifest["scenario_instance_id"],
            "configuration_hash": manifest["configuration_hash"],
            "generated_world_sha256": manifest["generated_world_sha256"],
            "status": manifest["status"],
            "manifest_path": str((generated_root / manifest["scenario_instance_id"] /
                                  "materialization_manifest.json").resolve()),
        } for manifest in manifests],
        "gazebo_started": False,
    }
    index_path = generated_root / "materialization_index.json"
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    index["index_path"] = str(index_path.resolve())
    index["index_sha256"] = _sha256(index_path)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline scenario SDF materialization; never starts Gazebo")
    subparsers = parser.add_subparsers(dest="command", required=True)
    materialize = subparsers.add_parser("materialize")
    materialize.add_argument("--catalog", type=Path, required=True)
    materialize.add_argument("--scenario-id", required=True)
    materialize.add_argument("--base-world", type=Path, required=True)
    materialize.add_argument("--generated-root", type=Path, required=True)
    materialize_all = subparsers.add_parser("materialize-all")
    materialize_all.add_argument("--catalog", type=Path, required=True)
    materialize_all.add_argument("--base-world", type=Path, required=True)
    materialize_all.add_argument("--generated-root", type=Path, required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--manifest", type=Path, required=True)
    verify_live = subparsers.add_parser("verify-live")
    verify_live.add_argument("--manifest", type=Path, required=True)
    verify_live.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "materialize":
        record = read_candidate(args.catalog, args.scenario_id)
        result = materialize_candidate(record, args.base_world, args.generated_root)
    elif args.command == "materialize-all":
        result = materialize_catalog(args.catalog, args.base_world, args.generated_root)
    elif args.command == "verify":
        result = verify_materialization(json.loads(args.manifest.read_text(encoding="utf-8")))
    else:
        result = verify_gazebo_evidence(
            json.loads(args.manifest.read_text(encoding="utf-8")),
            json.loads(args.evidence.read_text(encoding="utf-8")),
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
