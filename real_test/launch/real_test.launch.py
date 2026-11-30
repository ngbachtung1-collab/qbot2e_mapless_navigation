#!/usr/bin/env python3
"""Launch one frozen real-test scenario through the production evaluator."""

from __future__ import annotations

import math
import sys
from pathlib import Path
import tempfile
import time
import xml.etree.ElementTree as ET

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, IncludeLaunchDescription, LogInfo, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable, TimerAction
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


SOURCE_REAL_TEST = Path(__file__).resolve().parents[1]
REAL_TEST_ROOT = SOURCE_REAL_TEST if (SOURCE_REAL_TEST / "parameter.yaml").is_file() else Path(__file__).resolve().parents[1] / "real_test"
PARAMETER_FILE = REAL_TEST_ROOT / "parameter.yaml"
SCENARIO_FILE = REAL_TEST_ROOT / "scenarios" / "scenarios.yaml"
OBSTACLE_LIBRARY_FILE = REAL_TEST_ROOT / "obstacle_library.yaml"
INTERFACE_BINDINGS_FILE = REAL_TEST_ROOT / "interface_bindings.yaml"
VALID_MODES = {"inspect", "run"}

sys.path.insert(0, str(REAL_TEST_ROOT / "tools"))
from validate_scenarios import validate_input_contract, validate_record_clearances
from runtime_isolation import RuntimeIsolation
from run_capture import capture_result, record_official_result


def _server_stopped(event, context):
    if event.returncode != 0:
        raise RuntimeError(f"Gazebo stop request failed (exit {event.returncode})")
    return [TimerAction(period=2.0, actions=[EmitEvent(event=Shutdown(
        reason="One production episode captured"))])]


def _wait_for_result(context, *, runtime_dir, instance, scenario, run_id, deadline):
    if capture_result(runtime_dir / "metrics" / "evaluation_metrics.csv",
                      runtime_dir / "result.csv", instance, scenario):
        bindings = _load_yaml(INTERFACE_BINDINGS_FILE)
        record_official_result(
            result_path=runtime_dir / "result.csv",
            metrics_directory=runtime_dir / "metrics",
            official_path=REAL_TEST_ROOT / "results" / "trial_results.csv",
            scenarios_path=SCENARIO_FILE,
            manifest_path=REAL_TEST_ROOT / "evaluation_manifest.yaml",
            checkpoint_path=Path(bindings["inference"]["checkpoint_file"]).expanduser(),
            run_id=run_id,
        )
        stop_server = ExecuteProcess(cmd=["gz", "service", "-s", "/server_control",
            "--reqtype", "gz.msgs.ServerControl", "--reptype", "gz.msgs.Boolean",
            "--timeout", "5000", "--req", "stop: true"], output="screen")
        return [LogInfo(msg=f"[real_test][result] {runtime_dir / 'result.csv'}"),
                RegisterEventHandler(OnProcessExit(target_action=stop_server,
                    on_exit=_server_stopped)),
                stop_server]
    if time.monotonic() >= deadline:
        raise RuntimeError("No production result within 300 seconds; no result fabricated")
    return [TimerAction(period=0.25, actions=[OpaqueFunction(
        function=_wait_for_result, kwargs=dict(runtime_dir=runtime_dir,
        instance=instance, scenario=scenario, run_id=run_id, deadline=deadline))])]


def _load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def resolve_selection(instance: str, scenario_id: str, mode: str) -> tuple[Path, dict, float]:
    """Return one copied world and the exact, unique frozen ScenarioRecord."""
    parameters = _load_yaml(PARAMETER_FILE)
    instances = parameters.get("instances", {})
    if instance not in instances:
        raise ValueError(
            f"invalid instance {instance!r}; expected one of {', '.join(sorted(instances))}"
        )
    if mode not in VALID_MODES:
        raise ValueError(f"invalid mode {mode!r}; expected inspect or run")

    manifest = _load_yaml(SCENARIO_FILE)
    matches = [
        item for item in manifest.get("scenarios", [])
        if item.get("scenario_id") == scenario_id
    ]
    if len(matches) != 1:
        state = "undefined" if not matches else "duplicated"
        raise ValueError(f"{state} scenario {scenario_id!r} in {SCENARIO_FILE}")

    selected = instances[instance]
    world = (REAL_TEST_ROOT / str(selected["world_file"])).resolve()
    if not world.is_file():
        raise FileNotFoundError(f"selected world does not exist: {world}")
    return world, matches[0], 0.5 * float(selected["width_m"])


def _footprint(definition: dict) -> list[dict]:
    if definition["primitive"] == "box":
        size = definition["size_xyz"]
        return [{"x": 0.0, "y": 0.0, "yaw": 0.0, "size_x": size[0], "size_y": size[1]}]
    result = []
    for member in definition["members"]:
        pose = member["local_pose"]
        yaw_degrees = float(pose[5]) + float(member.get("local_yaw_deg", 0.0))
        result.append(
            {
                "x": float(pose[0]),
                "y": float(pose[1]),
                "yaw": math.radians(yaw_degrees),
                "size_x": float(member["size_xyz"][0]),
                "size_y": float(member["size_xyz"][1]),
            }
        )
    return result


def _append_box(model: ET.Element, name: str, size: list[float], pose: list[float]) -> None:
    link = ET.SubElement(model, "link", {"name": name})
    ET.SubElement(link, "pose").text = " ".join(f"{value:.12g}" for value in pose)
    for tag in ("collision", "visual"):
        shape = ET.SubElement(link, tag, {"name": f"{name}_{tag}"})
        geometry = ET.SubElement(shape, "geometry")
        box = ET.SubElement(geometry, "box")
        ET.SubElement(box, "size").text = " ".join(str(float(value)) for value in size)
        if tag == "visual":
            material = ET.SubElement(shape, "material")
            ET.SubElement(material, "ambient").text = "0.75 0.35 0.15 1"
            ET.SubElement(material, "diffuse").text = "0.85 0.40 0.18 1"


def _obstacle_model(name: str, record: dict, definition: dict) -> ET.Element:
    model = ET.Element("model", {"name": name})
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = (
        f"{float(record['x']):.12g} {float(record['y']):.12g} 0.25 0 0 "
        f"{float(record['yaw']):.12g}"
    )
    if definition["primitive"] == "box":
        _append_box(model, "body", definition["size_xyz"], [0.0] * 6)
    else:
        for index, member in enumerate(definition["members"], start=1):
            pose = [float(value) for value in member["local_pose"]]
            pose[2] -= 0.25
            pose[3] = math.radians(pose[3])
            pose[4] = math.radians(pose[4])
            pose[5] = math.radians(pose[5] + float(member.get("local_yaw_deg", 0.0)))
            _append_box(model, f"member_{index}", member["size_xyz"], pose)
    return model


def _write_runtime_files(source_world: Path, scenario: dict, output_dir: Path) -> tuple[Path, Path]:
    # Reject stale, edited, or tightly packed frozen records before launching.
    validate_input_contract(scenario, PARAMETER_FILE, INTERFACE_BINDINGS_FILE)
    validate_record_clearances(scenario, PARAMETER_FILE, OBSTACLE_LIBRARY_FILE)
    library = _load_yaml(OBSTACLE_LIBRARY_FILE)["obstacles"]
    tree = ET.parse(source_world)
    world = tree.getroot().find("world")
    if world is None:
        raise ValueError(f"selected file has no SDF world: {source_world}")

    for child in list(world):
        name = child.findtext("name") if child.tag == "include" else child.get("name")
        if name in {"obstacle_1", "obstacle_2", "obstacle_3"}:
            world.remove(child)
        elif name == "qbot2e":
            start = scenario["start"]
            child.find("pose").text = f"{start['x']} {start['y']} 0.01 0 0 {start['yaw']}"
        elif name == "goal_marker":
            goal = scenario["goal"]
            child.find("pose").text = f"{goal['x']} {goal['y']} 0.045 0 0 0"

    production_obstacles = []
    for index, obstacle in enumerate(scenario["obstacles"], start=1):
        library_key = str(obstacle["library_key"])
        if library_key not in library:
            raise ValueError(f"undefined obstacle library key {library_key!r}")
        definition = library[library_key]
        name = f"obstacle_{index}"
        world.append(_obstacle_model(name, obstacle, definition))
        production_obstacles.append(
            {
                "name": name,
                "x": float(obstacle["x"]),
                "y": float(obstacle["y"]),
                "yaw": float(obstacle["yaw"]),
                "footprint": _footprint(definition),
            }
        )

    selected_world = output_dir / f"{scenario['scenario_id']}.world"
    tree.write(selected_world, encoding="utf-8", xml_declaration=True)
    selected_scenario = output_dir / f"{scenario['scenario_id']}.yaml"
    adapter = {
        "evaluation_cases": [
            {
                "id": scenario["scenario_id"],
                "category": "real_test",
                "start": [
                    float(scenario["start"]["x"]),
                    float(scenario["start"]["y"]),
                    float(scenario["start"]["yaw"]),
                ],
                "goal": [float(scenario["goal"]["x"]), float(scenario["goal"]["y"])],
                "obstacles": production_obstacles,
            }
        ]
    }
    selected_scenario.write_text(yaml.safe_dump(adapter, sort_keys=False), encoding="utf-8")
    return selected_world, selected_scenario


def _launch_selected(context):
    instance = LaunchConfiguration("instance").perform(context).strip()
    scenario_id = LaunchConfiguration("scenario").perform(context).strip()
    mode = LaunchConfiguration("mode").perform(context).strip()
    gui = LaunchConfiguration("gui").perform(context).strip().lower()
    if gui not in {"true", "false"}:
        raise ValueError("gui must be true or false")
    if mode == "inspect" and gui != "true":
        raise ValueError("mode='inspect' requires gui='true'")

    source_world, record, half_extent = resolve_selection(instance, scenario_id, mode)
    runtime_dir = Path(tempfile.mkdtemp(prefix=f"qbot2e-real-test-{scenario_id}-"))
    world, scenario = _write_runtime_files(source_world, record, runtime_dir)
    bindings = _load_yaml(INTERFACE_BINDINGS_FILE)
    production_launch = Path(bindings["production"]["main_launch_file"])
    if not production_launch.is_file():
        raise FileNotFoundError(f"production launch does not exist: {production_launch}")

    isolation = RuntimeIsolation()
    session = {
        "run_id": isolation.run_id,
        "instance": instance,
        "scenario": scenario_id,
        "mode": mode,
        "result_file": str(runtime_dir / "result.csv") if mode == "run" else None,
        "environment": isolation.environment(),
        "world_file": str(world),
        "scenario_file": str(scenario),
        "metrics_directory": str(runtime_dir / "metrics"),
    }
    (runtime_dir / "session.yaml").write_text(yaml.safe_dump(session, sort_keys=False), encoding="utf-8")

    start = record["start"]
    goal = record["goal"]
    obstacle_text = "; ".join(
        (
            f"{obstacle['obstacle_id']}:{obstacle['library_key']}"
            f"(x={float(obstacle['x']):.9f},y={float(obstacle['y']):.9f},"
            f"yaw={float(obstacle['yaw']):.9f})"
        )
        for obstacle in record["obstacles"]
    )
    scene_text = (
        f"[real_test][scene] instance={instance} scenario_id={scenario_id} "
        f"seed={record['seed']} "
        f"start=(x={float(start['x']):.9f},y={float(start['y']):.9f},"
        f"yaw={float(start['yaw']):.9f}) "
        f"goal=(x={float(goal['x']):.9f},y={float(goal['y']):.9f}) "
        f"obstacles=[{obstacle_text}]"
    )

    include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(production_launch)),
        launch_arguments={
            bindings["production"]["world_argument_name"]: str(world),
            bindings["production"]["scenario_argument_name"]: str(scenario),
            bindings["production"]["world_half_extent_argument_name"]: str(half_extent),
            "evaluation_repetitions": "1",
            "metrics_directory": str(runtime_dir / "metrics"),
            "clear_previous_evaluation": "true",
            "gui": gui,
        }.items(),
    )
    return [
        *(SetEnvironmentVariable(name=name, value=value) for name, value in isolation.environment().items()),
        LogInfo(msg=f"[real_test][session] scenario={scenario_id} session={runtime_dir / 'session.yaml'} GZ_PARTITION={isolation.partition} ROS_DOMAIN_ID={isolation.domain_id}"),
        LogInfo(
            msg=scene_text,
        ),
        include,
        *([OpaqueFunction(function=_wait_for_result, kwargs=dict(
            runtime_dir=runtime_dir, instance=instance, scenario=scenario_id,
            run_id=isolation.run_id,
            deadline=time.monotonic() + 300.0))] if mode == "run" else []),
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument("instance", default_value="baseline"),
            DeclareLaunchArgument("scenario", default_value="S001"),
            DeclareLaunchArgument("mode", default_value="inspect"),
            DeclareLaunchArgument("gui", default_value="true"),
            OpaqueFunction(function=_launch_selected),
        ]
    )
