"""Run one APF or frozen-TLD3 trial in the smoke-certified L-corner world."""

from __future__ import annotations

from pathlib import Path
import sys

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import FindExecutable, IfElseSubstitution, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "dataset/scenario_design/experimental_extra_hard_20261028"))

from sim09_handler_binding import load_binding
from experimental_eval_contract import load_validation_protocol, select_validation_case
import scenario_handler_runtime
scenario_handler_runtime.PRIMARY_FAMILIES.add("EXPERIMENTAL_OBSTACLE_AVOIDANCE")


def _preflight(context):
    controller = LaunchConfiguration("controller").perform(context).strip().lower()
    if controller not in {"apf", "tld3"}:
        raise RuntimeError("controller must be apf or tld3")
    spec = __import__("json").loads((HERE / "candidate.json").read_text(encoding="utf-8"))
    params_path = HERE / "l_corner_eval_params.yaml"
    protocol_path = HERE / "experimental_protocol.json"
    world_path = HERE / "generated_compound" / spec["scenario_instance_id"] / "world.sdf"
    for path in (params_path, protocol_path, world_path):
        if not path.is_file():
            raise RuntimeError(f"L-corner experiment asset is missing: {path}")
    protocol = load_validation_protocol(protocol_path)
    case = select_validation_case(
        protocol, panel="experimental", scenario_instance_id=spec["scenario_instance_id"]
    )
    binding = load_binding(
        manifest_path=HERE / "experimental_catalog.jsonl",
        handoff_index_path=HERE / "experimental_handoff.json",
        materialization_index_path=HERE / "generated_compound" / "materialization_index.json",
        scenario_instance_id=case.scenario_instance_id,
        purpose="EVAL",
        expected_world_path=world_path,
        require_contact_system=True,
    )
    if binding.runtime.catalog_sha256 != case.catalog_sha256:
        raise RuntimeError("experiment protocol and scenario catalog do not match")
    return [LogInfo(msg=(
        f"[l-corner][preflight] controller={controller}; scene={case.scenario_instance_id}; "
        f"world_sha256={binding.runtime.world_sha256}; one trial; no training or replay"
    ))]


def generate_launch_description():
    models_path = PathJoinSubstitution([FindPackageShare("qbot2e_sim"), "models"])
    bridge_config = PathJoinSubstitution([FindPackageShare("qbot2e_sim"), "params", "qbot2e_bridge.yaml"])
    package_share = FindPackageShare("qbot2e_sim")
    world = LaunchConfiguration("world")
    controller = LaunchConfiguration("controller")
    metrics_directory = LaunchConfiguration("metrics_directory")
    checkpoint_path = LaunchConfiguration("checkpoint_path")
    bridge = Node(
        package="ros_gz_bridge", executable="parameter_bridge",
        parameters=[{"config_file": bridge_config}], output="screen",
    )
    image_bridge = Node(
        package="ros_gz_image", executable="image_bridge",
        arguments=["/qbot2e/depth/image_raw"], parameters=[{"qos": "sensor_data"}],
        output="screen",
    )
    observation = Node(
        package="qbot2e_sim", executable="qbot_observation.py", name="qbot_observation",
        parameters=[{
            "goal_x": 1.65,
            "goal_y": -0.15,
            "goal_topic": "/qbot2e/training_goal_world",
            "odom_origin_topic": "/qbot2e/episode_odom_origin",
            "gazebo_pose_topic": "/world/lab/pose/info",
            "gazebo_robot_entity_name": "qbot2e",
            "pose_sync_evidence_path": PathJoinSubstitution([metrics_directory, "observation_pose_sync.jsonl"]),
            "require_episode_references": True,
            "near_range_m": 0.50,
            "far_range_m": 6.00,
            "publish_rate_hz": 15.0,
            "log_every_n_published": 30,
            "use_sim_time": True,
        }],
        output="screen", emulate_tty=True,
    )
    terminal_authority = Node(
        package="qbot2e_sim", executable="terminal_authority_node.py",
        name="qbot_terminal_authority", parameters=[{"world_name": "lab", "use_sim_time": False}],
        output="screen",
    )
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])
        ),
        launch_arguments={
            "gz_args": ["-r -v 3 ", IfElseSubstitution(LaunchConfiguration("gui"), "", "-s "), world]
        }.items(),
    )
    evaluator = ExecuteProcess(
        cmd=[
            FindExecutable(name="python3"),
            str(HERE / "l_corner_eval_node.py"),
            "--ros-args", "--params-file", str(HERE / "l_corner_eval_params.yaml"),
            "-p", ["checkpoint_path:=", checkpoint_path],
            "-p", ["metrics_directory:=", metrics_directory],
            "-p", ["controller_name:=", controller],
        ],
        additional_env={"QBOT_L_CORNER_CONTROLLER": controller},
        output="screen", emulate_tty=True,
    )
    shutdown_after_trial = RegisterEventHandler(
        OnProcessExit(
            target_action=evaluator,
            on_exit=[
                LogInfo(msg="[l-corner] one controller trial ended; stopping this Gazebo session"),
                EmitEvent(event=Shutdown(reason="L-corner controller trial ended")),
            ],
        )
    )

    return LaunchDescription([
        DeclareLaunchArgument("controller", default_value="tld3"),
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("world", default_value=str(HERE / "generated_compound" / "CAND_dc343c39ee0c9e95" / "world.sdf")),
        DeclareLaunchArgument("checkpoint_path", default_value=str(ROOT / "training_runs/sim09_gui_training_8ge16fwl/checkpoint.pt")),
        DeclareLaunchArgument("metrics_directory", default_value=str(ROOT / "training_runs/l_corner_comparison/tld3")),
        SetEnvironmentVariable(name="GZ_SIM_RESOURCE_PATH", value=models_path),
        SetEnvironmentVariable(
            name="GZ_PARTITION",
            value=PythonExpression(["'qbot_l_corner_' + '", controller, "'"]),
        ),
        OpaqueFunction(function=_preflight),
        gazebo,
        bridge,
        image_bridge,
        observation,
        terminal_authority,
        shutdown_after_trial,
        TimerAction(period=8.0, actions=[evaluator]),
    ])
