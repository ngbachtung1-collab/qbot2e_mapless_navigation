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
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "dataset/scenario_design/experimental_extra_hard_20261028"))

from sim09_handler_binding import load_binding
from train_pool_eval_contract import load_validation_protocol, select_validation_case
import scenario_handler_runtime
scenario_handler_runtime.PRIMARY_FAMILIES.add("EXPERIMENTAL_OBSTACLE_AVOIDANCE")


def _preflight(context):
    controller = LaunchConfiguration("controller").perform(context).strip().lower()
    if controller not in {"apf", "tld3"}:
        raise RuntimeError("controller must be apf or tld3")
    protocol = load_validation_protocol(HERE / "protocol.json")
    scene = LaunchConfiguration("scenario_id").perform(context)
    case = select_validation_case(protocol, panel="selected_validation", scenario_instance_id=scene)
    binding = load_binding(manifest_path=Path(protocol["catalog_path"]), handoff_index_path=Path(protocol["handoff_index_path"]), materialization_index_path=Path(protocol["materialization_index_path"]), scenario_instance_id=scene, purpose="EVAL", expected_world_path=Path(LaunchConfiguration("world").perform(context)), require_contact_system=True)
    if binding.runtime.catalog_sha256 != case.catalog_sha256:
        raise RuntimeError("catalog identity mismatch")
    return [LogInfo(msg=f"[comparison] controller={controller} scenario={scene} partition=VALIDATION_POOL")]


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
            "near_range_m": ParameterValue(LaunchConfiguration("near_range_m"), value_type=float),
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
    shared_metrics = Node(
        package="qbot2e_sim", executable="metric_collector.py",
        name="qbot_metric_collector",
        parameters=[{"output_directory": PathJoinSubstitution([metrics_directory, "shared_metrics"])}],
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
            str(HERE / "comparison_eval_node.py"),
            "--ros-args", "--params-file", LaunchConfiguration("params_file"),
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
                TimerAction(period=2.0, actions=[EmitEvent(event=Shutdown(reason="L-corner controller trial ended"))]),
            ],
        )
    )

    return LaunchDescription([
        DeclareLaunchArgument("controller", default_value="apf"),
        DeclareLaunchArgument("near_range_m", default_value="0.50",
                              description="Depth near range in metres; use 0.15 for the active Sim09 actor."),
        DeclareLaunchArgument("scenario_id"),
        DeclareLaunchArgument("params_file"),
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("world", default_value=str(HERE / "generated_compound" / "CAND_dc343c39ee0c9e95" / "world.sdf")),
        DeclareLaunchArgument("checkpoint_path", default_value=str(ROOT / "training_runs/sim09_gui_training_8ge16fwl/checkpoint.pt")),
        DeclareLaunchArgument("metrics_directory", default_value=str(ROOT / "training_runs/l_corner_comparison/tld3")),
        SetEnvironmentVariable(name="GZ_SIM_RESOURCE_PATH", value=models_path),
        SetEnvironmentVariable(
            name="GZ_PARTITION",
            value=PythonExpression(["'qbot_trial_' + '", LaunchConfiguration('scenario_id'), "' + '_' + '", controller, "'"]),
        ),
        OpaqueFunction(function=_preflight),
        gazebo,
        bridge,
        image_bridge,
        observation,
        terminal_authority,
        shared_metrics,
        shutdown_after_trial,
        TimerAction(period=8.0, actions=[evaluator]),
    ])
