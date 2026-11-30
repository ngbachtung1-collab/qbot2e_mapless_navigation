from pathlib import Path
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction, SetEnvironmentVariable, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import IfElseSubstitution, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

# This is an ament_cmake package: helper modules are installed beside the ROS
# executables rather than into site-packages. Make that supported install
# location explicit before importing the shared fail-closed validators.
from ament_index_python.packages import get_package_prefix
_MODULE_DIR = Path(get_package_prefix("qbot2e_sim")) / "lib" / "qbot2e_sim"
if str(_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_MODULE_DIR))

from sim09_handler_binding import load_binding
from sim09_validation_protocol import load_validation_protocol, select_validation_case


def _enabled(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _preflight(context):
    values = {
        name: LaunchConfiguration(name).perform(context).strip()
        for name in (
            "world", "validation_protocol_path", "evaluation_panel",
            "fixed_s8_scenario_instance_id", "fixed_s8_manifest",
            "fixed_s8_materialization_index", "fixed_s8_handoff_index", "checkpoint_path",
        )
    }
    for name in (
        "world", "validation_protocol_path", "fixed_s8_manifest",
        "fixed_s8_materialization_index", "fixed_s8_handoff_index", "checkpoint_path",
    ):
        path = Path(values[name]).expanduser()
        if not values[name] or not path.is_file():
            raise RuntimeError(f"{name} must name an existing file: {values[name]!r}")
    if not values["fixed_s8_scenario_instance_id"]:
        raise RuntimeError("fixed_s8_scenario_instance_id is required")
    protocol = load_validation_protocol(Path(values["validation_protocol_path"]))
    case = select_validation_case(
        protocol,
        panel=values["evaluation_panel"],
        scenario_instance_id=values["fixed_s8_scenario_instance_id"],
        allow_final_test=_enabled(LaunchConfiguration("allow_final_test").perform(context)),
    )
    binding = load_binding(
        manifest_path=Path(values["fixed_s8_manifest"]),
        handoff_index_path=Path(values["fixed_s8_handoff_index"]),
        materialization_index_path=Path(values["fixed_s8_materialization_index"]),
        scenario_instance_id=case.scenario_instance_id,
        purpose="EVAL",
        expected_world_path=Path(values["world"]),
        require_contact_system=True,
    )
    if binding.runtime.catalog_sha256 != case.catalog_sha256:
        raise RuntimeError("validation protocol and runtime binding catalog hashes differ")
    return [LogInfo(msg=(
        f"[simulation-09-eval][preflight] panel={case.panel}; "
        f"instance={case.scenario_instance_id}; source={case.source_scenario_id}; "
        "native PyTorch checkpoint present; no ONNX/MATLAB path inspected"
    ))]


def generate_launch_description() -> LaunchDescription:
    package_share = FindPackageShare("qbot2e_sim")
    models_path = PathJoinSubstitution([package_share, "models"])
    world_file = LaunchConfiguration("world")
    scenario_file = LaunchConfiguration("scenario_file")
    world_half_extent = LaunchConfiguration("world_half_extent_m")
    gui = LaunchConfiguration("gui")
    bridge_config = PathJoinSubstitution([package_share, "params", "qbot2e_bridge.yaml"])
    eval_params = PathJoinSubstitution([package_share, "params", "qbot2e_sim09_eval.yaml"])
    default_scenario_file = PathJoinSubstitution([package_share, "params", "qbot2e_scenarios.yaml"])
    default_protocol = PathJoinSubstitution([package_share, "params", "qbot2e_sim09_validation_protocol.json"])
    default_catalog = PathJoinSubstitution([package_share, "dataset", "scenario_design", "results", "handoff_approved", "approved_coverage_scenario_catalog.jsonl"])
    default_materializations = PathJoinSubstitution([package_share, "dataset", "scenario_design", "generated_contact_v2", "materialization_index.json"])
    default_handoff = PathJoinSubstitution([package_share, "dataset", "scenario_design", "results", "handoff_approved", "scenario_handoff_index.json"])

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])
        ),
        launch_arguments={
            "gz_args": ["-r -v 3 ", IfElseSubstitution(gui, "", "-s "), world_file]
        }.items(),
    )
    parameter_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        parameters=[{"config_file": bridge_config}],
        output="screen",
    )
    image_bridge = Node(
        package="ros_gz_image",
        executable="image_bridge",
        arguments=["/qbot2e/depth/image_raw"],
        parameters=[{"qos": "sensor_data"}],
        output="screen",
    )
    observation = Node(
        package="qbot2e_sim",
        executable="qbot_observation.py",
        name="qbot_observation",
        parameters=[
            {
                "goal_topic": "/qbot2e/training_goal_world",
                "gazebo_pose_topic": "/world/lab/pose/info",
                "gazebo_robot_entity_name": "qbot2e",
                "pose_sync_evidence_path": PathJoinSubstitution([
                    LaunchConfiguration("metrics_directory"), "observation_pose_sync.jsonl"]),
                "require_episode_references": True,
                "goal_x": 1.8,
                "goal_y": 0.0,
                "near_range_m": 0.15,
                "publish_rate_hz": 15.0,
                "log_every_n_published": 75,
                "use_sim_time": True,
            }
        ],
        output="screen",
        emulate_tty=True,
    )
    evaluator = Node(
        package="qbot2e_sim",
        executable="tld3_eval_node_sim09.py",
        name="qbot_tld3_evaluator",
        parameters=[
            eval_params,
            {
                "scenario_file": scenario_file,
                "world_half_extent_m": ParameterValue(world_half_extent, value_type=float),
                "evaluation_repetitions": ParameterValue(
                    LaunchConfiguration("evaluation_repetitions"), value_type=int
                ),
                "metrics_directory": LaunchConfiguration("metrics_directory"),
                "clear_previous_evaluation": ParameterValue(
                    LaunchConfiguration("clear_previous_evaluation"), value_type=bool
                ),
                "checkpoint_path": LaunchConfiguration("checkpoint_path"),
                "fixed_s8_scenario_instance_id": LaunchConfiguration("fixed_s8_scenario_instance_id"),
                "fixed_s8_manifest": LaunchConfiguration("fixed_s8_manifest"),
                "fixed_s8_materialization_index": LaunchConfiguration("fixed_s8_materialization_index"),
                "fixed_s8_handoff_index": LaunchConfiguration("fixed_s8_handoff_index"),
                "fixed_s8_world_path": world_file,
                "fixed_s8_use_loaded_world_for_first_episode": True,
                "handler_reset_authority_enabled": True,
                "handler_readiness_evidence_enabled": True,
                "handler_readiness_only": False,
                "handler_scenario_purpose": "EVAL",
                "validation_protocol_path": LaunchConfiguration("validation_protocol_path"),
                "evaluation_panel": LaunchConfiguration("evaluation_panel"),
                "allow_final_test": ParameterValue(
                    LaunchConfiguration("allow_final_test"), value_type=bool
                ),
                "allow_legacy_pose_transfer": ParameterValue(
                    LaunchConfiguration("allow_legacy_pose_transfer"), value_type=bool
                ),
            },
        ],
        output="screen",
        emulate_tty=True,
    )
    terminal_authority = Node(
        package="qbot2e_sim",
        executable="terminal_authority_node.py",
        name="qbot_terminal_authority",
        parameters=[{"world_name": "lab", "use_sim_time": False}],
        output="screen",
        emulate_tty=True,
    )
    shared_metrics = Node(
        package="qbot2e_sim", executable="metric_collector.py",
        name="qbot_metric_collector",
        parameters=[{"output_directory": PathJoinSubstitution([
            LaunchConfiguration("metrics_directory"), "shared_metrics"])}],
        output="screen",
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "world",
                default_value="",
                description="Exact generated_contact_v2 world for the selected immutable S8 case.",
            ),
            DeclareLaunchArgument("validation_protocol_path", default_value=default_protocol),
            DeclareLaunchArgument("evaluation_panel", default_value="quick"),
            DeclareLaunchArgument("allow_final_test", default_value="false"),
            DeclareLaunchArgument("allow_legacy_pose_transfer", default_value="false"),
            DeclareLaunchArgument("fixed_s8_scenario_instance_id", default_value=""),
            DeclareLaunchArgument("fixed_s8_manifest", default_value=default_catalog),
            DeclareLaunchArgument("fixed_s8_materialization_index", default_value=default_materializations),
            DeclareLaunchArgument("fixed_s8_handoff_index", default_value=default_handoff),
            DeclareLaunchArgument(
                "checkpoint_path",
                default_value="~/.ros/qbot2e_tld3/simulation_09/simulation_09_latest.pt",
            ),
            DeclareLaunchArgument(
                "scenario_file",
                default_value=default_scenario_file,
                description="Scenario YAML consumed by the production evaluator.",
            ),
            DeclareLaunchArgument("world_half_extent_m", default_value="2.5"),
            DeclareLaunchArgument("evaluation_repetitions", default_value="5"),
            DeclareLaunchArgument(
                "metrics_directory",
                default_value="~/.ros/qbot2e_tld3/simulation_09",
            ),
            DeclareLaunchArgument(
                "clear_previous_evaluation", default_value="false",
                description="Keep false while sequencing panel cases; clear once before a panel.",
            ),
            DeclareLaunchArgument("gui", default_value="true"),
            SetEnvironmentVariable(name="GZ_SIM_RESOURCE_PATH", value=models_path),
            OpaqueFunction(function=_preflight),
            gazebo,
            parameter_bridge,
            image_bridge,
            observation,
            terminal_authority,
            shared_metrics,
            TimerAction(
                period=8.0,
                actions=[
                    LogInfo(msg="[startup][simulation-09-eval][launching] Starting held-out deterministic evaluator."),
                    evaluator,
                ],
            ),
        ]
    )
