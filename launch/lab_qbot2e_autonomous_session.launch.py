"""One certified collection-only FREE_EXPLORE session with no optimizer."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    package = FindPackageShare("qbot2e_sim")
    readiness = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [package, "launch", "lab_qbot2e_handler_readiness_smoke.launch.py"])),
        launch_arguments={
            "readiness_smoke_enabled": LaunchConfiguration("autonomous_session_enabled"),
            "world": LaunchConfiguration("world"), "gui": LaunchConfiguration("gui"),
            "scenario_manifest": LaunchConfiguration("scenario_manifest"),
            "materialization_index": LaunchConfiguration("materialization_index"),
            "scenario_instance_id": LaunchConfiguration("scenario_instance_id"),
            "request_id": LaunchConfiguration("request_id"),
            "run_id": LaunchConfiguration("run_id"),
            "output_path": LaunchConfiguration("output_path"),
            "collection_session_mode": "true",
            "collection_controller_source": "FREE_EXPLORE",
            "reset_generation": LaunchConfiguration("reset_generation"),
            "clock_epoch_id": LaunchConfiguration("clock_epoch_id"),
        }.items())
    recorder = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [package, "launch", "lab_qbot2e_expert_recorder.launch.py"])),
        launch_arguments={
            "record_enabled": LaunchConfiguration("autonomous_session_enabled"),
            "artifact_root": LaunchConfiguration("artifact_root"),
            "static_scene_verified": "true",
            "shadow_actor_checkpoint": LaunchConfiguration("shadow_actor_checkpoint"),
            "collection_phase": "AUTONOMOUS_EXPLORATION",
            "controller_source": "FREE_EXPLORE",
            "completion_receipt_path": LaunchConfiguration("completion_receipt_path"),
            "expected_request_id": LaunchConfiguration("request_id"),
            "expected_scenario_instance_id": LaunchConfiguration("scenario_instance_id"),
            "expected_run_id": LaunchConfiguration("run_id"),
            "scenario_manifest": LaunchConfiguration("scenario_manifest"),
            "materialization_index": LaunchConfiguration("materialization_index"),
            "scenario_instance_id": LaunchConfiguration("scenario_instance_id"),
            "world": LaunchConfiguration("world"),
        }.items())
    controller = Node(
        package="qbot2e_sim", executable="autonomous_exploration_controller.py",
        name="qbot2e_autonomous_exploration_controller", output="screen",
        parameters=[{"enabled": True,
                     "seed": ParameterValue(LaunchConfiguration("exploration_seed"), value_type=int),
                     "start_delay_s": ParameterValue(
                         LaunchConfiguration("controller_start_delay_s"), value_type=float)}])
    return LaunchDescription([
        DeclareLaunchArgument("autonomous_session_enabled", default_value="false"),
        DeclareLaunchArgument("world", default_value=""),
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("scenario_manifest", default_value=""),
        DeclareLaunchArgument("materialization_index", default_value=""),
        DeclareLaunchArgument("scenario_instance_id", default_value=""),
        DeclareLaunchArgument("request_id", default_value=""),
        DeclareLaunchArgument("run_id", default_value=""),
        DeclareLaunchArgument("output_path", default_value=""),
        DeclareLaunchArgument("artifact_root", default_value=""),
        DeclareLaunchArgument("completion_receipt_path", default_value=""),
        DeclareLaunchArgument("reset_generation", default_value="1"),
        DeclareLaunchArgument("clock_epoch_id", default_value="autonomous-reset-1"),
        DeclareLaunchArgument("exploration_seed", default_value="20261023"),
        DeclareLaunchArgument(
            "controller_start_delay_s", default_value="3.0",
            description=("Delay autonomous commands after launch. GUI sessions may use a "
                         "visual-only hold; recorder admission remains readiness-gated.")),
        DeclareLaunchArgument("shadow_actor_checkpoint", default_value=""),
        readiness,
        TimerAction(period=2.0, actions=[recorder]),
        # Start the subscriber immediately.  The controller itself implements
        # the optional hold after it receives EPISODE_START, avoiding a DDS
        # race where a delayed controller misses the live lifecycle event.
        controller,
    ])
