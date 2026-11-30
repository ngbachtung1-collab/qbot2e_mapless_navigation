"""Opt-in, command-passive expert-session launch for one certified S8 world.

The running Gazebo GUI owns Teleop.  This launch adds only the verified scene
readiness host and passive recorder/authority/lifecycle chain; it starts no
autonomous controller and publishes no velocity commands.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import IfElseSubstitution, LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    package = FindPackageShare("qbot2e_sim")
    readiness = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [package, "launch", "lab_qbot2e_handler_readiness_smoke.launch.py"])),
        launch_arguments={
            "readiness_smoke_enabled": LaunchConfiguration("expert_session_enabled"),
            "world": LaunchConfiguration("world"),
            "gui": LaunchConfiguration("gui"),
            "gui_config": LaunchConfiguration("gui_config"),
            "scenario_manifest": LaunchConfiguration("scenario_manifest"),
            "materialization_index": LaunchConfiguration("materialization_index"),
            "scenario_instance_id": LaunchConfiguration("scenario_instance_id"),
            "request_id": LaunchConfiguration("request_id"),
            "run_id": LaunchConfiguration("run_id"),
            "output_path": LaunchConfiguration("output_path"),
            "collection_session_mode": "true",
            "collection_controller_source": "EXPERT",
            "reset_generation": LaunchConfiguration("reset_generation"),
            "clock_epoch_id": LaunchConfiguration("clock_epoch_id"),
        }.items(),
    )
    recorder = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [package, "launch", "lab_qbot2e_expert_recorder.launch.py"])),
        launch_arguments={
            "record_enabled": LaunchConfiguration("expert_session_enabled"),
            "artifact_root": LaunchConfiguration("artifact_root"),
            "static_scene_verified": IfElseSubstitution(LaunchConfiguration("dynamic_scene_enabled"), "false", "true"),
            "dynamic_scene_enabled": LaunchConfiguration("dynamic_scene_enabled"),
            "completion_receipt_path": LaunchConfiguration("completion_receipt_path"),
            "expected_request_id": LaunchConfiguration("request_id"),
            "expected_scenario_instance_id": LaunchConfiguration("scenario_instance_id"),
            "expected_run_id": LaunchConfiguration("run_id"),
            "scenario_manifest": LaunchConfiguration("scenario_manifest"),
            "materialization_index": LaunchConfiguration("materialization_index"),
            "scenario_instance_id": LaunchConfiguration("scenario_instance_id"),
            "world": LaunchConfiguration("world"),
        }.items(),
    )
    return LaunchDescription([
        DeclareLaunchArgument("expert_session_enabled", default_value="false",
                              description="Explicit latch; false starts no Gazebo or recorder."),
        DeclareLaunchArgument("dynamic_scene_enabled", default_value="false",
                              description="Enable the independently evidenced moving-box collection path."),
        DeclareLaunchArgument("world", default_value=""),
        DeclareLaunchArgument("gui", default_value="true",
                              description="Use the established Gazebo GUI Teleop configuration."),
        DeclareLaunchArgument("gui_config", default_value=PathJoinSubstitution([package, "gui", "teleop_recording.config"])),
        DeclareLaunchArgument("scenario_manifest", default_value=""),
        DeclareLaunchArgument("materialization_index", default_value=""),
        DeclareLaunchArgument("scenario_instance_id", default_value=""),
        DeclareLaunchArgument("request_id", default_value=""),
        DeclareLaunchArgument("run_id", default_value=""),
        DeclareLaunchArgument("output_path", default_value=""),
        DeclareLaunchArgument("artifact_root", default_value=""),
        DeclareLaunchArgument("completion_receipt_path", default_value="",
                              description="Optional terminal-only receipt for an external collection session scheduler."),
        DeclareLaunchArgument("reset_generation", default_value="1",
                              description="Persistent collection-manager generation for this one child world."),
        DeclareLaunchArgument("clock_epoch_id", default_value="readiness-smoke-reset-1",
                              description="Persistent collection-manager clock epoch for this one child world."),
        DeclareLaunchArgument(
            "recorder_start_delay_s", default_value="2.0",
            description=("Delay recorder-chain startup while Gazebo/bridges begin. "
                         "The retained ScenarioReady record remains the authoritative arm signal.")),
        readiness,
        # Gazebo, bridge, and observation processes belong to the readiness
        # include.  Do not bring up a recorder that can subscribe to their
        # pre-reset traffic at the same instant.  The lifecycle node also
        # subscribes to the durable ScenarioReady topic, so it cannot miss a
        # readiness record if Gazebo becomes ready before this delay expires.
        TimerAction(
            period=LaunchConfiguration("recorder_start_delay_s"),
            actions=[recorder]),
    ])
