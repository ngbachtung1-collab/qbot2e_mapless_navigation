"""Opt-in GUI/Gazebo certification of one observed zero PILOT command."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess,
                            OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackagePrefix, FindPackageShare


def _validate(context):
    enabled = LaunchConfiguration("zero_action_smoke_enabled").perform(context).lower() in {
        "1", "true", "yes", "on"}
    if not enabled:
        return []
    for name in ("world", "scenario_manifest", "materialization_index", "gui_config"):
        value = LaunchConfiguration(name).perform(context)
        if not value or not Path(value).expanduser().is_file():
            raise RuntimeError(f"{name} must name an existing file")
    for name in ("scenario_instance_id", "request_id", "output_path"):
        if not LaunchConfiguration(name).perform(context).strip():
            raise RuntimeError(f"{name} is required")
    return []


def generate_launch_description():
    package = FindPackageShare("qbot2e_sim")
    prefix = FindPackagePrefix("qbot2e_sim")
    enabled = LaunchConfiguration("zero_action_smoke_enabled")
    gazebo = ExecuteProcess(
        cmd=["gz", "sim", "-r", "-v", "3", "--gui-config",
             LaunchConfiguration("gui_config"), LaunchConfiguration("world")],
        additional_env={"GZ_GUI_PLUGIN_PATH": PathJoinSubstitution([prefix, "lib", "qbot2e_sim"])},
        condition=IfCondition(enabled), output="screen")
    bridge = Node(
        package="ros_gz_bridge", executable="parameter_bridge",
        parameters=[{"config_file": PathJoinSubstitution([package, "params", "qbot2e_bridge.yaml"])}],
        condition=IfCondition(enabled), output="screen")
    image = Node(
        package="ros_gz_image", executable="image_bridge", arguments=["/qbot2e/depth/image_raw"],
        parameters=[{"qos": "sensor_data"}], condition=IfCondition(enabled), output="screen")
    observation = Node(
        package="qbot2e_sim", executable="qbot_observation.py", name="qbot_observation",
        parameters=[{"use_sim_time": True, "publish_rate_hz": 15.0}],
        condition=IfCondition(enabled), output="screen")
    probe = Node(
        package="qbot2e_sim", executable="handler_zero_action_smoke.py",
        parameters=[{
            "use_sim_time": True,
            "scenario_manifest": LaunchConfiguration("scenario_manifest"),
            "materialization_index": LaunchConfiguration("materialization_index"),
            "scenario_instance_id": LaunchConfiguration("scenario_instance_id"),
            "world_path": LaunchConfiguration("world"),
            "request_id": LaunchConfiguration("request_id"),
            "output_path": LaunchConfiguration("output_path"),
        }], condition=IfCondition(enabled), output="screen")
    return LaunchDescription([
        DeclareLaunchArgument("zero_action_smoke_enabled", default_value="false"),
        DeclareLaunchArgument("world", default_value=""),
        DeclareLaunchArgument("scenario_manifest", default_value=""),
        DeclareLaunchArgument("materialization_index", default_value=""),
        DeclareLaunchArgument("scenario_instance_id", default_value=""),
        DeclareLaunchArgument("request_id", default_value=""),
        DeclareLaunchArgument("output_path", default_value=""),
        DeclareLaunchArgument(
            "gui_config", default_value=PathJoinSubstitution([package, "gui", "teleop.config"])),
        OpaqueFunction(function=_validate),
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", PathJoinSubstitution([package, "models"])),
        gazebo, bridge, image, observation, probe,
        RegisterEventHandler(
            OnProcessExit(target_action=probe,
                          on_exit=[EmitEvent(event=Shutdown(reason="zero-action probe completed"))]),
            condition=IfCondition(enabled)),
    ])
