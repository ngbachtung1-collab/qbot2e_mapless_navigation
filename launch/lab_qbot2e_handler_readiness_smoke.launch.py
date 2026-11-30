"""Opt-in, no-motion Scenario Handler readiness smoke launch."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import IfElseSubstitution, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackagePrefix, FindPackageShare


def _validate(context):
    enabled = LaunchConfiguration("readiness_smoke_enabled").perform(context).lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return []
    for name in ("world", "scenario_manifest", "materialization_index"):
        value = LaunchConfiguration(name).perform(context)
        if not value or not Path(value).expanduser().is_file():
            raise RuntimeError(f"{name} must name an existing file")
    for name in ("scenario_instance_id", "request_id", "output_path"):
        if not LaunchConfiguration(name).perform(context).strip():
            raise RuntimeError(f"{name} is required")
    return []


def generate_launch_description():
    package = FindPackageShare("qbot2e_sim")
    package_prefix = FindPackagePrefix("qbot2e_sim")
    enabled = LaunchConfiguration("readiness_smoke_enabled")
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])),
        launch_arguments={"gz_args": ["-r -v 3 ", IfElseSubstitution(
            LaunchConfiguration("gui"),
            ["--gui-config ", LaunchConfiguration("gui_config"), " "],
            "-s ",
        ), LaunchConfiguration("world")]}.items(),
        condition=IfCondition(enabled),
    )
    bridge = Node(package="ros_gz_bridge", executable="parameter_bridge",
                  parameters=[{"config_file": PathJoinSubstitution([package, "params", "qbot2e_bridge.yaml"])}],
                  condition=IfCondition(enabled), output="screen")
    image = Node(package="ros_gz_image", executable="image_bridge", arguments=["/qbot2e/depth/image_raw"],
                 parameters=[{"qos": "sensor_data"}], condition=IfCondition(enabled), output="screen")
    observation = Node(package="qbot2e_sim", executable="qbot_observation.py", name="qbot_observation",
                       parameters=[{
                           "use_sim_time": True,
                           "publish_rate_hz": 15.0,
                           # Keep the published normalized sectors in the
                           # same 0.15--6.00 m frame consumed by the Sim09
                           # evaluator and its collision guard.  The generic
                           # observation-node 0.50 m default would otherwise
                           # make an authority decode these values incorrectly.
                           "near_range_m": 0.15,
                           "far_range_m": 6.0,
                           # ExpertTransitionRecorder binds every accepted
                           # observation to the exact raw depth frame.  This
                           # additive reliable mirror must be enabled in the
                           # expert-session readiness path as well as Sim09
                           # training, otherwise collection fails closed.
                           "accepted_depth_topic": "/qbot2e/depth/observation_source",
                           # Wait for the scenario handler's retained goal and
                           # origin before publishing an episode observation.
                           "require_episode_references": True,
                           # Expert terminal geometry must use the simulator's
                           # live model pose.  DiffDrive /odom remains present
                           # for measured velocities, but it can lag a Gazebo
                           # world reset or model-pose correction.
                           "gazebo_pose_topic": "/world/lab/dynamic_pose/info",
                           "gazebo_robot_entity_name": "qbot2e",
                       }],
                       condition=IfCondition(enabled), output="screen")
    probe = Node(package="qbot2e_sim", executable="handler_readiness_smoke.py",
                 parameters=[{"use_sim_time": True,
                              "scenario_manifest": LaunchConfiguration("scenario_manifest"),
                              "materialization_index": LaunchConfiguration("materialization_index"),
                              "scenario_instance_id": LaunchConfiguration("scenario_instance_id"),
                              "world_path": LaunchConfiguration("world"),
                              "request_id": LaunchConfiguration("request_id"),
                              "run_id": LaunchConfiguration("run_id"),
                              "output_path": LaunchConfiguration("output_path"),
                              "collection_session_mode": LaunchConfiguration("collection_session_mode"),
                              "collection_controller_source": LaunchConfiguration("collection_controller_source"),
                              # Keep the probe's post-reset deadline aligned
                              # with the collection host.  Gazebo can need more
                              # than the probe's standalone 20 s default while
                              # GUI assets and bridges are starting.
                              "setup_timeout_s": LaunchConfiguration("setup_timeout_s"),
            "reset_generation": LaunchConfiguration("reset_generation"),
            "clock_epoch_id": LaunchConfiguration("clock_epoch_id"),
                              "scenario_ready_topic": LaunchConfiguration("scenario_ready_topic")}],
                 condition=IfCondition(enabled), output="screen")
    return LaunchDescription([
        DeclareLaunchArgument("readiness_smoke_enabled", default_value="false"),
        DeclareLaunchArgument("world", default_value=""),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument("gui_config", default_value=PathJoinSubstitution([package, "gui", "teleop.config"])),
        DeclareLaunchArgument("scenario_manifest", default_value=""),
        DeclareLaunchArgument("materialization_index", default_value=""),
        DeclareLaunchArgument("scenario_instance_id", default_value=""),
        DeclareLaunchArgument("request_id", default_value=""),
        DeclareLaunchArgument("run_id", default_value=""),
        DeclareLaunchArgument("output_path", default_value=""),
        DeclareLaunchArgument("collection_session_mode", default_value="false"),
        DeclareLaunchArgument("collection_controller_source", default_value="EXPERT"),
        DeclareLaunchArgument("setup_timeout_s", default_value="90.0"),
        DeclareLaunchArgument("reset_generation", default_value="1"),
        DeclareLaunchArgument("clock_epoch_id", default_value="readiness-smoke-reset-1"),
        DeclareLaunchArgument("scenario_ready_topic", default_value="/qbot2e/scenario_readiness_evidence"),
        OpaqueFunction(function=_validate),
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", PathJoinSubstitution([package, "models"])),
        SetEnvironmentVariable("GZ_GUI_PLUGIN_PATH", PathJoinSubstitution([package_prefix, "lib", "qbot2e_sim"])),
        gazebo, bridge, image, observation, probe,
        RegisterEventHandler(OnProcessExit(target_action=probe,
                                           on_exit=[EmitEvent(event=Shutdown(reason="readiness probe completed"))]),
                             condition=IfCondition(enabled)),
    ])
