from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    package_share = FindPackageShare("qbot2e_sim")

    observation_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [
                    package_share,
                    "launch",
                    "lab_qbot2e_observation.launch.py",
                ]
            )
        ),
        launch_arguments={
            "goal_x": LaunchConfiguration("goal_x"),
            "goal_y": LaunchConfiguration("goal_y"),
            "start_depth_diagnostic": "false",
        }.items(),
    )

    actor_parameters = PathJoinSubstitution(
        [package_share, "params", "qbot2e_tld3_actor.yaml"]
    )

    actor_node = Node(
        package="qbot2e_sim",
        executable="tld3_actor_node.py",
        name="qbot_tld3_actor",
        parameters=[
            actor_parameters,
            {
                "checkpoint_path": LaunchConfiguration("checkpoint_path"),
                "device": LaunchConfiguration("device"),
                "enable_motion": ParameterValue(
                    LaunchConfiguration("enable_motion"),
                    value_type=bool,
                ),
                "command_topic": LaunchConfiguration("command_topic"),
            },
        ],
        output="screen",
        emulate_tty=True,
    )

    # The actor is persistent and can safely wait for observations. The delay
    # simply keeps startup output clear while Gazebo creates the world and robot.
    delayed_actor = TimerAction(
        period=8.0,
        actions=[
            LogInfo(
                msg=(
                    "[startup][tld3-actor][launching] "
                    "Starting H=6 actor after simulator initialization."
                )
            ),
            actor_node,
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("goal_x", default_value="3.50"),
            DeclareLaunchArgument("goal_y", default_value="-3.50"),
            DeclareLaunchArgument("checkpoint_path", default_value=""),
            DeclareLaunchArgument(
                "device",
                default_value="auto",
                description="auto, cpu, or cuda",
            ),
            DeclareLaunchArgument(
                "enable_motion",
                default_value="false",
                description=(
                    "Publish physical actions. Refused unless a checkpoint loads."
                ),
            ),
            DeclareLaunchArgument(
                "command_topic",
                default_value="/qbot2e/policy_cmd_vel",
                description=(
                    "Dry-run output topic. Use /cmd_vel only with a trained checkpoint."
                ),
            ),
            observation_launch,
            delayed_actor,
        ]
    )
