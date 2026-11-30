"""Launch the native-PyTorch H9 Sim09 actor in dry-run mode by default."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    params = PathJoinSubstitution([FindPackageShare("qbot2e_sim"), "params", "qbot2e_sim09_actor.yaml"])
    actor = Node(
        package="qbot2e_sim",
        executable="tld3_actor_node.py",
        name="qbot2e_sim09_actor",
        parameters=[params, {
            "checkpoint_path": LaunchConfiguration("checkpoint_path"),
            "enable_motion": ParameterValue(LaunchConfiguration("enable_motion"), value_type=bool),
        }],
        output="screen",
    )
    return LaunchDescription([
        DeclareLaunchArgument("checkpoint_path", default_value=""),
        DeclareLaunchArgument("enable_motion", default_value="false"),
        actor,
    ])
