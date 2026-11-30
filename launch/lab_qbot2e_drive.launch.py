from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    package_share = FindPackageShare("qbot2e_sim")

    laboratory_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [package_share, "launch", "lab_three_obstacles.launch.py"]
            )
        )
    )

    robot_file = PathJoinSubstitution(
        [package_share, "models", "qbot2e_approx", "model.sdf"]
    )

    spawn_robot = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-world", "lab",
            "-file", robot_file,
            "-name", "qbot2e",
            "-x", "-1.75",
            "-y", "1.75",
            "-z", "0.01",
        ],
        output="screen",
    )

    return LaunchDescription([
        laboratory_launch,
        # simulation_02 already starts the world and inserts three obstacles.
        # This stage adds only the dynamic QBot 2e-oriented model.
        TimerAction(period=5.0, actions=[spawn_robot]),
    ])
