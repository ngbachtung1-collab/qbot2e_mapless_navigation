from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    world_file = PathJoinSubstitution(
        [FindPackageShare("qbot2e_sim"), "worlds", "lab_empty.sdf"]
    )
    model_file = PathJoinSubstitution(
        [FindPackageShare("qbot2e_sim"), "models", "box_obstacle", "model.sdf"]
    )
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"]
            )
        ),
        launch_arguments={"gz_args": ["-r -v 3 ", world_file]}.items(),
    )
    spawn_box = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-world", "lab",
            "-file", model_file,
            "-name", "obstacle_1",
            "-x", "1.0",
            "-y", "0.0",
            "-z", "0.25",
        ],
        output="screen",
    )
    return LaunchDescription([
        gazebo,
        TimerAction(period=3.0, actions=[spawn_box]),
    ])
