from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def make_spawn_action(
    entity_name: str,
    model_file: PathJoinSubstitution,
    x: float,
    y: float,
    z: float,
) -> Node:
    """Create one runtime instance of the reusable obstacle model."""
    return Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-world", "lab",
            "-file", model_file,
            "-name", entity_name,
            "-x", str(x),
            "-y", str(y),
            "-z", str(z),
        ],
        output="screen",
    )


def generate_launch_description() -> LaunchDescription:
    world_file = PathJoinSubstitution(
        [FindPackageShare("qbot2e_sim"), "worlds", "lab_grid_boundary.sdf"]
    )

    obstacle_file = PathJoinSubstitution(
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

    obstacle_1 = make_spawn_action(
        entity_name="obstacle_1",
        model_file=obstacle_file,
        x=-1.25,
        y=-0.85,
        z=0.25,
    )

    obstacle_2 = make_spawn_action(
        entity_name="obstacle_2",
        model_file=obstacle_file,
        x=0.85,
        y=-0.15,
        z=0.25,
    )

    obstacle_3 = make_spawn_action(
        entity_name="obstacle_3",
        model_file=obstacle_file,
        x=-0.15,
        y=1.20,
        z=0.25,
    )

    return LaunchDescription([
        gazebo,
        TimerAction(period=3.0, actions=[obstacle_1]),
        TimerAction(period=3.5, actions=[obstacle_2]),
        TimerAction(period=4.0, actions=[obstacle_3]),
    ])
