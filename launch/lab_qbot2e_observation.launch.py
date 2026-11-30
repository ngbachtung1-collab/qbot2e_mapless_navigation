from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    package_share = FindPackageShare("qbot2e_sim")

    depth_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [package_share, "launch", "lab_qbot2e_depth.launch.py"]
            )
        ),
        launch_arguments={
            "start_diagnostic": LaunchConfiguration("start_depth_diagnostic")
        }.items(),
    )

    observation_node = Node(
        package="qbot2e_sim",
        executable="qbot_observation.py",
        name="qbot_observation",
        parameters=[
            {
                "goal_x": ParameterValue(
                    LaunchConfiguration("goal_x"), value_type=float
                ),
                "goal_y": ParameterValue(
                    LaunchConfiguration("goal_y"), value_type=float
                ),
                "use_sim_time": True,
            }
        ],
        output="screen",
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "goal_x",
                default_value="3.50",
                description="Goal x coordinate in the DiffDrive odom frame.",
            ),
            DeclareLaunchArgument(
                "goal_y",
                default_value="-3.50",
                description="Goal y coordinate in the DiffDrive odom frame.",
            ),
            DeclareLaunchArgument(
                "start_depth_diagnostic",
                default_value="false",
                description="Also run the raw-depth diagnostic from simulation_04.",
            ),
            depth_launch,
            observation_node,
        ]
    )
