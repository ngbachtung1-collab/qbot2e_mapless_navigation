from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


DEPTH_TOPIC = "/qbot2e/depth/image_raw"


def generate_launch_description() -> LaunchDescription:
    package_share = FindPackageShare("qbot2e_sim")

    drive_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [package_share, "launch", "lab_qbot2e_drive.launch.py"]
            )
        )
    )

    bridge_config = PathJoinSubstitution(
        [package_share, "params", "qbot2e_bridge.yaml"]
    )

    parameter_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        parameters=[{"config_file": bridge_config}],
        output="screen",
    )

    depth_image_bridge = Node(
        package="ros_gz_image",
        executable="image_bridge",
        arguments=[DEPTH_TOPIC],
        parameters=[{"qos": "sensor_data"}],
        output="screen",
    )

    depth_diagnostic = Node(
        package="qbot2e_sim",
        executable="depth_diagnostic.py",
        name="depth_diagnostic",
        parameters=[
            {"topic": DEPTH_TOPIC},
            {"report_every_n_frames": 30},
            {"maximum_samples": 5000},
            {"use_sim_time": True},
        ],
        output="screen",
        condition=IfCondition(LaunchConfiguration("start_diagnostic")),
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "start_diagnostic",
            default_value="true",
            description="Start the lightweight depth-image diagnostic node.",
        ),
        drive_launch,
        parameter_bridge,
        depth_image_bridge,
        depth_diagnostic,
    ])
