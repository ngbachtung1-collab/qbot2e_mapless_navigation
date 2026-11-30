from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    package_share = FindPackageShare("qbot2e_sim")
    models_path = PathJoinSubstitution([package_share, "models"])
    world_file = PathJoinSubstitution([package_share, "worlds", "lab_training.sdf"])
    bridge_config = PathJoinSubstitution([package_share, "params", "qbot2e_bridge.yaml"])
    training_params = PathJoinSubstitution(
        [package_share, "params", "qbot2e_sim08_training.yaml"]
    )
    scenario_file = PathJoinSubstitution(
        [package_share, "params", "qbot2e_scenarios.yaml"]
    )

    model_resource_path = SetEnvironmentVariable(
        name="GZ_SIM_RESOURCE_PATH",
        value=models_path,
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"]
            )
        ),
        launch_arguments={"gz_args": ["-r -v 3 ", world_file]}.items(),
    )

    parameter_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        parameters=[{"config_file": bridge_config}],
        output="screen",
    )

    image_bridge = Node(
        package="ros_gz_image",
        executable="image_bridge",
        arguments=["/qbot2e/depth/image_raw"],
        parameters=[{"qos": "sensor_data"}],
        output="screen",
    )

    observation = Node(
        package="qbot2e_sim",
        executable="qbot_observation.py",
        name="qbot_observation",
        parameters=[
            {
                "goal_topic": "/qbot2e/training_goal",
                "goal_x": 1.8,
                "goal_y": 0.0,
                "use_sim_time": True,
            }
        ],
        output="screen",
        emulate_tty=True,
    )

    trainer = Node(
        package="qbot2e_sim",
        executable="tld3_train_node.py",
        name="qbot_tld3_trainer",
        parameters=[
            training_params,
            {
                "scenario_file": scenario_file,
                "maximum_episodes": ParameterValue(
                    LaunchConfiguration("maximum_episodes"), value_type=int
                ),
            },
        ],
        output="screen",
        emulate_tty=True,
    )

    delayed_trainer = TimerAction(
        period=4.0,
        actions=[
            LogInfo(
                msg=(
                    "[startup][simulation-08][launching] "
                    "Starting live TLD3 trainer after Gazebo, bridges, and observation node."
                )
            ),
            trainer,
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "maximum_episodes",
                default_value="0",
                description="0 means train until Ctrl+C.",
            ),
            model_resource_path,
            gazebo,
            parameter_bridge,
            image_bridge,
            observation,
            delayed_trainer,
        ]
    )
