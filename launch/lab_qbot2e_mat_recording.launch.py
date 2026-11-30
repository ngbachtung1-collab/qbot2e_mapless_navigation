from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, LogInfo, SetEnvironmentVariable, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    package_share = FindPackageShare("qbot2e_sim")
    models_path = PathJoinSubstitution([package_share, "models"])
    world_file = PathJoinSubstitution([package_share, "worlds", "lab_training.sdf"])
    bridge_config = PathJoinSubstitution([package_share, "params", "qbot2e_bridge.yaml"])
    eval_params = PathJoinSubstitution([package_share, "params", "qbot2e_mat_recording.yaml"])
    scenario_file = PathJoinSubstitution([package_share, "params", "qbot2e_mat_recording_scenarios.yaml"])

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])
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
                "near_range_m": 0.15,
                "publish_rate_hz": 15.0,
                "log_every_n_published": 75,
                "use_sim_time": True,
            }
        ],
        output="screen",
        emulate_tty=True,
    )
    evaluator = Node(
        package="qbot2e_sim",
        executable="tld3_eval_node_sim09.py",
        name="qbot_tld3_evaluator",
        parameters=[eval_params, {"scenario_file": scenario_file}],
        output="screen",
        emulate_tty=True,
    )
    return LaunchDescription(
        [
            SetEnvironmentVariable(name="GZ_SIM_RESOURCE_PATH", value=models_path),
            gazebo,
            parameter_bridge,
            image_bridge,
            observation,
            TimerAction(
                period=8.0,
                actions=[
                    LogInfo(msg="[startup][simulation-09-eval][launching] Starting two-scenario actor I/O recording."),
                    evaluator,
                ],
            ),
        ]
    )
