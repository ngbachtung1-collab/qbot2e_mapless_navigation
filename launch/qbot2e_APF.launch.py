"""Launch QBot 2e with three obstacles and the deterministic APF policy."""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    IncludeLaunchDescription,
    LogInfo,
    RegisterEventHandler,
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    LaunchConfiguration,
    PathJoinSubstitution,
    PythonExpression,
)
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    package_share = FindPackageShare("qbot2e_sim")

    goal_marker_file = PathJoinSubstitution(
        [package_share, "models", "goal_marker", "model.sdf"]
    )
    # The robot spawns at world (-1.75, 1.75), where odometry starts at zero.
    goal_marker_world_x = PythonExpression(
        ["-1.75 + (", LaunchConfiguration("goal_x"), ")"]
    )
    goal_marker_world_y = PythonExpression(
        ["1.75 + (", LaunchConfiguration("goal_y"), ")"]
    )

    # This is the same standalone simulation chain used by the TLD3 actor:
    # observation -> depth/bridges -> drive -> lab with three obstacles.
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
            "start_depth_diagnostic": LaunchConfiguration(
                "start_depth_diagnostic"
            ),
        }.items(),
    )

    apf_node = Node(
        package="qbot2e_sim",
        executable="apf_controller.py",
        name="qbot_apf_controller",
        parameters=[
            {
                "observation_topic": "/qbot2e/observation",
                "command_topic": LaunchConfiguration("command_topic"),
                "contact_topic": "/qbot2e/contacts",
                "terminate_on_collision": True,
                "use_sim_time": True,
            }
        ],
        output="screen",
        emulate_tty=True,
    )

    spawn_goal_marker = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-world", "lab",
            "-file", goal_marker_file,
            "-name", "goal_marker",
            "-x", goal_marker_world_x,
            "-y", goal_marker_world_y,
            "-z", "0.045",
        ],
        output="screen",
    )

    shutdown_when_controller_exits = RegisterEventHandler(
        OnProcessExit(
            target_action=apf_node,
            on_exit=[
                LogInfo(
                    msg=(
                        "[shutdown][qbot2e-APF] Controller exited; "
                        "terminating the complete simulation launch."
                    )
                ),
                EmitEvent(
                    event=Shutdown(reason="APF controller exited")
                ),
            ],
        )
    )

    delayed_apf = TimerAction(
        period=LaunchConfiguration("controller_start_delay_s"),
        actions=[
            LogInfo(
                msg=(
                    "[startup][qbot2e-APF][launching] "
                    "Starting APF controller after simulator initialization."
                )
            ),
            apf_node,
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "goal_x",
                default_value="3.50",
                description="Goal x coordinate in the odometry frame.",
            ),
            DeclareLaunchArgument(
                "goal_y",
                default_value="-3.50",
                description="Goal y coordinate in the odometry frame.",
            ),
            DeclareLaunchArgument(
                "command_topic",
                default_value="/cmd_vel",
                description="APF Twist output; /cmd_vel commands the Gazebo robot.",
            ),
            DeclareLaunchArgument(
                "start_depth_diagnostic",
                default_value="false",
                description="Also start the raw depth diagnostic node.",
            ),
            DeclareLaunchArgument(
                "controller_start_delay_s",
                default_value="8.0",
                description="Delay APF startup until the simulator and robot are ready.",
            ),
            observation_launch,
            TimerAction(period=5.5, actions=[spawn_goal_marker]),
            shutdown_when_controller_exits,
            delayed_apf,
        ]
    )
