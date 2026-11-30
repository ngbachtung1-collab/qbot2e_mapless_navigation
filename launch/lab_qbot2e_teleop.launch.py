"""Stock Gazebo Harmonic GUI Teleop, without trainer or collection nodes."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackagePrefix, FindPackageShare


def generate_launch_description() -> LaunchDescription:
    package = FindPackageShare("qbot2e_sim")
    package_prefix = FindPackagePrefix("qbot2e_sim")
    models_path = PathJoinSubstitution([package, "models"])
    world = LaunchConfiguration("world")
    gui_config = LaunchConfiguration("gui_config")
    # Libraries install under the package prefix, whereas resources above use
    # the package share directory.  Keep these roots distinct: otherwise the
    # GUI inherits a plausible but nonexistent share/.../lib path.
    gui_plugin_path = PathJoinSubstitution([package_prefix, "lib", "qbot2e_sim"])
    gazebo = ExecuteProcess(
        cmd=["gz", "sim", "-r", "-v", "3", "--gui-config", gui_config, world],
        additional_env={"GZ_GUI_PLUGIN_PATH": gui_plugin_path},
        output="screen",
    )
    bridge = Node(package="ros_gz_bridge", executable="parameter_bridge",
                  parameters=[{"config_file": PathJoinSubstitution([package, "params", "qbot2e_bridge.yaml"])}], output="screen")
    recorder = Node(
        package="qbot2e_sim", executable="teleop_preflight_recorder.py",
        name="qbot2e_teleop_preflight_recorder",
        parameters=[{"evidence_directory": LaunchConfiguration("evidence_directory")}],
        output="screen", condition=IfCondition(LaunchConfiguration("record_evidence")),
    )
    return LaunchDescription([
        DeclareLaunchArgument("world", default_value=PathJoinSubstitution([package, "worlds", "lab_training.sdf"])),
        DeclareLaunchArgument("gui_config", default_value=PathJoinSubstitution([package, "gui", "teleop.config"])),
        DeclareLaunchArgument("record_evidence", default_value="false", description="Record TM2 teleop evidence only; does not collect replay."),
        DeclareLaunchArgument("evidence_directory", default_value="", description="Required when record_evidence:=true."),
        SetEnvironmentVariable(name="GZ_SIM_RESOURCE_PATH", value=models_path),
        gazebo, bridge, recorder,
    ])
