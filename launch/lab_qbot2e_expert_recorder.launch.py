"""Attach the passive expert recorder to an already running approved scene."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    recorder = Node(
        package="qbot2e_sim", executable="expert_transition_recorder.py",
        name="qbot2e_expert_transition_recorder", output="screen",
        condition=IfCondition(LaunchConfiguration("record_enabled")),
        parameters=[{
            "record_enabled": True,
            "artifact_root": LaunchConfiguration("artifact_root"),
            "episode_event_topic": "/qbot2e/expert_episode_events",
            "depth_topic": "/qbot2e/depth/observation_source",
            "maximum_linear_speed_mps": 0.5,
            "maximum_angular_speed_radps": 1.57,
            "control_rate_hz": 15.0,
            "shadow_actor_checkpoint": LaunchConfiguration("shadow_actor_checkpoint"),
            "collection_phase": LaunchConfiguration("collection_phase"),
            "dynamic_scene_enabled": ParameterValue(LaunchConfiguration("dynamic_scene_enabled"), value_type=bool),
        }],
    )
    authority = Node(
        package="qbot2e_sim", executable="sim09_expert_step_authority_node.py",
        name="qbot2e_sim09_expert_step_authority", output="screen",
        condition=IfCondition(LaunchConfiguration("record_enabled")),
        parameters=[{
            "record_enabled": True,
            "static_scene_verified": ParameterValue(
                LaunchConfiguration("static_scene_verified"), value_type=bool),
            "dynamic_scene_enabled": ParameterValue(LaunchConfiguration("dynamic_scene_enabled"), value_type=bool),
            "artifact_root": LaunchConfiguration("artifact_root"),
            "scenario_manifest": LaunchConfiguration("scenario_manifest"),
            "materialization_index": LaunchConfiguration("materialization_index"),
            "scenario_instance_id": LaunchConfiguration("scenario_instance_id"),
            "world_path": LaunchConfiguration("world"),
        }],
    )
    lifecycle = Node(
        package="qbot2e_sim", executable="expert_episode_lifecycle_node.py",
        name="qbot2e_expert_episode_lifecycle", output="screen",
        condition=IfCondition(LaunchConfiguration("record_enabled")),
        parameters=[{
            "record_enabled": True,
            "completion_receipt_path": LaunchConfiguration("completion_receipt_path"),
            "safety_event_topic": "/qbot2e/expert_safety_events",
            "expected_request_id": LaunchConfiguration("expected_request_id"),
            "expected_scenario_instance_id": LaunchConfiguration("expected_scenario_instance_id"),
            "expected_run_id": LaunchConfiguration("expected_run_id"),
            "controller_source": LaunchConfiguration("controller_source"),
        }],
    )
    return LaunchDescription([
        DeclareLaunchArgument("record_enabled", default_value="false",
                              description="Inert by default; this never starts Gazebo or Teleop."),
        DeclareLaunchArgument("artifact_root", default_value=""),
        DeclareLaunchArgument("static_scene_verified", default_value="false",
                              description="Must be true only for a verified static Sim09 scene."),
        DeclareLaunchArgument("dynamic_scene_enabled", default_value="false",
                              description="Require source-stamped moving-box evidence for each transition."),
        DeclareLaunchArgument("shadow_actor_checkpoint", default_value="",
                              description="Optional trained native-PyTorch H9 checkpoint for read-only shadow proposals."),
        DeclareLaunchArgument("collection_phase", default_value="EXPERT_KEYBOARD"),
        DeclareLaunchArgument("scenario_manifest", default_value=""),
        DeclareLaunchArgument("materialization_index", default_value=""),
        DeclareLaunchArgument("scenario_instance_id", default_value=""),
        DeclareLaunchArgument("world", default_value=""),
        DeclareLaunchArgument("controller_source", default_value="EXPERT"),
        DeclareLaunchArgument("completion_receipt_path", default_value="",
                              description="Optional terminal-only receipt for an external collection session scheduler."),
        DeclareLaunchArgument("expected_request_id", default_value="",
                              description="Exact collection request allowed to arm this lifecycle child."),
        DeclareLaunchArgument("expected_scenario_instance_id", default_value="",
                              description="Exact scenario allowed to arm this lifecycle child."),
        DeclareLaunchArgument("expected_run_id", default_value="",
                              description="Exact durable collection run identity allowed to arm lifecycle."),
        recorder,
        authority,
        lifecycle,
    ])
