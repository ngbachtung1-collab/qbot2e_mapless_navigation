"""Opt-in, one-transition fixed-S8 capture wrapper.

The launch is inert unless ``pilot_execution_enabled:=true`` is supplied.  It
does not grant collection authority; it only makes a separately authorized,
bounded pilot reproducible and keeps its artifacts isolated.
"""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def _enabled(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _validate_opt_in(context):
    if not _enabled(LaunchConfiguration("pilot_execution_enabled").perform(context)):
        return []
    required_files = {
        "world": LaunchConfiguration("world").perform(context),
        "fixed_s8_manifest": LaunchConfiguration("fixed_s8_manifest").perform(context),
        "fixed_s8_materialization_index": LaunchConfiguration(
            "fixed_s8_materialization_index"
        ).perform(context),
        "fixed_s8_handoff_index": LaunchConfiguration(
            "fixed_s8_handoff_index"
        ).perform(context),
    }
    scenario_id = LaunchConfiguration("fixed_s8_scenario_instance_id").perform(context).strip()
    artifact_directory = LaunchConfiguration("pilot_artifact_directory").perform(context).strip()
    if not scenario_id:
        raise RuntimeError("fixed_s8_scenario_instance_id is required for an enabled pilot")
    if not artifact_directory:
        raise RuntimeError("pilot_artifact_directory is required for an enabled pilot")
    for label, value in required_files.items():
        if not value.strip() or not Path(value).expanduser().is_file():
            raise RuntimeError(f"{label} must name an existing file for an enabled pilot: {value!r}")
    return []


def generate_launch_description() -> LaunchDescription:
    enabled = LaunchConfiguration("pilot_execution_enabled")
    artifact_root = LaunchConfiguration("pilot_artifact_directory")
    manifest = LaunchConfiguration("fixed_s8_manifest")
    base_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare("qbot2e_sim"), "launch", "lab_qbot2e_sim09_train.launch.py"
            ])
        ),
        condition=IfCondition(enabled),
        launch_arguments={
            "world": LaunchConfiguration("world"),
            "gui": LaunchConfiguration("gui"),
            "maximum_episodes": "1",
            "maximum_environment_steps": LaunchConfiguration("pilot_maximum_environment_steps"),
            "resume_training": "false",
            "resume_replay_mode": "fresh",
            "approved_pool_enabled": "false",
            "training_observer_enabled": "false",
            "metrics_directory": PathJoinSubstitution([artifact_root, "metrics"]),
            "checkpoint_path": PathJoinSubstitution([artifact_root, "disabled_checkpoint.pt"]),
            "training_replay_path": PathJoinSubstitution([artifact_root, "disabled_replay.npz"]),
            "resume_checkpoint_path": PathJoinSubstitution([artifact_root, "no_resume_checkpoint.pt"]),
            "resume_replay_path": PathJoinSubstitution([artifact_root, "no_resume_replay.npz"]),
            "persist_training_state": "false",
            "unified_ledger_enabled": "true",
            "unified_ledger_path": PathJoinSubstitution([artifact_root, "level_a.jsonl"]),
            "approved_scenario_manifest": manifest,
            "fixed_s8_scenario_instance_id": LaunchConfiguration("fixed_s8_scenario_instance_id"),
            "fixed_s8_manifest": manifest,
            "fixed_s8_materialization_index": LaunchConfiguration("fixed_s8_materialization_index"),
            "fixed_s8_handoff_index": LaunchConfiguration("fixed_s8_handoff_index"),
            "runtime_preflight_only": "false",
            "fixed_s8_use_loaded_world_for_first_episode": "true",
            "handler_reset_authority_enabled": "true",
            "handler_readiness_evidence_enabled": "true",
            "handler_readiness_only": LaunchConfiguration("handler_readiness_only"),
            "handler_scenario_purpose": LaunchConfiguration("handler_scenario_purpose"),
            "capture_enabled": "true",
            "capture_directory": PathJoinSubstitution([artifact_root, "capture"]),
        }.items(),
    )
    return LaunchDescription([
        DeclareLaunchArgument(
            "pilot_execution_enabled", default_value="false",
            description="Explicit execution latch. False starts no Gazebo, recorder, action, or trainer.",
        ),
        DeclareLaunchArgument("pilot_maximum_environment_steps", default_value="1",
                              description="Bounded pilot steps; transitions remain replay-ineligible."),
        DeclareLaunchArgument("fixed_s8_scenario_instance_id", default_value=""),
        DeclareLaunchArgument("fixed_s8_manifest", default_value=""),
        DeclareLaunchArgument("fixed_s8_materialization_index", default_value=""),
        DeclareLaunchArgument("fixed_s8_handoff_index", default_value=""),
        DeclareLaunchArgument(
            "handler_readiness_only", default_value="false",
            description="Verify handler reset/readiness without starting the bounded transition pilot.",
        ),
        DeclareLaunchArgument(
            "handler_scenario_purpose", default_value="PILOT",
            description="Use EVAL/INFERENCE only together with handler_readiness_only=true.",
        ),
        DeclareLaunchArgument("world", default_value=""),
        DeclareLaunchArgument("pilot_artifact_directory", default_value=""),
        DeclareLaunchArgument("gui", default_value="false"),
        OpaqueFunction(function=_validate_opt_in),
        LogInfo(
            condition=UnlessCondition(enabled),
            msg=(
                "[FIXED-S8 PILOT] Inert by default. No simulator or collection was started. "
                "A separately authorized run must set pilot_execution_enabled:=true."
            ),
        ),
        base_launch,
    ])
