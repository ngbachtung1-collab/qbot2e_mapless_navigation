from launch import LaunchDescription
from pathlib import Path
import fcntl
import os
import tempfile
import xml.etree.ElementTree as ET
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    SetLaunchConfiguration,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import IfElseSubstitution, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackagePrefix, FindPackageShare


_SIM09_LOCK_FD = None


def acquire_sim09_lock(_context):
    """Keep a process-wide lock so duplicate train launches cannot share Gazebo."""
    global _SIM09_LOCK_FD
    if _SIM09_LOCK_FD is not None:
        return []
    # The Gazebo GUI can outlive a killed ROS launch parent. flock alone would
    # then be released while that stale server still publishes on the shared
    # transport partition. Refuse to start until its owner closes it.
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            args = [part.decode(errors="replace") for part in
                    (entry / "cmdline").read_bytes().split(b"\0") if part]
        except OSError:
            continue
        joined = " ".join(args)
        if ("sim" in args and "qbot2e_sim" in joined
                and ("gz" in args[0] or "ruby" in Path(args[0]).name)):
            raise RuntimeError(
                f"A Gazebo Sim09 process is still running (pid {entry.name}); "
                "stop its GUI/server before starting training."
            )
    path = Path(tempfile.gettempdir()) / "qbot2e_sim09_training.lock"
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(descriptor)
        raise RuntimeError(
            "A Sim09 training launch already owns the Gazebo session lock; "
            "stop that launch and its Gazebo GUI/server before starting another."
        ) from exc
    _SIM09_LOCK_FD = descriptor
    return []


def prepare_contact_world(context):
    """Add sensor infrastructure to a runtime copy; keep certified assets intact."""
    source = Path(LaunchConfiguration("world").perform(context)).resolve()
    tree = ET.parse(source)
    world = tree.getroot().find("world")
    if world is None:
        raise ValueError("Training SDF has no world")
    contacts = [p for p in world.findall("plugin")
                if p.get("name") == "gz::sim::systems::Contact"]
    for plugin in contacts:
        world.remove(plugin)
    contact = contacts[0] if contacts else ET.Element("plugin", {
        "filename": "gz-sim-contact-system", "name": "gz::sim::systems::Contact"})
    world.insert(0, contact)
    # Relative resources must retain their original resolution after relocation.
    for uri in world.iter("uri"):
        value = (uri.text or "").strip()
        if value and "://" not in value and not Path(value).is_absolute():
            uri.text = str((source.parent / value).resolve())
    target = Path(tempfile.mkdtemp(prefix="sim09-contact-world-")) / "world.sdf"
    tree.write(target, encoding="utf-8", xml_declaration=True)
    return [SetLaunchConfiguration("runtime_contact_world", str(target)),
            LogInfo(msg=f"Training runtime world: {target}; certified source: {source}")]


def generate_launch_description() -> LaunchDescription:
    package_share = FindPackageShare("qbot2e_sim")
    package_prefix = FindPackagePrefix("qbot2e_sim")
    models_path = PathJoinSubstitution([package_share, "models"])
    gui_plugin_path = PathJoinSubstitution([package_prefix, "lib", "qbot2e_sim"])
    world_file = LaunchConfiguration("world")
    bridge_config = PathJoinSubstitution([package_share, "params", "qbot2e_bridge.yaml"])
    training_params = PathJoinSubstitution(
        [package_share, "params", "qbot2e_sim09_training.yaml"]
    )
    scenario_file = PathJoinSubstitution(
        [package_share, "params", "qbot2e_scenarios.yaml"]
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"]
            )
        ),
        launch_arguments={"gz_args": ["-r -v 3 ", IfElseSubstitution(LaunchConfiguration("gui"), ["--gui-config ", LaunchConfiguration("gui_config"), " "], "-s "), LaunchConfiguration("runtime_contact_world")]}.items(),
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
                "goal_topic": "/qbot2e/training_goal_world",
                "gazebo_pose_topic": "/world/lab/pose/info",
                "gazebo_robot_entity_name": "qbot2e",
                "pose_sync_evidence_path": PathJoinSubstitution([
                    LaunchConfiguration("metrics_directory"), "observation_pose_sync.jsonl"]),
                "require_episode_references": True,
                "goal_x": 1.8,
                "goal_y": 0.0,
                "near_range_m": 0.15,
                "accepted_depth_topic": IfElseSubstitution(
                    LaunchConfiguration("capture_enabled"),
                    "/qbot2e/depth/observation_source",
                    "",
                ),
                "publish_rate_hz": 15.0,
                "log_every_n_published": 75,
                "use_sim_time": True,
            }
        ],
        output="screen",
        emulate_tty=True,
    )
    capture = Node(
        package="qbot2e_sim",
        executable="raw_depth_capture.py",
        name="qbot2e_raw_depth_capture",
        parameters=[{
            "capture_directory": LaunchConfiguration("capture_directory"),
            "depth_topic": "/qbot2e/depth/observation_source",
            "depth_reliability": "reliable",
            "use_sim_time": True,
        }],
        output="screen",
        condition=IfCondition(LaunchConfiguration("capture_enabled")),
    )

    trainer = Node(
        package="qbot2e_sim",
        executable="tld3_train_node_sim09.py",
        name="qbot_tld3_trainer",
        parameters=[
            training_params,
            {
                "scenario_file": scenario_file,
                "curriculum_enabled": ParameterValue(
                    LaunchConfiguration("curriculum_enabled"), value_type=bool),
                "maximum_episodes": ParameterValue(
                    LaunchConfiguration("maximum_episodes"), value_type=int
                ),
                "maximum_environment_steps": ParameterValue(
                    LaunchConfiguration("maximum_environment_steps"), value_type=int
                ),
                "resume_training": ParameterValue(
                    LaunchConfiguration("resume_training"), value_type=bool
                ),
                "resume_replay_mode": LaunchConfiguration("resume_replay_mode"),
                "metrics_directory": LaunchConfiguration("metrics_directory"),
                "checkpoint_path": LaunchConfiguration("checkpoint_path"),
                "training_replay_path": LaunchConfiguration("training_replay_path"),
                "resume_checkpoint_path": LaunchConfiguration("resume_checkpoint_path"),
                "resume_replay_path": LaunchConfiguration("resume_replay_path"),
                "persist_training_state": ParameterValue(
                    LaunchConfiguration("persist_training_state"), value_type=bool
                ),
                "allow_checkpoint_overwrite_on_fresh_run": ParameterValue(
                    LaunchConfiguration("allow_checkpoint_overwrite_on_fresh_run"), value_type=bool
                ),
                "unified_ledger_enabled": ParameterValue(
                    LaunchConfiguration("unified_ledger_enabled"), value_type=bool
                ),
                "unified_ledger_path": LaunchConfiguration("unified_ledger_path"),
                "approved_scenario_manifest": LaunchConfiguration("approved_scenario_manifest"),
                "fixed_s8_scenario_instance_id": LaunchConfiguration("fixed_s8_scenario_instance_id"),
                "fixed_s8_manifest": LaunchConfiguration("fixed_s8_manifest"),
                "fixed_s8_materialization_index": LaunchConfiguration("fixed_s8_materialization_index"),
                "fixed_s8_handoff_index": LaunchConfiguration("fixed_s8_handoff_index"),
                "fixed_s8_world_path": world_file,
                "approved_pool_enabled": ParameterValue(
                    LaunchConfiguration("approved_pool_enabled"), value_type=bool
                ),
                "obstacle_count_schedule_enabled": ParameterValue(
                    LaunchConfiguration("obstacle_count_schedule_enabled"), value_type=bool
                ),
                "approved_pool_manifest": LaunchConfiguration("approved_pool_manifest"),
                "approved_pool_materialization_index": LaunchConfiguration(
                    "approved_pool_materialization_index"
                ),
                "approved_pool_recovery_selection_path": LaunchConfiguration(
                    "approved_pool_recovery_selection_path"
                ),
                "approved_pool_transfer_mode": ParameterValue(
                    LaunchConfiguration("approved_pool_transfer_mode"), value_type=bool
                ),
                "approved_pool_world_path": world_file,
                "runtime_preflight_only": ParameterValue(
                    LaunchConfiguration("runtime_preflight_only"), value_type=bool
                ),
                "fixed_s8_use_loaded_world_for_first_episode": ParameterValue(
                    LaunchConfiguration("fixed_s8_use_loaded_world_for_first_episode"), value_type=bool
                ),
                "handler_reset_authority_enabled": ParameterValue(
                    LaunchConfiguration("handler_reset_authority_enabled"), value_type=bool
                ),
                "handler_readiness_evidence_enabled": ParameterValue(
                    LaunchConfiguration("handler_readiness_evidence_enabled"), value_type=bool
                ),
                "handler_readiness_only": ParameterValue(
                    LaunchConfiguration("handler_readiness_only"), value_type=bool
                ),
                "handler_scenario_purpose": LaunchConfiguration("handler_scenario_purpose"),
                "frozen_c6_replay_enabled": ParameterValue(
                    LaunchConfiguration("frozen_c6_replay_enabled"), value_type=bool
                ),
                "frozen_c6_exact_inclusion_path": LaunchConfiguration(
                    "frozen_c6_exact_inclusion_path"
                ),
                "frozen_c6_simple_reward_path": LaunchConfiguration(
                    "frozen_c6_simple_reward_path"
                ),
                "frozen_c6_project_root": LaunchConfiguration("frozen_c6_project_root"),
                "online_replay_fraction": ParameterValue(
                    LaunchConfiguration("online_replay_fraction"), value_type=float),
                "allow_legacy_pose_transfer": ParameterValue(
                    LaunchConfiguration("allow_legacy_pose_transfer"), value_type=bool),
            },
        ],
        output="screen",
        emulate_tty=True,
    )

    terminal_authority = Node(
        package="qbot2e_sim",
        executable="terminal_authority_node.py",
        name="qbot_terminal_authority",
        parameters=[{"world_name": "lab", "use_sim_time": False}],
        output="screen",
        emulate_tty=True,
    )

    # This is deliberately a separate, read-only desktop process.  It tails
    # the trainer CSVs and has no ROS publishers, services, or control path.
    # Keeping it outside the trainer means closing its window cannot stop or
    # alter a training run.
    # This is a desktop CSV reader, not a ROS node.  Execute it directly so
    # launch does not append ROS remapping arguments to its argparse CLI.
    training_observer = ExecuteProcess(
        cmd=[
            PathJoinSubstitution([package_prefix, "lib", "qbot2e_sim", "tld3_training_observer.py"]),
            "--data-dir",
            LaunchConfiguration("metrics_directory"),
            "--refresh-seconds",
            LaunchConfiguration("training_observer_refresh_seconds"),
        ],
        output="screen",
        emulate_tty=True,
        condition=IfCondition(LaunchConfiguration("training_observer_enabled")),
    )

    delayed_trainer = TimerAction(
        period=8.0,
        actions=[
            LogInfo(
                msg="[TRAINING] Starting cumulative TLD3 trainer at 15 Hz."
            ),
            trainer,
        ],
    )

    delayed_training_observer = TimerAction(
        period=10.0,
        actions=[
            LogInfo(
                msg=(
                    "[TRAINING] Starting the read-only live training observer. "
                    "Close its window freely; training will continue."
                )
            ),
            training_observer,
        ],
        condition=IfCondition(LaunchConfiguration("training_observer_enabled")),
    )

    return LaunchDescription(
        [
            OpaqueFunction(function=acquire_sim09_lock),
            DeclareLaunchArgument(
                "world",
                default_value=PathJoinSubstitution([package_share, "worlds", "lab_training.sdf"]),
                description="Path to the Gazebo world SDF file.",
            ),
            DeclareLaunchArgument(
                "gui",
                default_value="true",
                description="Start Gazebo GUI; use false for a controlled headless smoke test.",
            ),
            DeclareLaunchArgument(
                "gui_config",
                default_value=PathJoinSubstitution([package_share, "gui", "teleop.config"]),
                description="Gazebo GUI configuration; loads the stock Harmonic Teleop plugin when gui:=true.",
            ),
            DeclareLaunchArgument(
                "maximum_episodes",
                default_value="10000",
                description="Hard episode cap; environment-step budget is the primary cap.",
            ),
            DeclareLaunchArgument(
                "maximum_environment_steps",
                default_value="500000",
                description="Primary training budget. Training stops after the current episode once reached.",
            ),
            DeclareLaunchArgument(
                "resume_training",
                default_value="false",
                description="Resume only a checkpoint with the active reward contract.",
            ),
            DeclareLaunchArgument(
                "resume_replay_mode",
                default_value="fresh",
                description="Use fresh replay after reward changes, or restore old replay explicitly.",
            ),
            DeclareLaunchArgument(
                "metrics_directory",
                default_value="~/.ros/qbot2e_tld3/sim09_threshold_laser_v2",
                description="Metrics and optional additive ledger directory for this run.",
            ),
            DeclareLaunchArgument(
                "training_observer_enabled",
                default_value="true",
                description=(
                    "Automatically open the independent, read-only live training "
                    "observer. Set false for headless or unattended runs."
                ),
            ),
            DeclareLaunchArgument(
                "training_observer_refresh_seconds",
                default_value="3.0",
                description="CSV polling period for the live training observer.",
            ),
            DeclareLaunchArgument("checkpoint_path", default_value="~/.ros/qbot2e_tld3/sim09_threshold_laser_v2/simulation_09_latest.pt"),
            DeclareLaunchArgument("training_replay_path", default_value="~/.ros/qbot2e_tld3/sim09_threshold_laser_v2/simulation_09_replay.npz"),
            DeclareLaunchArgument("resume_checkpoint_path", default_value="~/.ros/qbot2e_tld3/sim09_threshold_laser_v2/simulation_09_latest.pt"),
            DeclareLaunchArgument("resume_replay_path", default_value="~/.ros/qbot2e_tld3/sim09_threshold_laser_v2/simulation_09_replay.npz"),
            DeclareLaunchArgument("persist_training_state", default_value="true", description="Persist checkpoint/replay at normal trainer milestones."),
            DeclareLaunchArgument("allow_checkpoint_overwrite_on_fresh_run", default_value="false", description="Explicitly permit a fresh run to replace an existing checkpoint target."),
            DeclareLaunchArgument(
                "frozen_c6_replay_enabled",
                default_value="false",
                description="Use immutable H9 replay with derived rewards matching the active reward version.",
            ),
            DeclareLaunchArgument(
                "frozen_c6_exact_inclusion_path",
                default_value="",
                description="Required exact_inclusion.jsonl when frozen_c6_replay_enabled:=true.",
            ),
            DeclareLaunchArgument(
                "frozen_c6_simple_reward_path",
                default_value="",
                description="Required version-matched derived reward JSONL when frozen C6 replay is enabled.",
            ),
            DeclareLaunchArgument(
                "frozen_c6_project_root",
                default_value="",
                description="Project root that anchors immutable C6 source Level-A references.",
            ),
            DeclareLaunchArgument("online_replay_fraction", default_value="0.60",
                description="Target fraction of optimizer draws from current live exploration transitions."),
            DeclareLaunchArgument("allow_legacy_pose_transfer", default_value="false",
                description="Explicitly label a checkpoint from a different pose source as a transfer; online replay must be fresh."),
            DeclareLaunchArgument(
                "unified_ledger_enabled",
                default_value="false",
                description="Enable additive Level-A JSONL ledger capture for this scoped run.",
            ),
            DeclareLaunchArgument(
                "unified_ledger_path",
                default_value="",
                description="Optional explicit Level-A JSONL path; empty stores beneath metrics_directory.",
            ),
            DeclareLaunchArgument(
                "approved_scenario_manifest",
                default_value="",
                description="Required only with unified_ledger_enabled:=true; exact S8 manifest mapping runtime source scenario IDs to immutable IDs.",
            ),
            DeclareLaunchArgument(
                "fixed_s8_scenario_instance_id",
                default_value="",
                description="Optional approved S8 instance ID; empty preserves the normal Sim09 sampler.",
            ),
            DeclareLaunchArgument(
                "fixed_s8_manifest",
                default_value="",
                description="Approved S8 scenario_manifest.jsonl required in fixed-S8 mode.",
            ),
            DeclareLaunchArgument(
                "fixed_s8_materialization_index",
                default_value="",
                description="S8 materialization_index.json required in fixed-S8 mode.",
            ),
            DeclareLaunchArgument(
                "fixed_s8_handoff_index",
                default_value="",
                description="Approved S8 handoff index required by handler reset authority.",
            ),
            DeclareLaunchArgument(
                "approved_pool_enabled",
                default_value="true",
                description=(
                    "Select one certified TRAIN_POOL scenario through ScenarioManager; "
                    "the launch world must be its immutable materialized world."
                ),
            ),
            DeclareLaunchArgument(
                "obstacle_count_schedule_enabled", default_value="false",
                description="Use the user-approved 3000/23000 environment-transition obstacle-count schedule.",
            ),
            DeclareLaunchArgument(
                "approved_pool_manifest",
                default_value="",
                description="Approved scenario_manifest.jsonl for catalog-based training selection.",
            ),
            DeclareLaunchArgument(
                "approved_pool_materialization_index",
                default_value="",
                description="Approved materialization_index.json for catalog-based training selection.",
            ),
            DeclareLaunchArgument(
                "approved_pool_recovery_selection_path",
                default_value="",
                description="Latest recorded pool draw receipt for resuming scenario rotation beyond checkpoint state.",
            ),
            DeclareLaunchArgument(
                "approved_pool_transfer_mode",
                default_value="false",
                description=(
                    "Start a new approved-pool catalog with fresh online replay from checkpoint weights; "
                    "discard old catalog rotation state."
                ),
            ),
            DeclareLaunchArgument(
                "runtime_preflight_only",
                default_value="false",
                description="Validate runtime wiring without scheduling resets, actions, replay, or training.",
            ),
            DeclareLaunchArgument(
                "fixed_s8_use_loaded_world_for_first_episode",
                default_value="false",
                description="Use the freshly loaded certified world for fixed-S8 episode one without rewinding simulation time.",
            ),
            DeclareLaunchArgument(
                "handler_reset_authority_enabled",
                default_value="false",
                description="Delegate fixed-S8 reset and readiness to the single Scenario Handler adapter.",
            ),
            DeclareLaunchArgument(
                "handler_readiness_evidence_enabled",
                default_value="false",
                description="Require reset-generation-bound odometry and goal-aware observation evidence.",
            ),
            DeclareLaunchArgument(
                "handler_readiness_only",
                default_value="false",
                description="Stop after ScenarioReady without starting an episode or issuing an action.",
            ),
            DeclareLaunchArgument(
                "handler_scenario_purpose",
                default_value="PILOT",
                description="PILOT normally; EVAL/INFERENCE are accepted only in readiness-only mode.",
            ),
            DeclareLaunchArgument("curriculum_enabled", default_value="true",
                description="Requires validated difficulty labels; false allows explicit unranked pool tests."),
            DeclareLaunchArgument("capture_enabled", default_value="false"),
            DeclareLaunchArgument("capture_directory", default_value=""),
            SetEnvironmentVariable(name="GZ_SIM_RESOURCE_PATH", value=models_path),
            # The GUI config uses the stock Teleop plugin plus our passive
            # observer.  Plugin libraries are under the ament prefix, not
            # under the package-share directory used for worlds and configs.
            SetEnvironmentVariable(name="GZ_GUI_PLUGIN_PATH", value=gui_plugin_path),
            OpaqueFunction(function=prepare_contact_world),
            gazebo,
            parameter_bridge,
            image_bridge,
            observation,
            terminal_authority,
            capture,
            delayed_trainer,
            delayed_training_observer,
        ]
    )
