from pathlib import Path
import ast


ROOT = Path(__file__).resolve().parents[2]


def readiness_source():
    source = (ROOT / "core/episode_manager.py").read_text()
    tree = ast.parse(source)
    names = {"HandlerReadinessSmoke", "_stamp_ns", "_yaw", "handler_readiness_main"}
    parts = [ast.get_source_segment(source, node) for node in tree.body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    assert len(parts) == len(names)
    return "\n".join(parts)


def test_smoke_launch_is_inert_and_has_no_collection_or_control_nodes():
    text = (ROOT / "launch/lab_qbot2e_handler_readiness_smoke.launch.py").read_text()
    assert '"readiness_smoke_enabled", default_value="false"' in text
    assert 'executable="handler_readiness_smoke.py"' in text
    assert 'SetEnvironmentVariable("GZ_GUI_PLUGIN_PATH"' in text
    for forbidden in ("tld3_train", "tld3_actor", "raw_depth_capture", "expert_recorder"):
        assert forbidden not in text
    assert 'executable="teleop_' not in text


def test_probe_never_publishes_cmd_vel():
    text = readiness_source()
    assert '"/cmd_vel"' not in text
    assert "PASS_NO_MOTION_EPISODE_LIFECYCLE" in text
    assert "EpisodeState.WAIT_FRESH_OBSERVATION" in text
    assert "EpisodeState.RUNNING" in text
    assert "EpisodeState.CLOSED" in text
    assert 'self._episode.abort("NO_MOTION_SMOKE_COMPLETE")' in text
    assert 'self._episode.accept_ready(token, "PILOT"' in text
    assert "require_contact_system=True" in text


def test_opt_in_command_passive_expert_session_path_exists():
    source = (ROOT / "launch/lab_qbot2e_expert_session.launch.py").read_text()
    readiness = (ROOT / "launch/lab_qbot2e_handler_readiness_smoke.launch.py").read_text()
    probe = readiness_source()
    assert 'DeclareLaunchArgument("expert_session_enabled", default_value="false"' in source
    assert '"collection_session_mode": "true"' in source
    assert '"record_enabled": LaunchConfiguration("expert_session_enabled")' in source
    assert 'self._collection_controller_source' in probe
    assert '"collection_controller_source": "EXPERT"' in source
    assert '"FREE_EXPLORE"' in probe
    assert "motion_commands_published" in probe
    assert '"accepted_depth_topic": "/qbot2e/depth/observation_source"' in readiness
    assert '"near_range_m": 0.15' in readiness
    assert '"far_range_m": 6.0' in readiness


def test_expert_session_reuses_existing_gui_teleop_configuration():
    source = (ROOT / "launch/lab_qbot2e_expert_session.launch.py").read_text()
    assert 'DeclareLaunchArgument("gui", default_value="true"' in source
    assert '"gui": LaunchConfiguration("gui")' in source
    assert '"gui_config": LaunchConfiguration("gui_config")' in source
    assert '"completion_receipt_path": LaunchConfiguration("completion_receipt_path")' in source
    assert '"reset_generation": LaunchConfiguration("reset_generation")' in source
    assert '"clock_epoch_id": LaunchConfiguration("clock_epoch_id")' in source
