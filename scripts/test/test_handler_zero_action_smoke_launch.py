from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_zero_action_launch_is_explicitly_armed_and_uses_existing_gui_observer():
    text = (ROOT / "launch/lab_qbot2e_handler_zero_action_smoke.launch.py").read_text()
    assert '"zero_action_smoke_enabled", default_value="false"' in text
    assert 'executable="handler_zero_action_smoke.py"' in text
    assert '"GZ_GUI_PLUGIN_PATH"' in text
    assert '"gui", "teleop.config"' in text
    for forbidden in ("tld3_train", "tld3_actor", "raw_depth_capture", "expert_recorder"):
        assert forbidden not in text


def test_zero_action_probe_is_one_zero_command_and_never_commits_transition():
    text = (ROOT / "scripts/test/handler_zero_action_smoke.py").read_text()
    assert 'create_publisher(Twist, "/cmd_vel"' in text
    assert '"/qbot2e/teleop_observed_commands"' in text
    assert "self._command_pub.publish(command)" in text
    assert 'requested=(0.0, 0.0)' in text
    assert "verify_action_consequence" in text
    assert "complete_action" not in text
    assert '"motion_commands_published": 1' in text
    assert '"PASS_ZERO_ACTION_CAUSALITY"' in text
