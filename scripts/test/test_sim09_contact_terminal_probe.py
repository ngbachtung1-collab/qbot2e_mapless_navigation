from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from sim09_contact_terminal_probe import (
    is_contact_terminal,
    is_episode_started,
    pose_vector_request,
)


def test_probe_only_acts_on_an_active_episode_and_contact_terminal():
    assert not is_episode_started("handler_readiness_complete no_episode_started")
    assert is_episode_started("episode_started episode=1 scenario=CAND_example")
    assert is_episode_started('{"event":"EPISODE_START"}')
    assert not is_contact_terminal("episode_ended episode=1 outcome=collision reason=boundary:north")
    assert is_contact_terminal(
        "episode_ended episode=1 outcome=collision reason=contact:O01::geometry::component_1_collision"
    )
    assert is_contact_terminal('{"terminal_reason":"COLLISION"}')


def test_probe_builds_a_single_pose_vector_transaction():
    request = pose_vector_request("qbot2e", 1.25, -1.21, 0.01, 0.0)
    assert request.count("pose:") == 1
    assert 'name: "qbot2e"' in request
    assert "position: { x: 1.250000000 y: -1.210000000 z: 0.010000000 }" in request


def test_probe_uses_sensor_qos_for_best_effort_gazebo_contacts():
    source = (ROOT / "scripts/test" / "sim09_contact_terminal_probe.py").read_text(encoding="utf-8")
    assert "qos_profile_sensor_data" in source
    assert 'self._finish("FAIL_NONCONTACT_TERMINAL")' in source
    assert 'f"/world/{self._world}/pose/info"' in source
    assert "dynamic_command_speed_mps" in source
    assert "dynamic_command_rate_hz" in source
    assert "self._command_pub.publish(command)" in source
