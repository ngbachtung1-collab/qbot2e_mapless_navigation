"""Collision and invalid-observation behavior shared by baseline controllers."""
from types import SimpleNamespace

import pytest

from core.controllers import APFController, DWAController


@pytest.mark.parametrize("controller", [APFController, DWAController])
def test_collision_stops_once_and_schedules_shutdown(controller):
    commands, timers, errors = [], [], []
    fake = SimpleNamespace(
        _collision_terminated=False,
        _publisher=SimpleNamespace(publish=commands.append),
        get_logger=lambda: SimpleNamespace(fatal=errors.append),
        create_timer=lambda delay, callback: timers.append((delay, callback)) or "timer",
        _shutdown_after_collision=lambda: None,
    )
    fake._publish_stop = lambda: controller._publish_stop(fake)
    controller._on_contact(fake, SimpleNamespace(contacts=[]))
    assert not commands and not timers
    contact = SimpleNamespace(collision1=SimpleNamespace(name="robot"), collision2=SimpleNamespace(name="wall"))
    controller._on_contact(fake, SimpleNamespace(contacts=[contact]))
    controller._on_contact(fake, SimpleNamespace(contacts=[contact]))
    assert fake._collision_terminated and len(commands) == len(timers) == len(errors) == 1
    assert commands[0].linear.x == commands[0].angular.z == 0.0
    assert timers[0][0] == 0.10 and fake._shutdown_timer == "timer"


@pytest.mark.parametrize("controller", [APFController, DWAController])
def test_invalid_observation_stops_and_reports_error(controller):
    commands, errors = [], []
    def reject(_):
        raise ValueError("invalid observation")
    fake = SimpleNamespace(
        _on_observation=reject,
        _publisher=SimpleNamespace(publish=commands.append),
        get_logger=lambda: SimpleNamespace(error=errors.append),
    )
    fake._publish_stop = lambda: controller._publish_stop(fake)
    controller._on_observation_guarded(fake, object())
    assert len(commands) == len(errors) == 1
    assert commands[0].linear.x == commands[0].angular.z == 0.0
    assert "ValueError: invalid observation" in errors[0]
