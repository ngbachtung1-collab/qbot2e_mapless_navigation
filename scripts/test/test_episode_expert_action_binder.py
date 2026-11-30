from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from episode_expert_action_binder import EpisodeExpertActionBinder
from episode_handler_runtime import EpisodeHandler, ObservationEvidence
from scenario_handler_runtime import ScenarioReady


def ready():
    return ScenarioReady("request", "SCN", "hash", 3, "lab", (0, 0, 0), (1, 1),
                         True, True, True, True, "epoch", 1, "fixture")


def observation(number):
    return ObservationEvidence(f"obs-{number}", number, number, "epoch", (0.0,) * 22, f"depth-{number}")


def key(sequence, kind, name, stamp):
    return (f'{{"event_seq":{sequence},"event":"{kind}","key":"{name}",'
            f'"clock_domain":"STEADY_MONOTONIC_NS","timestamp_ns":{stamp}}}')


def command(sequence, stamp, linear=0.5, angular=0.0):
    return (f'{{"command_seq":{sequence},"clock_domain":"STEADY_MONOTONIC_NS",'
            f'"timestamp_ns":{stamp},"linear_x_mps":{linear},'
            f'"angular_z_radps":{angular}}}')


def handler(tmp_path, run):
    value = EpisodeHandler(tmp_path)
    value.accept_ready(ready(), "EXPERT", run)
    value.add_initial_observation(observation(1))
    return value


def test_keyup_rejects_later_observed_motion_without_opening_ticket(tmp_path):
    value = handler(tmp_path, "keyup")
    binder = EpisodeExpertActionBinder(value)
    binder.accept_key_payload(key(1, "KEYDOWN", "W", 10))
    first = binder.bind_command_payload(
        command(1, 12), requested=(0.5, 0.0), start_stamp_ns=11, end_stamp_ns=13)
    assert first.accepted is True
    value.complete_action(observation(14), reward_total=0.0, reward_components={})
    binder.accept_key_payload(key(2, "KEYUP", "W", 15))
    later = binder.bind_command_payload(
        command(2, 17), requested=(0.5, 0.0), start_stamp_ns=16, end_stamp_ns=18)
    assert later.accepted is False
    assert later.reason == "NO_HELD_MOVEMENT_KEY"
    assert value._pending is None


def test_focus_loss_stop_command_cannot_become_expert_ticket(tmp_path):
    value = handler(tmp_path, "focus")
    binder = EpisodeExpertActionBinder(value)
    binder.accept_key_payload(key(1, "KEYDOWN", "A", 10))
    binder.accept_key_payload(key(2, "FOCUS_LOST", "", 11))
    result = binder.bind_command_payload(
        command(1, 13, 0.0, 0.0), requested=(0.0, 0.0),
        start_stamp_ns=12, end_stamp_ns=14)
    assert result.accepted is False
    assert result.reason == "FOCUS_LOST_DISARMED"
    assert value._pending is None
