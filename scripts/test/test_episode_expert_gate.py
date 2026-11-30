from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.expert_collection import EpisodeExpertGate


def event(sequence: int, kind: str, key: str, stamp: int):
    return {"event_seq": sequence, "event": kind, "key": key,
            "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": stamp}


def test_key_release_prevents_every_later_expert_interval():
    gate = EpisodeExpertGate()
    gate.accept_event(event(1, "KEYDOWN", "W", 10))
    accepted = gate.authorize_interval(start_stamp_ns=11, end_stamp_ns=12)
    assert accepted.accepted is True
    assert accepted.key_gate.ref == "teleop-event:1@10"
    gate.accept_event(event(2, "KEYUP", "W", 13))
    for start in (14, 100, 10_000):
        rejected = gate.authorize_interval(start_stamp_ns=start, end_stamp_ns=start + 1)
        assert rejected.accepted is False
        assert rejected.reason == "NO_HELD_MOVEMENT_KEY"


def test_focus_loss_disarms_until_a_new_physical_keydown():
    gate = EpisodeExpertGate()
    gate.accept_event(event(1, "KEYDOWN", "A", 10))
    gate.accept_event(event(2, "FOCUS_LOST", "", 11))
    rejected = gate.authorize_interval(start_stamp_ns=12, end_stamp_ns=13)
    assert rejected.accepted is False
    assert rejected.reason == "FOCUS_LOST_DISARMED"
    # The delayed physical release cannot re-arm the gate.
    gate.accept_event(event(3, "KEYUP", "A", 14))
    assert gate.authorize_interval(start_stamp_ns=15, end_stamp_ns=16).accepted is False
    gate.accept_event(event(4, "KEYDOWN", "A", 17))
    assert gate.authorize_interval(start_stamp_ns=18, end_stamp_ns=19).accepted is True


def test_nonmovement_key_never_authorizes_planar_expert_action():
    gate = EpisodeExpertGate()
    gate.accept_event(event(1, "KEYDOWN", "Q", 10))
    decision = gate.authorize_interval(start_stamp_ns=11, end_stamp_ns=12)
    assert decision.accepted is False
    assert decision.key_gate is None
