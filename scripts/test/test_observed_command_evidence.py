from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from observed_command_evidence import ObservedCommandTracker
from teleop_preflight_recorder import EventValidationError


def payload(sequence: int, stamp: int, linear: float = 0.0, angular: float = 0.0) -> str:
    return (f'{{"command_seq":{sequence},"clock_domain":"STEADY_MONOTONIC_NS",'
            f'"timestamp_ns":{stamp},"linear_x_mps":{linear},'
            f'"angular_z_radps":{angular}}}')


def test_tracker_builds_stable_traceable_reference():
    evidence = ObservedCommandTracker().accept(payload(4, 123))
    assert evidence.ref == (
        "gz-observed:/qbot2e/teleop_observed_commands@123#command_seq=4")
    assert evidence.sequence == 4
    assert evidence.linear_x_mps == 0.0


def test_tracker_rejects_repeated_or_reordered_evidence():
    tracker = ObservedCommandTracker()
    tracker.accept(payload(4, 123))
    with pytest.raises(EventValidationError, match="nonmonotonic"):
        tracker.accept(payload(4, 124))
