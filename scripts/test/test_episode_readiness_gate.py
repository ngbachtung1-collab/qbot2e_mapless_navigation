from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from episode_readiness_gate import EpisodeReadinessGate, ObservationSample, OdomSample, ReadinessGateError


def _gate():
    gate = EpisodeReadinessGate(odom_tolerance_m=.2, yaw_tolerance_rad=.25, goal_distance_tolerance_m=.35)
    gate.arm(reset_generation=2, clock_epoch_id="reset-2", armed_at_ns=100)
    return gate


def test_gate_accepts_epoch_local_fresh_goal_aware_evidence():
    gate = _gate()
    gate.observe_odom(OdomSample(4, 101, 3, 4, .2))
    gate.publish_goal(1, 1, 102)
    gate.observe_odom(OdomSample(5, 103, 3.01, 4.01, .21))
    gate.observe_observation(ObservationSample(6, 104, 22, 2**.5, "depth-6"))
    evidence = gate.evidence()
    assert evidence["reset_generation"] == 2
    assert evidence["observation_source_stamp_ns"] == 6


def test_settled_handler_origin_replaces_early_reset_sample_but_remains_fixed_after_goal():
    gate = _gate()
    gate.observe_odom(OdomSample(1, 101, 2, 2, 1))
    gate.observe_odom(OdomSample(2, 102, 0, 0, 0))
    gate.set_origin_from_latest_odom()
    gate.publish_goal(1, 0, 103)
    gate.observe_odom(OdomSample(3, 104, 0.01, 0, 0))
    gate.observe_observation(ObservationSample(4, 105, 22, 1, None))
    assert gate.evidence()["robot_pose_verified"] is True
    with pytest.raises(ReadinessGateError, match="ORIGIN_ALREADY_BOUND"):
        gate.set_origin_from_latest_odom()
    gate.observe_odom(OdomSample(5, 106, .5, 0, 0))
    with pytest.raises(ReadinessGateError, match="ROBOT_NOT_SETTLED"):
        gate.evidence()


def test_gate_rejects_observation_from_before_goal_publication():
    gate = _gate()
    gate.observe_odom(OdomSample(4, 101, 0, 0, 0))
    gate.observe_observation(ObservationSample(5, 102, 22, 1.0, "depth"))
    gate.publish_goal(1, 0, 103)
    with pytest.raises(ReadinessGateError, match="WAITING_GOAL_AWARE"):
        gate.evidence()


def test_gate_does_not_compare_source_stamps_across_epochs():
    gate = _gate()
    gate.observe_odom(OdomSample(1, 101, 0, 0, 0))
    gate.publish_goal(1, 0, 102)
    gate.observe_observation(ObservationSample(1, 103, 22, 1, "depth"))
    assert gate.evidence()["source_stamp_rule"] == "RECORDED_WITHIN_EPOCH_NOT_COMPARED_ACROSS_EPOCHS"


def test_gate_rejects_observation_without_sensor_source_timestamp():
    gate = _gate()
    with pytest.raises(ReadinessGateError, match="INVALID_OBSERVATION_SOURCE_TIMESTAMP"):
        gate.observe_observation(ObservationSample(0, 104, 22, 1.0, None))
