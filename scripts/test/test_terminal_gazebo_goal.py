from types import SimpleNamespace as NS

import pytest

from core.gazebo_interface import GazeboGoalObserver


def vector(robot=(0.0, 0.0), goal=(1.0, 0.0), sec=1, duplicate=False):
    poses = [NS(name="robot", position=NS(x=robot[0], y=robot[1])),
             NS(name="goal", position=NS(x=goal[0], y=goal[1]))]
    if duplicate:
        poses.append(poses[0])
    return NS(header=NS(stamp=NS(sec=sec, nsec=0)), pose=poses,
              SerializeToString=lambda: repr((robot, goal, sec)).encode())


def observer():
    return GazeboGoalObserver(episode_id=8, scenario_instance_id="scene",
                              robot_entity="robot", goal_entity="goal",
                              expected_goal_xy=(1.0, 0.0), goal_threshold_m=0.15,
                              goal_pose_tolerance_m=0.001, armed_at_monotonic_ns=10)


def test_goal_uses_robot_center_and_latches_source_evidence():
    g = observer()
    assert g.observe(vector(robot=(0.768, 0), sec=1), receipt_monotonic_ns=11) is None
    evidence = g.observe(vector(robot=(0.86, 0), sec=2), receipt_monotonic_ns=12)
    assert evidence is not None and evidence.episode_id == 8
    assert evidence.center_distance_m == pytest.approx(0.14)
    assert len(evidence.pose_sha256) == 64
    assert g.observe(vector(robot=(0.7, 0), sec=3), receipt_monotonic_ns=13) == evidence


def test_stale_wrong_goal_or_duplicate_entities_never_produce_evidence():
    g = observer()
    with pytest.raises(ValueError):
        g.observe(vector(robot=(0.9, 0)), receipt_monotonic_ns=10)
    with pytest.raises(ValueError):
        g.observe(vector(robot=(0.9, 0), goal=(2.0, 0)), receipt_monotonic_ns=11)
    with pytest.raises(ValueError):
        g.observe(vector(robot=(0.9, 0), duplicate=True), receipt_monotonic_ns=11)
    assert g.observe(vector(robot=(0.5, 0), sec=2), receipt_monotonic_ns=12) is None
    with pytest.raises(ValueError):
        g.observe(vector(robot=(0.9, 0), sec=2), receipt_monotonic_ns=13)
    assert g.evidence is None
