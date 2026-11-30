from pathlib import Path
from types import SimpleNamespace as NS
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dynamic_obstacle_evidence import DynamicPoseBuffer, box_clearance, validate_transition_evidence


def pose(name, x, y):
    return NS(name=name, position=NS(x=x, y=y), orientation=NS(x=0, y=0, z=0, w=1))


def poses(stamp_ns, robot_x, box_x):
    stamp = NS(sec=stamp_ns // 1_000_000_000, nsec=stamp_ns % 1_000_000_000)
    return NS(header=NS(stamp=stamp), pose=[pose("qbot2e", robot_x, 0), pose("O01", box_x, 0)])


def test_clearance_accounts_for_rotated_obstacle_and_robot_radius():
    assert box_clearance(robot_x=0, robot_y=0, robot_radius=0.175,
                         box_x=1, box_y=0, box_yaw=0,
                         box_size_x=0.5, box_size_y=0.5) == pytest.approx(0.575)
    assert box_clearance(robot_x=0, robot_y=0, robot_radius=0.175,
                         box_x=0.3, box_y=0, box_yaw=0,
                         box_size_x=0.5, box_size_y=0.5) == 0


def test_pose_buffer_uses_only_nonfuture_fresh_samples_and_obeys_epoch():
    buffer = DynamicPoseBuffer(robot_name="qbot2e", obstacle_name="O01", robot_radius_m=0.175,
                               box_size_x_m=0.5, box_size_y_m=0.5)
    first = buffer.add(poses(1_000_000_000, 0, 1))
    second = buffer.add(poses(1_100_000_000, 0, 0.9))
    assert buffer.match(1_050_000_000) == first
    assert buffer.match(1_150_000_000) == second
    assert buffer.match(1_251_000_000) is None
    buffer.reset(1_000_000_000, preserve_newer=True)
    assert buffer.match(1_050_000_000) is None
    assert buffer.match(1_150_000_000) == second
    assert buffer.add(poses(1_050_000_000, 0, 0.95)) is None


def test_transition_evidence_rejects_stale_or_wrong_observation_lineage():
    buffer = DynamicPoseBuffer(robot_name="qbot2e", obstacle_name="O01", robot_radius_m=0.175,
                               box_size_x_m=0.5, box_size_y_m=0.5)
    first = buffer.add(poses(1_000_000_000, 0, 1))
    second = buffer.add(poses(1_100_000_000, 0, 0.9))
    evidence = {"schema_version": "dynamic-obstacle-transition-evidence-1.0", "obstacle_id": "O01",
                "observation_t_source_stamp_ns": 1_050_000_000,
                "observation_tp1_source_stamp_ns": 1_150_000_000,
                "robot_radius_m": 0.175, "box_size_xy_m": [0.5, 0.5],
                "pose_t": first, "pose_tp1": second}
    validate_transition_evidence(evidence, 1_050_000_000, 1_150_000_000)
    with pytest.raises(ValueError, match="timestamps do not match"):
        validate_transition_evidence(evidence, 1_050_000_001, 1_150_000_000)
    evidence["pose_tp1"] = {**second, "source_stamp_ns": 1_151_000_000}
    with pytest.raises(ValueError, match="future-dated or stale"):
        validate_transition_evidence(evidence, 1_050_000_000, 1_150_000_000)


def test_shared_velocity_command_requires_connection_and_stops():
    from dynamic_obstacle_evidence import publish_dynamic_velocity

    class Publisher:
        connected = True
        sent = []
        def has_connections(self):
            return self.connected
        def publish(self, message):
            self.sent.append((message.linear.x, message.linear.y, message.linear.z))

    publisher = Publisher()
    make_twist = lambda: NS(linear=NS(x=0., y=0., z=0.))
    publish_dynamic_velocity(publisher, make_twist, [0.3, 0., 0.])
    publish_dynamic_velocity(publisher, make_twist, [0., 0., 0.])
    assert publisher.sent == [(0.3, 0., 0.), (0., 0., 0.)]
    publisher.connected = False
    with pytest.raises(RuntimeError, match='not connected'):
        publish_dynamic_velocity(publisher, make_twist, [0., 0., 0.])
    with pytest.raises(ValueError, match='invalid'):
        publish_dynamic_velocity(publisher, make_twist, [float('nan'), 0., 0.])
