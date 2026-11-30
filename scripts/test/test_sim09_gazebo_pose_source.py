"""Check the approved live world-pose source without changing O=22 semantics."""
import math
import threading
import time
from collections import deque
from types import SimpleNamespace as NS

import pytest

from core.observation import QbotObservationNode
from core.observation import DepthPoseSync
from core.episode_manager import TLD3EpisodeManager


def pose_node(*, stale=False):
    yaw = 2.392
    robot = NS(name="qbot2e", position=NS(x=-1.784005, y=-0.771642),
               orientation=NS(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2)))
    now_ns = time.monotonic_ns()
    return NS(_use_gazebo_world_pose=True, _physical_scenario=NS(initial_yaw=-0.295352429),
              _gazebo_pose_condition=threading.Condition(),
              _latest_gazebo_pose_vector=NS(pose=[robot]),
              _latest_gazebo_pose_receipt_ns=now_ns - (1_000_000_000 if stale else 0),
              _reset_requested_at=(now_ns - 2_000_000_000) / 1_000_000_000,
              _maximum_gazebo_pose_age_s=0.5, _robot_entity_name="qbot2e",
              _spawn_x=0.0, _spawn_y=0.0)


def test_world_pose_maps_back_to_same_physical_robot_and_goal_distance():
    node = pose_node()
    local = TLD3EpisodeManager._episode_local_pose(node)
    assert local is not None
    world = TLD3EpisodeManager._episode_local_to_world(node, local[0], local[1])
    assert world == pytest.approx((-1.784005, -0.771642))
    observer = NS(_use_gazebo_world_pose=True, _gazebo_robot_x=world[0],
                  _gazebo_robot_y=world[1], _gazebo_robot_yaw=2.392)
    x, y, _ = QbotObservationNode._episode_local_robot_pose(observer)
    assert math.dist((x, y), (-1.75172302, -0.381491054)) == pytest.approx(0.39148, abs=0.001)


def test_stale_or_pre_reset_gazebo_pose_is_not_used():
    assert TLD3EpisodeManager._episode_local_pose(pose_node(stale=True)) is None
    node = pose_node()
    node._reset_requested_at = time.monotonic() + 1.0
    assert TLD3EpisodeManager._episode_local_pose(node) is None


def test_depth_clock_regression_clears_old_epoch_even_with_unchanged_origin():
    sync = DepthPoseSync()
    sync.add(10_000_000_000, 0, 0, 0, time.monotonic())
    frames = deque([(10_000_000_000, object(), object(), time.monotonic())])
    node = NS(get_clock=lambda: NS(now=lambda: NS(nanoseconds=1_000_000_000)),
              _last_depth_clock_ns=10_000_000_000,
              _last_accepted_depth_stamp_ns=9_999_000_000,
              _last_published_depth_stamp_ns=9_999_000_000,
              _pending_depth_frames=frames, _depth_pose_sync=sync,
              _maximum_depth_clock_lead_ns=250_000_000,
              _decode_depth_image=lambda _: (_ for _ in ()).throw(ValueError("stop after epoch check")),
              _depth_rejected_count=0, _log=lambda *args: None,
              _log_exception=lambda *args: None)
    QbotObservationNode._on_depth(node, NS(header=NS(stamp=NS(sec=1, nanosec=0))))
    assert node._last_accepted_depth_stamp_ns is None
    assert node._last_published_depth_stamp_ns is None
    assert not frames
    assert sync.match(10_000_000_000, now=time.monotonic(), maximum_age_s=1) is None


def test_goal_publication_keeps_original_local_interface_and_adds_world_goal():
    local, world = [], []
    node = NS(_goal_publisher=NS(publish=local.append), _world_goal_publisher=NS(publish=world.append),
              _physical_scenario=NS(goal_x=-1.75, goal_y=-0.38), _log=lambda *args: None)
    TLD3EpisodeManager._publish_goal(node, NS(goal_x=-1.56, goal_y=-0.87))
    assert (local[0].x, local[0].y) == (-1.56, -0.87)
    assert (world[0].x, world[0].y) == (-1.75, -0.38)


def test_world_pose_reset_publishes_references_before_waiting_for_observation():
    now = time.monotonic()
    events = []
    node = NS(_maximum_episodes=0, _episode_id=0, _episode_active=False,
              _reset_pending=True, _settle_deadline=now - 0.5,
              _latest_odom_receipt=now, _reset_requested_at=now - 1.0,
              _latest_observation_receipt=None, _latest_observation=None,
              _use_gazebo_world_pose=True, _odom_x=1.0, _odom_y=2.0, _odom_yaw=0.3,
              _odom_origin_x=None, _odom_origin_y=None, _odom_origin_yaw=None,
              _current_scenario=NS(goal_x=1.0, goal_y=0.0),
              _log=lambda *args: None, _periodic_reset_wait=lambda message: events.append(message),
              _publish_odom_origin=lambda: events.append("origin"),
              _publish_goal=lambda scenario: events.append("goal"),
              _record_handler_goal=lambda scenario, stamp: events.append("gate"))
    TLD3EpisodeManager._housekeeping(node)
    assert events == ["origin", "goal", "gate"]
