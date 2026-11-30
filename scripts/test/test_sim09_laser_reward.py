import math
from types import SimpleNamespace

import pytest

from laser_distance import LaserBuffer, extract_laser_minimum
from sim09_step_evaluator import evaluate_sim09_step
from tld3_training_core import RewardConfig, compute_reward


def scan(stamp_ns, ranges, *, angle_min=-math.pi / 2, angle_max=math.pi / 2):
    return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(
        sec=stamp_ns // 10**9, nanosec=stamp_ns % 10**9)),
        range_min=0.08, range_max=6.0, ranges=ranges + [float('inf')] * (360 - len(ranges)),
        angle_min=angle_min, angle_max=angle_max, angle_increment=math.pi / 359)


def test_scan_validity_and_epoch_reset():
    assert extract_laser_minimum(scan(10**9, [])).status == 'no_hit'
    assert extract_laser_minimum(scan(10**9, [float('nan')] * 360)).status == 'invalid'
    assert extract_laser_minimum(scan(10**9, [float('nan'), 0.19, 1.0])).minimum_range_m == 0.19
    assert extract_laser_minimum(scan(10**9, [float('nan'), float('inf')])).status == 'invalid'
    assert not extract_laser_minimum(scan(10**9, [0.1], angle_min=0.0)).valid
    assert not extract_laser_minimum(scan(10**9, [0.1] * 361)).valid
    buffer = LaserBuffer(0.15)
    buffer.add(scan(10**9, [float('inf'), 0.5]))
    assert buffer.match(1_100_000_000).minimum_range_m == 0.5
    diagnostic = buffer.diagnostic(1_100_000_000)
    assert diagnostic['observation_stamp_ns'] == 1_100_000_000
    assert diagnostic['recent_scans'][-1]['stamp_ns'] == 1_000_000_000
    assert diagnostic['tolerance_ns'] == 150_000_000
    assert buffer.match(1_200_000_000) is None
    assert buffer.match(999_999_999) is None
    buffer.add(scan(1_050_000_000, [float('nan')] * 360))
    assert buffer.match(1_100_000_000) is None
    buffer.reset(minimum_stamp_ns=1_500_000_000)
    buffer.add(scan(1_000_000_000, [2.0]))
    assert buffer.match(1_000_000_000) is None
    buffer.reset()
    buffer.add(scan(2_000_000_000, [1.0]))
    buffer.add(scan(1_000_000_000, [2.0]))
    assert buffer.match(2_000_000_000) is None


@pytest.mark.parametrize('previous,current,distance,collision,expected', [
    (1.0, .96, .3, False, .6),
    (1.0, .96, .29, False, -.4),
    (1.0, .96, .29, True, -20.4),
    (1.0, 1.03, .3, False, -.45),
])
def test_additive_reward(previous, current, distance, collision, expected):
    result = compute_reward(previous_goal_distance_m=previous, current_goal_distance_m=current,
        success=False, collision=collision, timeout=False, nearest_laser_distance_m=distance,
        config=RewardConfig(reward_mode='sim09_threshold_laser_v2'))
    assert result.total == pytest.approx(expected)
    assert result.total == pytest.approx(result.goal + result.collision + result.progress + result.proximity)


def test_terminal_precedence_and_missing_data():
    config = RewardConfig(reward_mode='sim09_threshold_laser_v2')
    args = dict(previous_goal_distance_m=.17, current_goal_distance_m=.15, config=config,
                nearest_laser_distance_m=.19)
    result = compute_reward(**args, success=True, collision=True, timeout=False)
    assert (result.goal, result.collision, result.proximity) == (0, -20, -1)
    result = compute_reward(**{**args, 'nearest_laser_distance_m': .3}, success=True, collision=False, timeout=False)
    assert result.total == pytest.approx(30.3)
    for terminal in ((False, False, False), (True, False, False), (False, True, False), (False, False, True)):
        with pytest.raises(ValueError):
            compute_reward(**{**args, 'nearest_laser_distance_m': None},
                           success=terminal[0], collision=terminal[1], timeout=terminal[2])


def test_timeout_is_truncated_and_scale_applies_after_sum():
    result = evaluate_sim09_step(previous_goal_distance_m=1.0, current_goal_distance_m=.95,
        collision=False, goal_threshold_m=.15, episode_step_limit=True, environment_step_limit=False,
        reward_config=RewardConfig(reward_mode='sim09_threshold_laser_v2'),
        previous_dynamic_distance_m=None, current_dynamic_distance_m=None, step_penalty=0,
        reward_scale=2, nearest_depth_normalized=.5, depth_near_range_m=.15,
        depth_far_range_m=6, static_collision_distance_m=.15, static_safe_distance_m=.85,
        static_proximity_max_penalty=0, nearest_laser_distance_m=.19,
        laser_stamp_ns=1000000000, laser_status='hit')
    row = result.recorder_result(1_050_000_000)
    assert row['truncated'] and not row['terminated']
    assert row['reward_total'] == pytest.approx(-.5)
    assert row['reward_components']['distance'] == -1
    assert row['reward_components']['laser_status'] == 'hit'
    assert row['reward_components']['laser_threshold_m'] == 0.30


@pytest.mark.parametrize('distance,collision,expected', [
    (.399, False, -5.0), (.400, False, 0.0), (.401, False, 0.0), (.2, True, -25.0),
])
def test_v3_obstacle_penalty_and_boundary(distance, collision, expected):
    config = RewardConfig(reward_mode='sim09_threshold_laser_v3',
                          laser_critical_distance_m=.4, laser_maximum_penalty=5.)
    result = compute_reward(previous_goal_distance_m=1., current_goal_distance_m=1.,
        success=False, collision=collision, timeout=False, nearest_laser_distance_m=distance,
        config=config)
    assert result.total == pytest.approx(expected)


def test_v3_recorder_records_configured_threshold():
    result = evaluate_sim09_step(previous_goal_distance_m=1., current_goal_distance_m=1.,
        collision=False, goal_threshold_m=.15, episode_step_limit=False, environment_step_limit=False,
        reward_config=RewardConfig(reward_mode='sim09_threshold_laser_v3',
                                   laser_critical_distance_m=.4, laser_maximum_penalty=5.),
        previous_dynamic_distance_m=None, current_dynamic_distance_m=None, step_penalty=0.,
        reward_scale=1., nearest_depth_normalized=.5, depth_near_range_m=.15,
        depth_far_range_m=6., static_collision_distance_m=.15, static_safe_distance_m=.85,
        static_proximity_max_penalty=0., nearest_laser_distance_m=.39,
        laser_stamp_ns=1_000_000_000, laser_status='hit')
    row = result.recorder_result(1_050_000_000)
    assert row['reward_components']['laser_threshold_m'] == .4
    assert row['reward_components']['static_proximity'] == -5.
