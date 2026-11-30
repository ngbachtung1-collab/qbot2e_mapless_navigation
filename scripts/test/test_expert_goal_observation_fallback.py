import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expert_episode_lifecycle_node import GoalObservationFallback


def test_released_key_goal_observation_becomes_due_without_creating_tick():
    fallback = GoalObservationFallback(0.15, 0.25)
    fallback.observe(
        stamp_ns=200, goal_distance_m=0.04,
        minimum_stamp_ns=100, receipt_monotonic_ns=1_000_000_000)
    assert fallback.due(1_200_000_000) is None
    due = fallback.due(1_250_000_000)
    assert due is not None
    assert due["observation_tp1_source_stamp_ns"] == 200
    assert fallback.pending_step_id is None


def test_pending_expert_tick_keeps_closed_tick_authoritative():
    fallback = GoalObservationFallback(0.15, 0.25)
    fallback.accepted_tick(7)
    fallback.observe(
        stamp_ns=200, goal_distance_m=0.01,
        minimum_stamp_ns=100, receipt_monotonic_ns=1_000_000_000)
    # A still-pending tick blocks only briefly while its closed receipt has a
    # chance to arrive; it cannot suppress a physically confirmed goal forever.
    assert fallback.due(1_999_999_999) is None
    assert fallback.due(2_000_000_000) is not None
    fallback.reset()
    fallback.accepted_tick(7)
    fallback.observe(
        stamp_ns=200, goal_distance_m=0.01,
        minimum_stamp_ns=100, receipt_monotonic_ns=1_000_000_000)
    fallback.closed_tick(7)
    assert fallback.last_closed_step_id == 7
    assert fallback.due(2_000_000_000) is not None


def test_stale_or_outside_goal_observation_is_not_terminal():
    fallback = GoalObservationFallback(0.15, 0.0)
    fallback.observe(
        stamp_ns=100, goal_distance_m=0.01,
        minimum_stamp_ns=100, receipt_monotonic_ns=1)
    fallback.observe(
        stamp_ns=101, goal_distance_m=0.151,
        minimum_stamp_ns=100, receipt_monotonic_ns=2)
    assert fallback.due(10) is None


def test_late_accepted_tick_cannot_resurrect_already_closed_step():
    fallback = GoalObservationFallback(0.15, 0.0)
    fallback.closed_tick(9)
    fallback.accepted_tick(9)
    fallback.observe(
        stamp_ns=200, goal_distance_m=0.01,
        minimum_stamp_ns=100, receipt_monotonic_ns=1)
    assert fallback.pending_step_id is None
    assert fallback.due(1) is not None


def test_newer_closed_tick_clears_stale_pending_tick():
    fallback = GoalObservationFallback(0.15, 0.0)
    fallback.accepted_tick(8)
    fallback.closed_tick(9)
    assert fallback.pending_step_id is None
    assert fallback.last_closed_step_id == 9
