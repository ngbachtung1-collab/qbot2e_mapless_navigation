from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.autonomous_collection import HeldRandomExplorationPolicy


def test_policy_holds_one_draw_for_five_steps_and_is_reproducible():
    first = HeldRandomExplorationPolicy(
        seed=23, minimum_linear_normalized=0.1, action_hold_steps=5)
    second = HeldRandomExplorationPolicy(
        seed=23, minimum_linear_normalized=0.1, action_hold_steps=5)
    a = [first.choose(0.4) for _ in range(6)]
    b = [second.choose(0.4) for _ in range(6)]
    assert a == b
    assert all(item == a[0] for item in a[:5])
    assert a[5].draw_index == 1


def test_policy_keeps_forward_only_and_bounded_turning():
    policy = HeldRandomExplorationPolicy(
        seed=7, minimum_linear_normalized=0.16, action_hold_steps=1)
    for goal_turn in (-2.0, 0.0, 2.0):
        action = policy.choose(goal_turn).normalized
        assert 0.16 <= action[0] <= 1.0
        assert -1.0 <= action[1] <= 1.0


def test_policy_does_not_use_goal_angle_for_turning():
    left = HeldRandomExplorationPolicy(seed=91, minimum_linear_normalized=0.1, action_hold_steps=1)
    right = HeldRandomExplorationPolicy(seed=91, minimum_linear_normalized=0.1, action_hold_steps=1)
    assert left.choose(-1.0).normalized == right.choose(1.0).normalized
