import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim09_step_evaluator import depth_collision_guard, evaluate_sim09_step
from tld3_training_core import RewardConfig


class Sim09StepEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.config = RewardConfig(goal_reward=30.0, collision_reward=-20.0, progress_gain=15.0,
                                   timeout_reward=0.0, dynamic_clearance_gain=0.0,
                                   dynamic_influence_distance_m=1.2)

    def test_collision_precedes_goal_and_has_no_step_or_proximity_penalty(self):
        value = evaluate_sim09_step(
            previous_goal_distance_m=0.3, current_goal_distance_m=0.1, collision=True,
            goal_threshold_m=0.15,
            episode_step_limit=False, environment_step_limit=False, reward_config=self.config,
            previous_dynamic_distance_m=None, current_dynamic_distance_m=None,
            step_penalty=0.0, reward_scale=1.0, nearest_depth_normalized=0.0,
            depth_near_range_m=0.15, depth_far_range_m=6.0,
            static_collision_distance_m=0.15, static_safe_distance_m=0.85,
            static_proximity_max_penalty=0.0)
        self.assertEqual((value.outcome, value.done), ("collision", True))
        self.assertEqual((value.time_penalty, value.static_proximity_reward), (0.0, 0.0))
        result = value.recorder_result(100)
        self.assertEqual(result["terminal_reason"], "COLLISION")
        self.assertTrue(result["terminated"])
        self.assertFalse(result["truncated"])

    def test_positive_negative_and_zero_progress_have_exact_simple_rewards(self):
        value = evaluate_sim09_step(
            previous_goal_distance_m=2.0, current_goal_distance_m=1.9, collision=False,
            goal_threshold_m=0.15,
            episode_step_limit=False, environment_step_limit=False, reward_config=self.config,
            previous_dynamic_distance_m=None, current_dynamic_distance_m=None,
            step_penalty=0.0, reward_scale=1.0, nearest_depth_normalized=1.0,
            depth_near_range_m=0.15, depth_far_range_m=6.0,
            static_collision_distance_m=0.15, static_safe_distance_m=0.85,
            static_proximity_max_penalty=0.0)
        self.assertEqual(value.outcome, "running")
        self.assertAlmostEqual(value.training_reward, 1.5)
        self.assertEqual(value.training_reward, value.real_reward)
        self.assertEqual(value.training_reward, value.environment_reward)
        negative = evaluate_sim09_step(
            previous_goal_distance_m=1.9, current_goal_distance_m=2.0, collision=False,
            goal_threshold_m=0.15, episode_step_limit=False, environment_step_limit=False,
            reward_config=self.config, previous_dynamic_distance_m=0.1, current_dynamic_distance_m=0.9,
            step_penalty=0.0, reward_scale=1.0, nearest_depth_normalized=1.0,
            depth_near_range_m=0.15, depth_far_range_m=6.0,
            static_collision_distance_m=0.15, static_safe_distance_m=0.85,
            static_proximity_max_penalty=0.0)
        self.assertAlmostEqual(negative.training_reward, -1.5)
        zero = evaluate_sim09_step(
            previous_goal_distance_m=2.0, current_goal_distance_m=2.0, collision=False,
            goal_threshold_m=0.15, episode_step_limit=False, environment_step_limit=False,
            reward_config=self.config, previous_dynamic_distance_m=None, current_dynamic_distance_m=None,
            step_penalty=0.0, reward_scale=1.0, nearest_depth_normalized=1.0,
            depth_near_range_m=0.15, depth_far_range_m=6.0,
            static_collision_distance_m=0.15, static_safe_distance_m=0.85,
            static_proximity_max_penalty=0.0)
        self.assertEqual(zero.training_reward, 0.0)
        result = value.recorder_result(101)
        self.assertEqual(result["terminal_reason"], "NONE")
        self.assertEqual(result["reward_total"], value.training_reward)

    def test_timeout_is_truncated_progress_and_bootstraps(self):
        value = evaluate_sim09_step(
            previous_goal_distance_m=2.0, current_goal_distance_m=2.0, collision=False,
            goal_threshold_m=0.15, episode_step_limit=True, environment_step_limit=False,
            reward_config=self.config, previous_dynamic_distance_m=0.5,
            current_dynamic_distance_m=0.8, step_penalty=0.0, reward_scale=1.0,
            nearest_depth_normalized=1.0, depth_near_range_m=0.15,
            depth_far_range_m=6.0, static_collision_distance_m=0.15,
            static_safe_distance_m=0.85, static_proximity_max_penalty=0.0)
        result = value.recorder_result(102)
        self.assertEqual(result["terminal_reason"], "TIMEOUT")
        self.assertFalse(result["terminated"])
        self.assertTrue(result["truncated"])
        self.assertEqual(value.dynamic_reward, 0.0)
        self.assertFalse(value.bootstrap_terminal)
        self.assertEqual(value.training_reward, 0.0)

    def test_goal_and_collision_precedence(self):
        goal = evaluate_sim09_step(
            previous_goal_distance_m=0.3, current_goal_distance_m=0.1, collision=False,
            goal_threshold_m=0.15, episode_step_limit=True, environment_step_limit=True,
            reward_config=self.config, previous_dynamic_distance_m=None, current_dynamic_distance_m=None,
            step_penalty=0.0, reward_scale=1.0, nearest_depth_normalized=1.0,
            depth_near_range_m=0.15, depth_far_range_m=6.0,
            static_collision_distance_m=0.15, static_safe_distance_m=0.85,
            static_proximity_max_penalty=0.0)
        self.assertEqual((goal.outcome, goal.training_reward, goal.bootstrap_terminal), ("success", 30.0, True))
        collision = evaluate_sim09_step(
            previous_goal_distance_m=0.3, current_goal_distance_m=0.1, collision=True,
            goal_threshold_m=0.15, episode_step_limit=True, environment_step_limit=True,
            reward_config=self.config, previous_dynamic_distance_m=None, current_dynamic_distance_m=None,
            step_penalty=0.0, reward_scale=1.0, nearest_depth_normalized=1.0,
            depth_near_range_m=0.15, depth_far_range_m=6.0,
            static_collision_distance_m=0.15, static_safe_distance_m=0.85,
            static_proximity_max_penalty=0.0)
        self.assertEqual((collision.outcome, collision.training_reward, collision.bootstrap_terminal), ("collision", -20.0, True))

    def test_mixed_static_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "reward_scale"):
            evaluate_sim09_step(
                previous_goal_distance_m=1.0, current_goal_distance_m=1.0, collision=False,
                goal_threshold_m=0.15, episode_step_limit=False, environment_step_limit=False,
                reward_config=self.config, previous_dynamic_distance_m=None, current_dynamic_distance_m=None,
                step_penalty=0.0, reward_scale=2.0, nearest_depth_normalized=1.0,
                depth_near_range_m=0.15, depth_far_range_m=6.0,
                static_collision_distance_m=0.15, static_safe_distance_m=0.85,
                static_proximity_max_penalty=0.0)

    def test_depth_collision_guard_uses_existing_collision_boundary(self):
        self.assertTrue(depth_collision_guard(
            nearest_depth_normalized=0.0, depth_near_range_m=0.15,
            depth_far_range_m=6.0, static_collision_distance_m=0.15))
        self.assertFalse(depth_collision_guard(
            nearest_depth_normalized=0.01, depth_near_range_m=0.15,
            depth_far_range_m=6.0, static_collision_distance_m=0.15))
        self.assertFalse(depth_collision_guard(
            nearest_depth_normalized=float("nan"), depth_near_range_m=0.15,
            depth_far_range_m=6.0, static_collision_distance_m=0.15))
