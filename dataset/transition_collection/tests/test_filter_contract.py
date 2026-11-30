#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from filter_contract import FilterConfig, decide_replay_eligibility


def row(step=1, value=0.0, action=0.0, reward=0.0, **extra):
    result = {
        "run_id": "r", "episode_id": "e", "scenario_instance_id": "s",
        "collection_phase": "AUTONOMOUS_EXPLORATION", "control_mode": "random",
        "step_id": step, "observation_t": [value] * 22,
        "normalized_action_executed": [0.5, action], "reward_total": reward,
        "terminated": False, "truncated": False, "terminal_reason": "NONE",
    }
    result.update(extra)
    return result


CONFIG = FilterConfig(True, 0.01, 0.01, 0.01, 5, "synthetic-v1")


class FilterContractTests(unittest.TestCase):
    def test_filter_is_disabled_by_default(self):
        self.assertEqual(decide_replay_eligibility(row(), row(0), FilterConfig()).reason, "FILTER_DISABLED")

    def test_small_change_can_be_excluded_only_from_replay(self):
        decision = decide_replay_eligibility(row(value=0.001), row(0), CONFIG)
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.reason, "NEAR_DUPLICATE")

    def test_terminal_and_safety_events_are_always_kept(self):
        terminal = decide_replay_eligibility(row(terminal_reason="COLLISION", terminated=True), row(0), CONFIG)
        safety = decide_replay_eligibility(row(near_collision=True), row(0), CONFIG)
        self.assertTrue(terminal.accepted)
        self.assertTrue(safety.accepted)

    def test_reward_or_action_change_is_kept(self):
        self.assertEqual(decide_replay_eligibility(row(action=0.2), row(0), CONFIG).reason, "SIGNIFICANT_CHANGE")
        self.assertEqual(decide_replay_eligibility(row(reward=1.0), row(0), CONFIG).reason, "SIGNIFICANT_CHANGE")

    def test_missing_calibration_keeps_candidate(self):
        config = FilterConfig(enabled=True)
        self.assertEqual(decide_replay_eligibility(row(), row(0), config).reason, "INSUFFICIENT_EVIDENCE_TO_DROP")


if __name__ == "__main__":
    unittest.main()
