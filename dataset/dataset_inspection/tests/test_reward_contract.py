#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reward_contract import fixed_histogram, summarize_run_rewards


class RewardContractTests(unittest.TestCase):
    def test_required_r1_fixture(self):
        result = summarize_run_rewards([-1.0, 0.0, 3.0], gamma=0.5)
        self.assertEqual(result["undiscounted_return"], 2.0)
        self.assertEqual((result["n_negative"], result["n_zero"], result["n_positive"]), (1, 1, 1))
        self.assertEqual(result["discounted_return"], -0.25)

    def test_required_r2_and_incomplete_r3(self):
        self.assertEqual(summarize_run_rewards([-1.0, -1.0])["undiscounted_return"], -2.0)
        incomplete = summarize_run_rewards([-1.0, None, 2.0], gamma=0.5)
        self.assertIsNone(incomplete["undiscounted_return"])
        self.assertEqual(incomplete["return_status"], "INCOMPLETE_REWARD_SERIES")

    def test_shared_histogram_retains_tails_and_missingness(self):
        histogram = fixed_histogram([-2.0, -1.0, 2.0, 3.0, None, 10.0], [-3.0, 0.0, 4.0], "reward-v1")
        self.assertEqual(histogram["raw_counts"], [2, 2])
        self.assertEqual(histogram["invalid_count"], 1)
        self.assertEqual(histogram["out_of_range_count"], 1)
        self.assertEqual(histogram["bin_edges_version"], "reward-v1")


if __name__ == "__main__":
    unittest.main()
