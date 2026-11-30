#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from free_roaming_contract import compare_histories


class FreeRoamingContractTests(unittest.TestCase):
    def test_identical_history_has_zero_distance(self):
        training = np.asarray([[[0.0, 1.0]], [[1.0, 2.0]]])
        result = compare_histories(training, training[:1], training_ids=["t0", "t1"], feature_version_train="v1", feature_version_inference="v1")
        self.assertEqual(result["neighbors"][0]["distances"][0], 0.0)
        self.assertFalse(result["replay_modified"])

    def test_shifted_history_is_farther(self):
        training = np.asarray([[[0.0]], [[1.0]]])
        same = compare_histories(training, np.asarray([[[0.0]]]), training_ids=["t0", "t1"], feature_version_train="v1", feature_version_inference="v1")
        shifted = compare_histories(training, np.asarray([[[3.0]]]), training_ids=["t0", "t1"], feature_version_train="v1", feature_version_inference="v1")
        self.assertGreater(shifted["neighbors"][0]["distances"][0], same["neighbors"][0]["distances"][0])

    def test_feature_version_mismatch_is_rejected(self):
        result = compare_histories(np.zeros((1, 2, 2)), np.zeros((1, 2, 2)), training_ids=["t"], feature_version_train="v1", feature_version_inference="v2")
        self.assertEqual(result, {"status": "NOT_COMPARABLE", "reason": "FEATURE_VERSION_MISMATCH"})


if __name__ == "__main__":
    unittest.main()
