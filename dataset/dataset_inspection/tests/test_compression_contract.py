#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compression_contract import compare_compression_pair


class CompressionContractTests(unittest.TestCase):
    def test_similar_sectors_can_hide_distinct_raw_structure(self):
        raw_a = np.asarray([[1.0, 4.0], [1.0, 4.0]])
        raw_b = np.asarray([[4.0, 1.0], [4.0, 1.0]])
        result = compare_compression_pair(raw_a, raw_b, np.asarray([0.2, 0.8]), np.asarray([0.2, 0.8]), sector_tolerance=0.01, raw_rmse_threshold_m=1.0)
        self.assertTrue(result["compression_alias_candidate"])
        self.assertFalse(result["sufficiency_claim"])

    def test_different_sectors_do_not_form_alias_candidate(self):
        raw = np.ones((2, 2))
        result = compare_compression_pair(raw, raw + 2.0, np.asarray([0.1]), np.asarray([0.9]), sector_tolerance=0.01, raw_rmse_threshold_m=1.0)
        self.assertFalse(result["compression_alias_candidate"])

    def test_no_shared_valid_pixels_is_not_observable(self):
        result = compare_compression_pair(np.asarray([[np.nan]]), np.asarray([[0.0]]), np.asarray([0.1]), np.asarray([0.1]), sector_tolerance=0.01, raw_rmse_threshold_m=1.0)
        self.assertEqual(result["status"], "NOT_OBSERVABLE")


if __name__ == "__main__":
    unittest.main()
