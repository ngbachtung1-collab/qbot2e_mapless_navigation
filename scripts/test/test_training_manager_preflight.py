"""Synthetic coverage for the non-mutating TM0 evidence generator."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training_manager_preflight import build_bundle, source_bindings


class TrainingManagerPreflightTest(unittest.TestCase):
    def test_h9_is_authoritative_and_h6_is_not(self) -> None:
        bindings = source_bindings()
        self.assertEqual(bindings["production_runtime"]["history_length"], 9)
        self.assertIn("NOT_PRODUCTION", bindings["legacy_runtime"]["authority"])

    def test_bundle_is_hash_bound_and_atomic_json_readable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            results = build_bundle(Path(temporary))
            lock = json.loads(results["lock"].read_text(encoding="utf-8"))
            self.assertEqual(lock["test_status"], "PASS_SYNTHETIC")
            self.assertEqual(lock["fixture"]["critic_update"], 1)
            self.assertTrue(lock["baseline_files"])


if __name__ == "__main__":
    unittest.main()
