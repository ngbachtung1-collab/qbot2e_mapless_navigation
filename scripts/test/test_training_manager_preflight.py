"""Synthetic coverage for the non-mutating TM0 evidence generator."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.training import build_bundle, source_bindings


class TrainingManagerPreflightTest(unittest.TestCase):
    def test_pool_migration_refuses_existing_destination(self) -> None:
        from tools import migrate_reviewed_pool_checkpoint as migration

        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(migration, "DEST", Path(temporary)):
                with self.assertRaises(FileExistsError):
                    migration.main()

    def test_h9_is_authoritative_and_h6_is_not(self) -> None:
        bindings = source_bindings()
        self.assertEqual(bindings["production_runtime"]["history_length"], 9)
        self.assertIn("NOT_PRODUCTION", bindings["legacy_runtime"]["authority"])
        self.assertEqual(bindings["legacy_runtime"]["entrypoint"], "core/episode_manager.py:TLD3EpisodeManager")

    def test_bundle_is_hash_bound_and_atomic_json_readable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            results = build_bundle(Path(temporary))
            lock = json.loads(results["lock"].read_text(encoding="utf-8"))
            self.assertEqual(lock["test_status"], "PASS_SYNTHETIC")
            self.assertEqual(lock["fixture"]["critic_update"], 1)
            self.assertTrue(lock["baseline_files"])
            self.assertIn("scripts/deploy.py", lock["baseline_files"])
            self.assertNotIn("scripts/tld3_actor_node.py", lock["baseline_files"])
            self.assertIn("core/episode_manager.py", lock["baseline_files"])

    def test_launcher_preflight_mode_produces_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            launcher = Path(__file__).resolve().parents[1] / "run_sim09_training.py"
            result = subprocess.run([sys.executable, str(launcher), "--preflight", "--output", temporary],
                                    capture_output=True, text=True, check=True)
            paths = json.loads(result.stdout)
            lock = json.loads(Path(paths["lock"]).read_text(encoding="utf-8"))
            self.assertEqual(lock["test_status"], "PASS_SYNTHETIC")
            self.assertEqual(lock["fixture"]["critic_update"], 1)


if __name__ == "__main__":
    unittest.main()
