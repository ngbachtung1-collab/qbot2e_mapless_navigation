from __future__ import annotations

import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tld3_training_observer import GrowingCsv, rolling, validation_groups
from training_observer_telemetry import append_actual_sample_counts, append_fixed_probe_summary


class TrainingObserverTest(unittest.TestCase):
    def test_validation_uses_checkpoint_bound_heldout_results_only(self):
        base = {"checkpoint_sha256": "a" * 64, "protocol_sha256": "b" * 64,
                "validation_panel": "quick", "partition": "WITHIN_FAMILY_HOLDOUT",
                "scenario_instance_id": "S1", "critic_update": "25"}
        rows = [{**base, "outcome": "success"}, {**base, "outcome": "collision"},
                {**base, "outcome": "ABORTED"},
                {**base, "partition": "STRUCTURAL_HOLDOUT", "outcome": "success"},
                {**base, "checkpoint_sha256": "", "outcome": "success"}]
        groups = validation_groups(rows)
        self.assertEqual(len(groups), 1)
        self.assertEqual((groups[0]["success"], groups[0]["collision"], groups[0]["aborted"]), (1, 1, 1))

    def test_complete_lines_only_and_truncation_reset(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "metrics.csv"
            path.write_bytes(b"episode,return\n1,2\n2,")
            reader = GrowingCsv(path, 3)
            self.assertEqual(reader.poll(), 1)
            self.assertEqual(reader.rows[0]["episode"], "1")
            with path.open("ab") as handle:
                handle.write(b"3\n")
            self.assertEqual(reader.poll(), 1)
            self.assertEqual(reader.rows[-1]["return"], "3")
            path.write_text("episode,return\n9,8\n", encoding="utf-8")
            self.assertEqual(reader.poll(), 1)
            self.assertEqual(list(reader.rows)[0]["episode"], "9")

    def test_rolling_and_truthful_optional_telemetry(self) -> None:
        self.assertTrue(np.allclose(rolling(np.asarray([1.0, 3.0, 5.0]), 2, "median"), [1.0, 2.0, 4.0]))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            append_actual_sample_counts(root / "source_mix.csv", critic_update=4,
                                        sampled_sources=["EXPERT", "ONLINE_TRAINING", "ONLINE_TRAINING"])
            append_fixed_probe_summary(root / "probe.csv", critic_update=4, probe_bank_hash="fixed-h9",
                                       raw_actor_actions=np.asarray([[0.0, -1.0], [0.5, 0.0], [1.0, 1.0]]),
                                       saturation_epsilon=0.05)
            with (root / "source_mix.csv").open() as handle:
                row = next(csv.DictReader(handle))
            self.assertEqual(row["online_training_draws"], "2")
            with self.assertRaises(ValueError):
                append_actual_sample_counts(root / "bad.csv", critic_update=4, sampled_sources=["PLANNED"])


if __name__ == "__main__":
    unittest.main()
