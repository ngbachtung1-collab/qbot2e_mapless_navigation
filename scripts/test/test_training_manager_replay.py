"""Required deterministic source-aware allocator fixtures."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training_manager_replay import ReplaySamplingError, SourceAwareReplay, largest_remainder_quotas


def entry(source: str, number: int, partition: str = "TRAIN_POOL") -> dict[str, str]:
    return {"transition_id": f"{source}-{number}", "replay_source": source, "partition": partition, "history_status": "SOURCE_TRUE", "scenario_instance_id": "S1", "primary_family": "OPEN_GOAL_APPROACH"}


def config(weights: dict[str, float], replacement: bool = False) -> dict[str, object]:
    return {"source_weights": weights, "replacement": replacement, "on_missing_stratum": "FAIL_CLOSED"}


class ReplaySamplerTest(unittest.TestCase):
    def test_largest_remainder_fixtures(self) -> None:
        self.assertEqual(largest_remainder_quotas(10, {"EXPERT": .25, "FREE_EXPLORE": .25, "ONLINE_TRAINING": .5}), {"EXPERT": 3, "FREE_EXPLORE": 2, "ONLINE_TRAINING": 5})
        self.assertEqual(largest_remainder_quotas(7, {"EXPERT": 1/3, "FREE_EXPLORE": 1/3, "ONLINE_TRAINING": 1/3}), {"EXPERT": 3, "FREE_EXPLORE": 2, "ONLINE_TRAINING": 2})

    def test_fail_closed_and_replacement_draw_id_rules(self) -> None:
        replay = SourceAwareReplay([entry("EXPERT", i) for i in range(5)], "bank-v1")
        with self.assertRaisesRegex(ReplaySamplingError, "FREE_EXPLORE"):
            replay.sample_batch(experiment_id="e", training_update_id="u", batch_size=2, stage_sampler_config=config({"EXPERT": .5, "FREE_EXPLORE": .5, "ONLINE_TRAINING": 0}), replay_snapshot_id="bank-v1", rng_state=1)
        result = replay.sample_batch(experiment_id="e", training_update_id="u", batch_size=6, stage_sampler_config=config({"EXPERT": 1, "FREE_EXPLORE": 0, "ONLINE_TRAINING": 0}, True), replay_snapshot_id="bank-v1", rng_state=1)
        self.assertEqual(len(result.batch_draws), 6)
        self.assertLessEqual(len(set(result.transition_ids)), 5)

    def test_holdout_is_never_eligible_and_seed_is_repeatable(self) -> None:
        replay = SourceAwareReplay([entry("EXPERT", i) for i in range(5)] + [entry("EXPERT", 99, "STRUCTURAL_HOLDOUT")], "bank-v1")
        first = replay.sample_batch(experiment_id="e", training_update_id="u", batch_size=4, stage_sampler_config=config({"EXPERT": 1, "FREE_EXPLORE": 0, "ONLINE_TRAINING": 0}), replay_snapshot_id="bank-v1", rng_state=4)
        second = replay.sample_batch(experiment_id="e", training_update_id="u", batch_size=4, stage_sampler_config=config({"EXPERT": 1, "FREE_EXPLORE": 0, "ONLINE_TRAINING": 0}), replay_snapshot_id="bank-v1", rng_state=4)
        self.assertEqual(first.transition_ids, second.transition_ids)
        self.assertNotIn("EXPERT-99", first.transition_ids)


if __name__ == "__main__":
    unittest.main()
