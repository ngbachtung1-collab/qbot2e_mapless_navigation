from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collection_replay_adapter import CollectionReplayAdapterError, adapt_level_b_for_training
from training_manager_replay import SourceAwareReplay


def catalog(partition="TRAIN_POOL", family="OPEN_GOAL_APPROACH"):
    return [{"scenario_instance_id": "S1", "partition": partition, "primary_family": family}]


def level_b(**overrides):
    value = {
        "schema_version": "unified-level-b-1.0", "transition_id": "T1",
        "source_ledger_row_id": "A1", "level_a_row_sha256": "a" * 64,
        "accepted": True, "origin": "EXPERT_KEYBOARD",
        "scenario_instance_id": "S1", "scenario_family_id": "OPEN_GOAL_APPROACH",
        "history_reconstruction_status": "SOURCE_TRUE",
    }
    value.update(overrides)
    return value


class CollectionReplayAdapterTests(unittest.TestCase):
    def test_canonical_level_b_enters_source_aware_replay(self):
        rows = adapt_level_b_for_training([level_b()], catalog())
        replay = SourceAwareReplay(rows, "bank-1")
        self.assertEqual(len(replay.available_entries("EXPERT")), 1)
        self.assertEqual(rows[0]["partition"], "TRAIN_POOL")

    def test_holdout_is_preserved_and_excluded_by_replay(self):
        rows = adapt_level_b_for_training([level_b()], catalog("STRUCTURAL_HOLDOUT"))
        replay = SourceAwareReplay(rows, "bank-1")
        self.assertEqual(replay.available_entries("EXPERT"), ())

    def test_rejected_collection_candidate_is_not_adapted(self):
        self.assertEqual(adapt_level_b_for_training([level_b(accepted=False)], catalog()), [])

    def test_partition_and_family_are_never_guessed(self):
        with self.assertRaisesRegex(CollectionReplayAdapterError, "missing from approved catalog"):
            adapt_level_b_for_training([level_b()], [])
        with self.assertRaisesRegex(CollectionReplayAdapterError, "family differs"):
            adapt_level_b_for_training([level_b()], catalog(family="OTHER"))

    def test_autonomous_origin_maps_to_free_explore(self):
        rows = adapt_level_b_for_training(
            [level_b(origin="AUTONOMOUS_EXPLORATION")], catalog())
        self.assertEqual(rows[0]["replay_source"], "FREE_EXPLORE")


if __name__ == "__main__":
    unittest.main()
