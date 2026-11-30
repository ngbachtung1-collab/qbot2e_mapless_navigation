from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unified_collection_store import CollectionRowError, UnifiedCollectionStore


def row(**overrides):
    value = {
        "ledger_row_id": "run:1:0", "run_id": "run", "episode_id": 1,
        "scenario_instance_id": "scenario-1", "step_id": 0,
        "collection_phase": "AUTONOMOUS_EXPLORATION", "control_tick_start_ns": 10,
        "control_tick_end_ns": 20, "observation_t": [0.0] * 22,
        "observation_tp1": [0.1] * 22, "normalized_action_executed": [0.1, 0.0],
        "reward_total": 0.5, "terminated": False, "truncated": False,
        "terminal_reason": "NONE", "keyboard_pressed": False,
        "actor_output_status": "ACTOR_NOT_AVAILABLE", "actor_missing_reason": "OTHER",
        "history_source_ref": {"timestamps_ns": [1]},
    }
    value.update(overrides)
    return value


class UnifiedCollectionStoreTest(unittest.TestCase):
    def test_writes_hash_bound_level_a_b_references(self):
        with tempfile.TemporaryDirectory() as directory:
            level_a, level_b = UnifiedCollectionStore(Path(directory)).append(row())
            self.assertTrue(level_b["replay_eligible"])
            self.assertEqual(level_b["level_a_row_sha256"], level_a["ledger_row_sha256"])
            self.assertNotIn("observation_t", level_b)
            self.assertEqual(level_b["history_reconstruction_status"], "INSUFFICIENT_HISTORY_CONTEXT")

    def test_source_true_history_lineage_is_referenced_without_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            _, level_b = UnifiedCollectionStore(Path(directory)).append(row(history_source_ref={
                "status": "SOURCE_TRUE", "history_length": 2,
                "history_t_step_ids": [0, 1], "history_tp1_step_ids": [1, 2],
            }))
            self.assertEqual(level_b["history_reconstruction_status"], "SOURCE_TRUE")
            self.assertEqual(level_b["scenario_instance_id"], "scenario-1")
            self.assertNotIn("history_t", level_b)

    def test_refuses_expert_without_observed_key_event(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(CollectionRowError, "key_event_id"):
                UnifiedCollectionStore(Path(directory)).append(row(
                    collection_phase="EXPERT_KEYBOARD", keyboard_pressed=True,
                ))

    def test_refuses_unresolved_scenario(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(CollectionRowError, "scenario_instance_id"):
                UnifiedCollectionStore(Path(directory)).append(row(scenario_instance_id=None))

    def test_accepts_source_true_expert_snapshot_reference(self):
        reference = {
            "status": "SOURCE_TRUE", "maximum_history_length": 18,
            "history_t_observation_stamps_ns": [10],
            "history_tp1_observation_stamps_ns": [10, 11],
            "history_t_raw_depth_frame_ids": ["depth-10"],
            "history_tp1_raw_depth_frame_ids": ["depth-10", "depth-11"],
            "history_t_observations": [[0.0] * 22],
            "history_tp1_observations": [[0.0] * 22, [0.1] * 22],
        }
        with tempfile.TemporaryDirectory() as directory:
            _, level_b = UnifiedCollectionStore(Path(directory)).append(row(
                collection_phase="EXPERT_KEYBOARD", keyboard_pressed=True,
                key_event_id="teleop-event:1", history_source_ref=reference,
            ))
            self.assertEqual(level_b["history_reconstruction_status"], "SOURCE_TRUE")


if __name__ == "__main__":
    unittest.main()
