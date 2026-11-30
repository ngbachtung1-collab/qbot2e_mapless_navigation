#!/usr/bin/env python3
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unified_traceability import build_transition_links

class UnifiedTraceabilityTests(unittest.TestCase):
    def test_links_t_tp1_and_history_only_by_exact_timestamp(self):
        observations = [
            {"observation_source_timestamp_ns": n, "raw_depth_frame_id": f"depth-{n}", "depth_binding_status": "MATCHED_EXACT_SOURCE_TIMESTAMP"}
            for n in (1, 2, 3, 4)
        ]
        ledger = {"ledger_row_id":"run:1:0", "ledger_row_sha256":"a" * 64,
                  "observation_t_source_stamp_ns":1, "observation_tp1_source_stamp_ns":2,
                  "history_source_observation_stamps_ns":[1, 3, 4]}
        link = build_transition_links([ledger], observations)[0]
        self.assertEqual(link["observation_t_raw_depth_frame_id"], "depth-1")
        self.assertEqual(link["observation_tp1_raw_depth_frame_id"], "depth-2")
        self.assertEqual(link["history_raw_depth_frame_ids"], ["depth-1", "depth-3", "depth-4"])

    def test_rejects_missing_timestamp_instead_of_nearest_frame(self):
        ledger = {"ledger_row_id":"run:1:0", "ledger_row_sha256":"a" * 64,
                  "observation_t_source_stamp_ns":1, "observation_tp1_source_stamp_ns":2,
                  "history_source_observation_stamps_ns":[]}
        observations = [{"observation_source_timestamp_ns": 1, "raw_depth_frame_id":"depth-1", "depth_binding_status":"MATCHED_EXACT_SOURCE_TIMESTAMP"}]
        with self.assertRaisesRegex(ValueError, "unmatched exact timestamps"):
            build_transition_links([ledger], observations)

    def test_same_timestamp_in_two_epochs_never_cross_joins(self):
        observations = [
            {"source_epoch_id": epoch, "observation_source_timestamp_ns": stamp,
             "raw_depth_frame_id": f"{epoch}-{stamp}",
             "depth_binding_status": "MATCHED_EXACT_SOURCE_TIMESTAMP"}
            for epoch in ("episode-1", "episode-2") for stamp in (1, 2)
        ]
        ledger = {"ledger_row_id": "run:2:0", "ledger_row_sha256": "b" * 64,
                  "source_epoch_id": "episode-2", "observation_t_source_stamp_ns": 1,
                  "observation_tp1_source_stamp_ns": 2,
                  "history_source_observation_stamps_ns": [1]}
        link = build_transition_links([ledger], observations)[0]
        self.assertEqual(link["observation_t_raw_depth_frame_id"], "episode-2-1")
        self.assertEqual(link["source_epoch_id"], "episode-2")

if __name__ == "__main__":
    unittest.main()
