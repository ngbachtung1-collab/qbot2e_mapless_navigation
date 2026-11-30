#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth_alignment_contract import align_history_slots, decode_depth_to_meters


def history(slots):
    return {"actor_history_id": "h1", "run_id": "r1", "clock_domain": "ros", "slots": slots}


def frame(frame_id, stamp, run_id="r1", clock_domain="ros"):
    return {"raw_depth_frame_id": frame_id, "camera_timestamp_ns": stamp, "run_id": run_id, "clock_domain": clock_domain}


class DepthAlignmentTests(unittest.TestCase):
    def test_explicit_links_preserve_distinct_history_frames(self):
        rows = align_history_slots(history([
            {"history_slot": 0, "raw_depth_frame_id": "f1", "observation_source_time_ns": 100},
            {"history_slot": 1, "raw_depth_frame_id": "f2", "observation_source_time_ns": 200},
            {"history_slot": 2, "raw_depth_frame_id": "f3", "observation_source_time_ns": 300},
        ]), [frame("f1", 100), frame("f2", 200), frame("f3", 300)], None)
        self.assertEqual([r["raw_depth_frame_id"] for r in rows], ["f1", "f2", "f3"])
        self.assertTrue(all(r["match_status"] == "MATCHED_EXPLICIT" for r in rows))

    def test_nearest_requires_verified_tolerance(self):
        rows = align_history_slots(history([{"history_slot": 0, "observation_source_time_ns": 100}]), [frame("f1", 102)], None)
        self.assertEqual(rows[0]["match_status"], "SYNC_UNVERIFIED")

    def test_nearest_pair_and_out_of_tolerance_are_distinct(self):
        slots = [{"history_slot": 0, "observation_source_time_ns": 100}, {"history_slot": 1, "observation_source_time_ns": 300}]
        rows = align_history_slots(history(slots), [frame("f1", 105)], 10)
        self.assertEqual(rows[0]["match_status"], "MATCHED_NEAREST")
        self.assertEqual(rows[0]["delta_t_ns"], -5)
        self.assertEqual(rows[1]["match_status"], "UNMATCHED")

    def test_cross_run_and_missing_explicit_refs_are_rejected(self):
        rows = align_history_slots(history([
            {"history_slot": 0, "raw_depth_frame_id": "other"},
            {"history_slot": 1, "raw_depth_frame_id": "none"},
        ]), [frame("other", 1, run_id="r2")], 1)
        self.assertEqual(rows[0]["reason"], "CROSS_RUN_EXPLICIT_REF")
        self.assertEqual(rows[1]["reason"], "EXPLICIT_FRAME_REF_NOT_FOUND")

    def test_ties_are_stable_and_auditable(self):
        rows = align_history_slots(history([{"history_slot": 0, "observation_source_time_ns": 100}]),
                                   [frame("z", 99), frame("a", 101)], 2)
        self.assertEqual(rows[0]["match_status"], "MATCHED_NEAREST_TIE_BROKEN")
        self.assertEqual(rows[0]["raw_depth_frame_id"], "a")
        self.assertEqual(rows[0]["tie_candidate_ids"], ["a", "z"])

    def test_only_bound_encodings_receive_conversion(self):
        self.assertEqual(decode_depth_to_meters(None, "32FC1")["unit_scale"], 1.0)
        self.assertEqual(decode_depth_to_meters(None, "16UC1")["unit_scale"], .001)
        self.assertEqual(decode_depth_to_meters(None, "8UC1")["status"], "NOT_OBSERVABLE")


if __name__ == "__main__":
    unittest.main()
