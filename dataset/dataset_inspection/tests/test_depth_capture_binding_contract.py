#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth_capture_binding_contract import depth_capture_status, validate_depth_capture_binding


def binding(**overrides):
    value = {
        "source_status": "VERIFIED", "raw_depth_frame_id": "depth-1", "run_id": "run-1",
        "camera_timestamp_ns": 100, "clock_domain": "sim_clock", "encoding": "32FC1",
        "actor_history_reference": "history-1", "max_alignment_delta_ns": 5,
        "completed_training_episode_counter": 50, "collection_phase": "EXPLORATION",
        "checkpoint_reference": "checkpoint-1", "histogram_bin_count": 40,
        "grayscale_scale_mode": "FIXED",
    }
    value.update(overrides)
    return value


class DepthCaptureBindingContractTests(unittest.TestCase):
    def test_complete_declaration_is_static_ready_only(self):
        result = depth_capture_status(binding())
        self.assertEqual(result["status"], "DEPTH_CAPTURE_BINDING_READY")
        self.assertFalse(result["frame_captured"])
        self.assertFalse(result["frame_rendered"])

    def test_unbound_encoding_or_clock_tolerance_blocks_alignment(self):
        codes = {v.code for v in validate_depth_capture_binding(binding(encoding="8UC1", max_alignment_delta_ns=None))}
        self.assertIn("UNBOUND_DEPTH_ENCODING", codes)
        self.assertIn("UNVERIFIED_ALIGNMENT_TOLERANCE", codes)

    def test_phase_checkpoint_and_counter_are_mandatory(self):
        codes = {v.code for v in validate_depth_capture_binding(binding(
            collection_phase="", checkpoint_reference="", completed_training_episode_counter=-1
        ))}
        self.assertIn("UNBOUND_PROVENANCE_FIELD", codes)
        self.assertIn("UNBOUND_EPISODE_COUNTER", codes)

    def test_packet_fixed_40_bins_and_fixed_grayscale_are_enforced(self):
        codes = {v.code for v in validate_depth_capture_binding(binding(histogram_bin_count=32, grayscale_scale_mode="PER_FRAME"))}
        self.assertIn("RAW_DEPTH_BIN_COUNT_MISMATCH", codes)
        self.assertIn("GRAYSCALE_SCALE_NOT_FIXED", codes)


if __name__ == "__main__":
    unittest.main()
