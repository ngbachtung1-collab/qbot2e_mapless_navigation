#!/usr/bin/env python3
import json
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.dataset import RawDepthStore, read_depth_payload


class RawCaptureCoreTests(unittest.TestCase):
    def test_capture_callbacks_store_exact_source_timestamp(self):
        from types import SimpleNamespace as NS
        from depth_diagnostic import RawDepthCaptureNode

        with tempfile.TemporaryDirectory() as directory:
            store = RawDepthStore(Path(directory))
            node = NS(_store=store, get_logger=lambda: NS(debug=lambda message: None))
            header = NS(stamp=NS(sec=0, nanosec=7), frame_id="depth")
            frame = NS(header=header, encoding="32FC1", height=1, width=1,
                       step=4, data=b"abcd", is_bigendian=0)
            RawDepthCaptureNode._on_depth(node, frame)
            RawDepthCaptureNode._on_observation(node, NS(header=header, vector=[0.0] * 22))
            row = json.loads((Path(directory) / "observations.jsonl").read_text().strip())
            self.assertEqual(row["observation_source_timestamp_ns"], 7)
            self.assertEqual(row["depth_binding_status"], "MATCHED_EXACT_SOURCE_TIMESTAMP")

    def test_exact_timestamp_binds_raw_frame_and_22d_observation(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RawDepthStore(Path(directory))
            frame = store.add_frame(stamp_ns=7, encoding="32FC1", height=1, width=1, step_bytes=4, frame_id_text="cam", payload=b"abcd")
            observation = store.add_observation(stamp_ns=7, vector=[0.0] * 22, frame_id_text="base")
            self.assertEqual(observation["raw_depth_frame_id"], frame["raw_depth_frame_id"])
            self.assertTrue(Path(frame["payload_path"]).is_file())
            self.assertEqual(read_depth_payload(frame), b"abcd")
            self.assertEqual(frame["payload_compression"], "ZLIB")

    def test_no_nearest_frame_is_inferred(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RawDepthStore(Path(directory))
            store.add_frame(stamp_ns=7, encoding="32FC1", height=1, width=1, step_bytes=4, frame_id_text="cam", payload=b"abcd")
            observation = store.add_observation(stamp_ns=8, vector=[0.0] * 22, frame_id_text="base")
            self.assertEqual(observation["depth_binding_status"], "PENDING_EXACT_SOURCE_TIMESTAMP")
            self.assertEqual(store.flush_unmatched(), 1)
            row = json.loads((Path(directory) / "observations.jsonl").read_text().strip())
            self.assertEqual(row["depth_binding_status"], "UNMATCHED_EXACT_SOURCE_TIMESTAMP")

    def test_late_frame_resolves_pending_observation_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RawDepthStore(Path(directory))
            observation = store.add_observation(stamp_ns=99, vector=[0.0] * 22, frame_id_text="depth")
            self.assertEqual(observation["depth_binding_status"], "PENDING_EXACT_SOURCE_TIMESTAMP")
            frame = store.add_frame(stamp_ns=99, encoding="32FC1", height=1, width=1,
                                    step_bytes=4, frame_id_text="depth", payload=b"abcd")
            rows = [json.loads(line) for line in (Path(directory) / "observations.jsonl").read_text().splitlines()]
            self.assertEqual(rows[0]["raw_depth_frame_id"], frame["raw_depth_frame_id"])
            self.assertEqual(rows[0]["depth_binding_status"], "MATCHED_EXACT_SOURCE_TIMESTAMP")

    def test_rejects_different_payloads_with_same_source_timestamp(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RawDepthStore(Path(directory))
            store.add_frame(stamp_ns=7, encoding="32FC1", height=1, width=1,
                            step_bytes=4, frame_id_text="depth", payload=b"abcd")
            with self.assertRaisesRegex(ValueError, "ambiguous raw depth"):
                store.add_frame(stamp_ns=7, encoding="32FC1", height=1, width=1,
                                step_bytes=4, frame_id_text="depth", payload=b"efgh")

    def test_identical_payloads_share_content_addressed_file_but_not_frame_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RawDepthStore(Path(directory))
            first = store.add_frame(stamp_ns=7, encoding="32FC1", height=1, width=1,
                                    step_bytes=4, frame_id_text="depth", payload=b"abcd")
            second = store.add_frame(stamp_ns=8, encoding="32FC1", height=1, width=1,
                                     step_bytes=4, frame_id_text="depth", payload=b"abcd")
            self.assertNotEqual(first["raw_depth_frame_id"], second["raw_depth_frame_id"])
            self.assertEqual(first["payload_path"], second["payload_path"])
            self.assertEqual(len(list((Path(directory) / "raw_depth").glob("*.bin.zlib"))), 1)

    def test_reset_epoch_allows_rewound_timestamp_without_cross_join(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RawDepthStore(Path(directory))
            first = store.add_frame(stamp_ns=7, encoding="32FC1", height=1, width=1,
                                    step_bytes=4, frame_id_text="depth", payload=b"abcd",
                                    source_epoch_id="episode-1")
            second = store.add_frame(stamp_ns=7, encoding="32FC1", height=1, width=1,
                                     step_bytes=4, frame_id_text="depth", payload=b"efgh",
                                     source_epoch_id="episode-2")
            observation = store.add_observation(stamp_ns=7, vector=[0.0] * 22,
                                                frame_id_text="base", source_epoch_id="episode-2")
            self.assertNotEqual(first["raw_depth_frame_id"], second["raw_depth_frame_id"])
            self.assertEqual(observation["raw_depth_frame_id"], second["raw_depth_frame_id"])


if __name__ == "__main__":
    unittest.main()
