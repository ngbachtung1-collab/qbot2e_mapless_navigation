import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unified_capture_finalize import finalize


class FinalizeTests(unittest.TestCase):
    def test_finalization_requires_identity_and_exact_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger = root / "ledger.jsonl"
            obs = root / "observations.jsonl"
            ledger.write_text(json.dumps({"ledger_row_id":"r", "ledger_row_sha256":"a" * 64,
                "scenario_instance_id":"CAND_a", "observation_t_source_stamp_ns":1,
                "observation_tp1_source_stamp_ns":2, "history_source_observation_stamps_ns":[1]}) + "\n")
            obs.write_text("".join(json.dumps({"observation_source_timestamp_ns":stamp,
                "raw_depth_frame_id":f"depth-{stamp}", "depth_binding_status":"MATCHED_EXACT_SOURCE_TIMESTAMP"}) + "\n" for stamp in (1,2)))
            result = finalize(ledger, obs, root / "out")
            self.assertEqual(result["status"], "DEPTH_LINKS_COMPLETE")
            self.assertEqual(result["transition_depth_link_count"], 1)


if __name__ == "__main__":
    unittest.main()
