from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unified_collection_dry_run import run_dry_run


class UnifiedCollectionDryRunTest(unittest.TestCase):
    def test_six_step_walkthrough_covers_required_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            report = run_dry_run(Path(directory))
            self.assertEqual(report["status"], "PASS_SYNTHETIC_C0_C7_WALKTHROUGH")
            self.assertEqual(report["level_a_rows"], 6)
            self.assertEqual(report["depth_links"], 6)
            self.assertEqual(report["expert_rows"], 2)
            self.assertEqual(report["autonomous_rows"], 4)
            self.assertTrue(report["post_release_open_rejected"])
            self.assertTrue(report["release_completed_prior_action"])
            self.assertEqual(report["collision_rows"], 1)
            self.assertEqual(report["handoff_status"], "C6_HANDOFF_INDEXES_READY")
            self.assertEqual(report["quota_status"], "NOT_MET_SYNTHETIC_FIXTURE_ONLY")
            self.assertFalse(report["production_collection"])


if __name__ == "__main__":
    unittest.main()
