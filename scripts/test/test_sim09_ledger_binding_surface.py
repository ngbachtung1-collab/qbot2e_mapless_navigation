from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "scripts/tld3_train_node_sim09.py"


class Sim09LedgerBindingSurfaceTest(unittest.TestCase):
    def test_identity_resolution_is_inside_ledger_callback(self):
        text = SOURCE.read_text(encoding="utf-8")
        trajectory = text.split("def _write_trajectory_row", 1)[1].split(
            "def _append_unified_ledger_row", 1
        )[0]
        ledger = text.split("def _append_unified_ledger_row", 1)[1].split(
            "def _train_after_environment_step", 1
        )[0]
        self.assertNotIn("approved_identity = require_binding", trajectory)
        self.assertIn("approved_identity = require_binding", ledger)
        self.assertIn('"scenario_instance_id": approved_identity["scenario_instance_id"]', ledger)


if __name__ == "__main__":
    unittest.main()
