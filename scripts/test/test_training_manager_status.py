from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training_manager_status import IntegrationState, IntegrationStatusError


class IntegrationStateTest(unittest.TestCase):
    def test_real_and_acceptance_claims_are_guarded(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state = IntegrationState(Path(temporary) / "integration_state.json")
            with self.assertRaises(IntegrationStatusError):
                state.update("TM2", "PASS_REAL", code_version="x", inputs={}, tests=[{"kind": "SYNTHETIC", "outcome": "PASS"}], authorization="NONE", unresolved=[], next_eligible_step="TM3")
            state.update("TM2", "PASS_REAL", code_version="x", inputs={}, tests=[{"kind": "SYNTHETIC", "outcome": "PASS"}, {"kind": "REAL", "outcome": "PASS"}], authorization="NONE", unresolved=[], next_eligible_step="TM3")
            self.assertEqual(state.snapshot()["stages"]["TM2"]["status"], "PASS_REAL")
            state.update("TM2", "PARTIAL", code_version="x", inputs={"binding": "hash"}, tests=[{"kind": "SYNTHETIC", "outcome": "PASS"}], authorization="NO_COLLECTION", unresolved=["BLOCKED_LIVE_KEY_INPUT"], next_eligible_step="manual probe")
            self.assertEqual(state.snapshot()["stages"]["TM2"]["status"], "PARTIAL")
            with self.assertRaises(IntegrationStatusError):
                state.update("TM2", "ACCEPTED", code_version="x", inputs={}, tests=[], authorization="NONE", unresolved=[], next_eligible_step="")


if __name__ == "__main__":
    unittest.main()
