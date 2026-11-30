import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.dataset_inspection import evaluate_readiness


def state(status: str = "PASS_REAL"):
    return {"stages": [{"stage": "08-09", "status": status}]}


QUOTA = {
    "status": "READY_TO_FREEZE",
    "freeze_allowed": True,
    "banks": {
        "EXPERT_KEYBOARD": {"accepted_count": 5998},
        "AUTONOMOUS_EXPLORATION": {"accepted_count": 2968},
    },
}
HANDOFF = {
    "status": "C6_HANDOFF_INDEXES_READY",
    "source_counts": {"level_a": 8966, "level_b": 8966},
}


class H9ReadinessTests(unittest.TestCase):
    def test_all_prerequisites_are_required(self):
        report = evaluate_readiness(
            integration_state=state(), quota_summary=QUOTA,
            handoff_manifest=HANDOFF, training_authorized=True, cuda_available=True,
        )
        self.assertTrue(report["ready"])

    def test_authorization_does_not_replace_missing_collection(self):
        report = evaluate_readiness(
            integration_state=state("BLOCKED_ENVIRONMENT"), quota_summary=None,
            handoff_manifest=None, training_authorized=True, cuda_available=True,
        )
        self.assertFalse(report["ready"])
        self.assertIn("exact_frozen_5998_expert_2968_autonomous_banks", report["blockers"])

    def test_cpu_only_extended_run_is_blocked(self):
        report = evaluate_readiness(
            integration_state=state(), quota_summary=QUOTA,
            handoff_manifest=HANDOFF, training_authorized=True, cuda_available=False,
        )
        self.assertIn("cuda_device_available_for_extended_run", report["blockers"])


if __name__ == "__main__":
    unittest.main()
