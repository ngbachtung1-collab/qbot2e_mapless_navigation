#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quota_contract import evaluate_quotas


def accepted(transition_id, origin, outcome="GOAL", approved=True):
    return {"transition_id": transition_id, "origin": origin, "accepted": True,
            "replay_eligible": True, "episode_outcome": outcome,
            "expert_quality_approved": approved}


class QuotaContractTests(unittest.TestCase):
    def test_exact_separate_quotas_can_freeze(self):
        rows = [accepted("e1", "EXPERT_KEYBOARD"), accepted("e2", "EXPERT_KEYBOARD")]
        rows += [accepted(f"a{i}", "AUTONOMOUS_EXPLORATION", outcome="COLLISION") for i in range(3)]
        result = evaluate_quotas(rows, expert_target=2, autonomous_target=3)
        self.assertEqual(result["status"], "READY_TO_FREEZE")
        self.assertTrue(result["freeze_allowed"])

    def test_unmet_quota_does_not_freeze(self):
        result = evaluate_quotas([accepted("e1", "EXPERT_KEYBOARD")], 2, 1)
        self.assertEqual(result["status"], "BLOCKED_QUOTA")
        self.assertFalse(result["freeze_allowed"])

    def test_failed_or_unapproved_expert_is_rejected(self):
        rows = [accepted("e1", "EXPERT_KEYBOARD", outcome="COLLISION"), accepted("e2", "EXPERT_KEYBOARD", approved=False)]
        result = evaluate_quotas(rows, 1, 1)
        self.assertEqual(result["rejected_counts"]["EXPERT_QUALITY_REJECTED"], 2)

    def test_inference_never_counts_toward_autonomous_quota(self):
        result = evaluate_quotas([accepted("i1", "INFERENCE")], 1, 1)
        self.assertEqual(result["rejected_counts"]["OUT_OF_SCOPE_ORIGIN"], 1)


if __name__ == "__main__":
    unittest.main()
