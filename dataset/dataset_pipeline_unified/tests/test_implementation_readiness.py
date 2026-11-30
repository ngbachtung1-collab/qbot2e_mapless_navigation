#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from implementation_readiness import assess


class ImplementationReadinessTests(unittest.TestCase):
    def test_unapproved_group_blocks_implementation(self):
        result = assess({"scenario": {"status": "REQUIRES_USER_DECISION", "required": ["ranges"]}})
        self.assertEqual(result["status"], "BLOCKED_PRE_IMPLEMENTATION")
        self.assertEqual(result["blockers"][0]["group"], "scenario")

    def test_only_explicit_clear_statuses_allow_readiness(self):
        result = assess({"scenario": {"status": "APPROVED", "required": ["ranges"]},
                         "source": {"status": "VERIFIED", "required": ["clock"]}})
        self.assertEqual(result["status"], "READY_FOR_IMPLEMENTATION")
        self.assertEqual(result["blocking_group_count"], 0)

    def test_nested_decision_groups_are_not_ignored(self):
        result = assess({"decisions": {"history": {"status": "REQUIRES_USER_DECISION", "required": ["protocol"]}},
                         "acceptance": {"status": "REQUIRES_USER_ACCEPTANCE", "required": ["review"]}})
        self.assertEqual(result["blocking_group_count"], 2)
        self.assertEqual({row["group"] for row in result["blockers"]}, {"history", "acceptance"})

    def test_operational_binding_remains_blocking_after_design_consensus(self):
        result = assess({"decisions": {"scenario": {"status": "ACCEPTED_DESIGN"}},
                         "operational_bindings": {"teleop": {"status": "REQUIRES_SOURCE_EVIDENCE", "required": ["keyup"]}}})
        self.assertEqual(result["status"], "BLOCKED_PRE_IMPLEMENTATION")
        self.assertEqual(result["blockers"][0]["group"], "teleop")


if __name__ == "__main__":
    unittest.main()
