#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage_separation_contract import storage_status, validate_level_b_references


HASH_A = "a" * 64
HASH_B = "b" * 64


def rows():
    return [
        {"ledger_row_id": "a", "run_id": "r", "episode_id": "e", "step_id": 0, "row_sha256": HASH_A},
        {"ledger_row_id": "b", "run_id": "r", "episode_id": "e", "step_id": 1, "row_sha256": HASH_B},
    ]


def ref(row_id="a", source_hash=HASH_A, **overrides):
    value = {"ledger_row_id": row_id, "level_a_row_sha256": source_hash, "replay_eligible": True, "decision_reason": "FILTER_DISABLED"}
    value.update(overrides)
    return value


class StorageSeparationContractTests(unittest.TestCase):
    def test_replay_reference_selects_immutable_level_a_without_writing(self):
        result = storage_status(rows(), [ref(), ref("b", HASH_B)])
        self.assertEqual(result["status"], "STORAGE_SEPARATION_VALID")
        self.assertFalse(result["writes_storage"])

    def test_level_b_hash_must_match_level_a_row(self):
        codes = {item.code for item in validate_level_b_references(rows(), [ref(source_hash=HASH_B)])}
        self.assertIn("LEVEL_B_SOURCE_HASH_MISMATCH", codes)

    def test_level_b_cannot_duplicate_transition_payload(self):
        codes = {item.code for item in validate_level_b_references(rows(), [ref(observation_t=[0.0])])}
        self.assertIn("LEVEL_B_PAYLOAD_DUPLICATION_FORBIDDEN", codes)

    def test_non_append_only_level_a_is_blocked(self):
        invalid = rows()
        invalid[1]["step_id"] = 0
        self.assertEqual(storage_status(invalid, [ref(), ref("b", HASH_B)])["status"], "STORAGE_SEPARATION_BLOCKED")


if __name__ == "__main__":
    unittest.main()
