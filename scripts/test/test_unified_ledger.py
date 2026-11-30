#!/usr/bin/env python3
import json
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unified_ledger import AppendOnlyLedger, canonical_sha256


class UnifiedLedgerTests(unittest.TestCase):
    def test_append_chain_is_immutable_and_reopens(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "level_a.jsonl"
            first = AppendOnlyLedger(path).append({"ledger_row_id": "r:1:0", "value": 1})
            second = AppendOnlyLedger(path).append({"ledger_row_id": "r:1:1", "value": 2})
            self.assertIsNone(first["previous_ledger_row_sha256"])
            self.assertEqual(second["previous_ledger_row_sha256"], first["ledger_row_sha256"])
            persisted = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(persisted[1]["ledger_row_sha256"], canonical_sha256({key: value for key, value in persisted[1].items() if key != "ledger_row_sha256"}))

    def test_missing_identity_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "ledger_row_id"):
                AppendOnlyLedger(Path(directory) / "level_a.jsonl").append({})


if __name__ == "__main__":
    unittest.main()
