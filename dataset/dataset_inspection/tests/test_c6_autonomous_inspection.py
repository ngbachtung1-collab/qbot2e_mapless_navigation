#!/usr/bin/env python3
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c6_autonomous_inspection import _canonical_sha256, build_inspection


class C6AutonomousInspectionTests(unittest.TestCase):
    def _row(self, identity: str, run: str, step: int, terminal: str = "NONE"):
        row = {
            "ledger_row_id": identity, "run_id": run, "scenario_instance_id": "scene-1",
            "scenario_family_id": "OPEN_GOAL_APPROACH", "collection_phase": "AUTONOMOUS_EXPLORATION",
            "step_id": step, "terminal_reason": terminal, "reward_total": -1.0,
            "actor_output_status": "SHADOW_FROZEN_ACTOR", "actor_pre_noise_proposal": [0.1, -0.2],
        }
        row["ledger_row_sha256"] = _canonical_sha256(row)
        return row

    def test_exact_manifest_rows_generate_partial_inventory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "collection/level_a.jsonl"
            source.parent.mkdir()
            rows = [self._row("r:0", "r", 0), self._row("r:1", "r", 1, "GOAL")]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            inclusions = root / "inclusions.jsonl"
            inclusions.write_text("".join(json.dumps({
                "source_level_a_path": "collection/level_a.jsonl", "source_ledger_row_id": row["ledger_row_id"],
                "level_a_row_sha256": row["ledger_row_sha256"], "run_id": "r", "scenario_instance_id": "scene-1",
            }) + "\n" for row in rows), encoding="utf-8")
            catalog = root / "catalog"
            catalog.mkdir()
            (catalog / "approved.jsonl").write_text(json.dumps({
                "approval_state": "APPROVED", "scenario_instance_id": "scene-1", "configuration_hash": None,
                "source_scenario_id": None, "primary_family": "OPEN_GOAL_APPROACH", "subtype_path": [], "challenge_tags": [],
            }) + "\n", encoding="utf-8")
            result = build_inspection(root, inclusions, root / "out", catalog)
            self.assertEqual(result["verified_transition_count"], 2)
            self.assertEqual(result["classification"]["status"], "PASS_REAL_EXACT_D1B")
            outcomes = json.loads((root / "out/outcomes.json").read_text(encoding="utf-8"))
            self.assertEqual(outcomes["run_terminal_outcomes"], {"GOAL": 1})

    def test_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "collection/level_a.jsonl"
            source.parent.mkdir()
            row = self._row("r:0", "r", 0)
            source.write_text(json.dumps(row) + "\n", encoding="utf-8")
            inclusions = root / "inclusions.jsonl"
            inclusions.write_text(json.dumps({
                "source_level_a_path": "collection/level_a.jsonl", "source_ledger_row_id": "r:0",
                "level_a_row_sha256": "bad", "run_id": "r", "scenario_instance_id": "scene-1",
            }) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inclusion hash mismatch"):
                build_inspection(root, inclusions, root / "out")


if __name__ == "__main__":
    unittest.main()
