#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ledger_contract import validate_atomic_step, validate_episode_order


def row(*, step=0, phase="EXPERT_KEYBOARD", pressed=True, start=10, end=20):
    return {
        "run_id": "run-1", "episode_id": "episode-1", "scenario_instance_id": "CAND_1",
        "step_id": step, "collection_phase": phase, "control_tick_start_ns": start,
        "control_tick_end_ns": end, "observation_t": [0.0] * 22,
        "observation_tp1": [0.1] * 22, "normalized_action_executed": [0.5, 0.0],
        "reward_total": 0.0, "terminated": False, "truncated": False,
        "terminal_reason": "NONE", "keyboard_pressed": pressed,
        "actor_output_status": "ACTOR_NOT_AVAILABLE", "actor_missing_reason": "NO_CHECKPOINT",
    }


class LedgerContractTests(unittest.TestCase):
    def test_held_key_row_is_valid(self):
        self.assertEqual(validate_atomic_step(row()), [])

    def test_pre_or_post_release_expert_row_is_rejected(self):
        codes = {v.code for v in validate_atomic_step(row(pressed=False))}
        self.assertIn("EXPERT_WITHOUT_HELD_KEY", codes)

    def test_autonomous_row_does_not_require_key(self):
        self.assertEqual(validate_atomic_step(row(phase="AUTONOMOUS_EXPLORATION", pressed=False)), [])

    def test_missing_actor_reason_is_rejected(self):
        candidate = row()
        candidate.pop("actor_missing_reason")
        codes = {v.code for v in validate_atomic_step(candidate)}
        self.assertIn("ACTOR_MISSING_REASON_REQUIRED", codes)

    def test_no_temporal_gap_is_silently_bridged(self):
        codes = {v.code for v in validate_episode_order([row(step=0), row(step=2, start=25, end=35)])}
        self.assertIn("NONCONSECUTIVE_STEP", codes)


if __name__ == "__main__":
    unittest.main()
