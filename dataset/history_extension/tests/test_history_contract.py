#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from history_contract import reconstruct_history, reconstruct_transition_histories


def row(step, episode="ep-1"):
    return {"episode_id": episode, "step_id": step, "observation_t": [float(step), 0.0]}


class HistoryContractTests(unittest.TestCase):
    def test_h3_at_step4_and_next_step5_match_chronology(self):
        rows = [row(index) for index in range(6)]
        self.assertEqual(reconstruct_history(rows, 4, 3).source_step_ids, (2, 3, 4))
        self.assertEqual(reconstruct_history(rows, 5, 3).source_step_ids, (3, 4, 5))

    def test_start_padding_uses_only_verified_first_observation(self):
        result = reconstruct_history([row(0), row(1)], 1, 4)
        self.assertEqual(result.status, "OK")
        self.assertEqual(result.source_step_ids, (0, 0, 0, 1))

    def test_gap_is_blocked_not_interpolated(self):
        result = reconstruct_history([row(0), row(2)], 2, 2)
        self.assertEqual(result.status, "INSUFFICIENT_HISTORY_CONTEXT")
        self.assertEqual(result.reason, "NONCONSECUTIVE_SOURCE_STEPS")

    def test_episode_boundary_is_blocked(self):
        result = reconstruct_history([row(0, "ep-1"), row(1, "ep-2")], 1, 2)
        self.assertEqual(result.status, "INSUFFICIENT_HISTORY_CONTEXT")
        self.assertEqual(result.reason, "CROSSES_EPISODE_BOUNDARY")

    def test_transition_pair_has_source_true_current_and_next_histories(self):
        result = reconstruct_transition_histories([row(index) for index in range(6)], 4, 3)
        self.assertEqual(result.status, "OK")
        self.assertEqual(result.history_t.source_step_ids, (2, 3, 4))
        self.assertEqual(result.history_tp1.source_step_ids, (3, 4, 5))

    def test_transition_without_successor_is_not_fabricated(self):
        result = reconstruct_transition_histories([row(index) for index in range(5)], 4, 3)
        self.assertEqual(result.status, "INSUFFICIENT_HISTORY_CONTEXT")
        self.assertEqual(result.reason, "NEXT_SOURCE_STEP_NOT_RECORDED")


if __name__ == "__main__":
    unittest.main()
