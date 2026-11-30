import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from history_contract import reconstruct_transition_histories
from history_reference import build_history_source_reference


def row(step):
    return {"episode_id": "e", "step_id": step, "observation_t": [float(step)]}


class HistoryReferenceTests(unittest.TestCase):
    def test_source_true_reference_contains_only_lineage(self):
        result = reconstruct_transition_histories([row(i) for i in range(4)], 2, 2)
        reference = build_history_source_reference(result, 2)
        self.assertEqual(reference, {"status": "SOURCE_TRUE", "history_length": 2,
                                     "history_t_step_ids": [1, 2], "history_tp1_step_ids": [2, 3]})

    def test_incomplete_history_is_explicit(self):
        result = reconstruct_transition_histories([row(i) for i in range(3)], 2, 2)
        self.assertEqual(build_history_source_reference(result, 2)["status"], "INSUFFICIENT_HISTORY_CONTEXT")


if __name__ == "__main__":
    unittest.main()
