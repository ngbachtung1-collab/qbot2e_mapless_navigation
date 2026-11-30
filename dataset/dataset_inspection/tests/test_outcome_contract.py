#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from outcome_contract import episode_distribution, provenance_contingency, transition_distribution, unavailable_distribution


RUNS = [
    {"run_id": "R1", "primary_family": "FRONTAL", "replay_origin": "EXPERT", "terminal_outcome": "GOAL"},
    {"run_id": "R2", "primary_family": "FRONTAL", "replay_origin": "NOMINAL", "terminal_outcome": "COLLISION"},
    {"run_id": "R3", "primary_family": "OPEN", "replay_origin": "NOMINAL", "terminal_outcome": "GOAL"},
]


class OutcomeContractTests(unittest.TestCase):
    def test_required_episode_fixture_and_zero_categories(self):
        rows = episode_distribution(RUNS)
        whole = {(r["scope"], r["outcome"]): r for r in rows}
        self.assertEqual(whole[("WHOLE_INVENTORY", "GOAL")]["numerator"], 2)
        self.assertEqual(whole[("WHOLE_INVENTORY", "GOAL")]["denominator"], 3)
        self.assertEqual(whole[("WHOLE_INVENTORY", "TIMEOUT")]["numerator"], 0)
        frontal = {(r["scope"], r["outcome"]): r for r in rows}
        self.assertEqual(frontal[("FRONTAL", "COLLISION")]["fraction"], .5)

    def test_transition_population_is_not_episode_population(self):
        transitions = [{"transition_id": f"a{i}", "run_id": "R1"} for i in range(4)] + [{"transition_id": "b", "run_id": "R2"}] + [{"transition_id": f"c{i}", "run_id": "R3"} for i in range(2)]
        rows = {r["outcome"]: r for r in transition_distribution(transitions, RUNS)}
        self.assertEqual((rows["GOAL"]["numerator"], rows["GOAL"]["denominator"]), (6, 7))
        self.assertEqual(rows["COLLISION"]["numerator"], 1)

    def test_orphan_transition_is_retained_as_unknown(self):
        rows = {r["outcome"]: r for r in transition_distribution([{"transition_id": "x", "run_id": "missing"}], RUNS)}
        self.assertEqual(rows["UNKNOWN"]["numerator"], 1)
        self.assertEqual(rows["UNKNOWN"]["denominator"], 1)

    def test_origin_outcome_table_is_complete_and_flags_failed_expert(self):
        rows = provenance_contingency(RUNS)
        self.assertEqual(len(rows), 15)
        finding = [r for r in provenance_contingency(RUNS + [{"run_id": "bad", "replay_origin": "EXPERT", "terminal_outcome": "COLLISION"}]) if r["replay_origin"] == "EXPERT" and r["outcome"] == "COLLISION"][0]
        self.assertTrue(finding["curation_audit_finding"])

    def test_missing_replay_source_cannot_be_histogrammed(self):
        result = unavailable_distribution("O4", "NO_SAMPLED_UPDATE_LOG")
        self.assertEqual(result["calculation_status"], "NOT_OBSERVABLE")
        self.assertTrue(result["no_inferred_histogram"])


if __name__ == "__main__":
    unittest.main()
