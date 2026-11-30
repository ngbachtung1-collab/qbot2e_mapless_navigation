import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.expert_collection import (encode_accepted_tick, parse_accepted_tick,
                                  encode_closed_tick, parse_closed_tick)


class ExpertTickContractTests(unittest.TestCase):
    def test_round_trip(self):
        payload = encode_accepted_tick(
            identity={"run_id": "R", "episode_id": 1, "step_id": 2,
                      "scenario_instance_id": "S", "source_epoch_id": "E"},
            tick_start_ns=10, observation_source_stamp_ns=20,
            goal_distance_m=1.5, nearest_depth_normalized=0.25)
        value = parse_accepted_tick(payload)
        self.assertEqual((value["step_id"], value["clock_domain"]),
                         (2, "STEADY_MONOTONIC_NS"))

    def test_rejects_out_of_range_depth(self):
        with self.assertRaisesRegex(ValueError, r"\[0,1\]"):
            encode_accepted_tick(
                identity={"run_id": "R", "episode_id": 1, "step_id": 2,
                          "scenario_instance_id": "S", "source_epoch_id": "E"},
                tick_start_ns=10, observation_source_stamp_ns=20,
                goal_distance_m=1.5, nearest_depth_normalized=1.1)

    def test_closed_tick_round_trip(self):
        payload = encode_closed_tick(row={
            "run_id": "R", "episode_id": 1, "step_id": 2,
            "observation_tp1_source_stamp_ns": 20, "terminated": True,
            "truncated": False, "terminal_reason": "GOAL"})
        self.assertEqual(parse_closed_tick(payload)["terminal_reason"], "GOAL")
