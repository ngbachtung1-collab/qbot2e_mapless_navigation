#!/usr/bin/env python3
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from behavior_contract import derive_motion_signals, propose_whole_run, stable_segment_id


def run(xs, goal_x, yaws=None, outcome=None, source=None):
    yaws = yaws or [0.0] * len(xs)
    return [{"run_id": "R1", "step": i, "t_s": float(i), "x": x, "y": 0.0,
             "yaw": yaws[i], "goal_x": goal_x, "goal_y": 0.0,
             "terminal_outcome": outcome if i == len(xs)-1 else None,
             "terminal_source": source if i == len(xs)-1 else None}
            for i, x in enumerate(xs)]


CAL = {"min_progress_m": 0.25, "min_displacement_m": 0.25, "min_turn_rate_rad_s": 0.1}


class BehaviorContractTests(unittest.TestCase):
    def test_approach_and_regression_are_distinguished(self):
        approach = propose_whole_run(run([0, .5, 1], 2), CAL, 1.1)
        regression = propose_whole_run(run([0, .5, 1], -2), CAL, 1.1)
        self.assertIn("approach", [x["tag"] for x in approach])
        self.assertNotIn("approach", [x["tag"] for x in regression])
        self.assertIn("goal_regression", [x["tag"] for x in regression])
        self.assertAlmostEqual(regression[0]["evidence"]["net_goal_progress_m"], -1.0)

    def test_wrapped_yaw_and_pose_velocity_provenance(self):
        rows = run([0, 0], 1, [math.pi - .1, -math.pi + .1])
        signal = derive_motion_signals(rows, 1.1)[0]
        self.assertAlmostEqual(signal["yaw_delta_rad"], .2)
        self.assertEqual(signal["omega_source"], "DERIVED_POSE_VELOCITY")

    def test_gap_is_not_bridged(self):
        rows = run([0, 1], 2)
        rows[1]["t_s"] = 5.0
        result = propose_whole_run(rows, CAL, 1.1)
        self.assertEqual(result[0]["status"], "NOT_OBSERVABLE")
        self.assertEqual(result[0]["withheld_reason"], "NONFINITE_OR_TIME_GAP")

    def test_uncalibrated_thresholds_never_accept(self):
        result = propose_whole_run(run([0, .5, 1], 2), {}, 1.1)
        self.assertTrue(result)
        self.assertTrue(all(x["status"] == "CANDIDATE_UNCALIBRATED" for x in result))
        self.assertTrue(all(x["review_decision"] is None for x in result))

    def test_authoritative_collision_withholds_collision_approach(self):
        result = propose_whole_run(run([0, .5], 2, outcome="COLLISION", source="CONTACT_EVENT"), CAL, 1.1)
        by_tag = {x["tag"]: x for x in result}
        self.assertEqual(by_tag["collision"]["status"], "CANDIDATE")
        self.assertEqual(by_tag["collision_approach"]["status"], "NOT_OBSERVABLE")

    def test_timeout_is_not_collision(self):
        result = propose_whole_run(run([0, .1], 2, outcome="TIMEOUT", source="TIME_LIMIT"), CAL, 1.1)
        tags = [x["tag"] for x in result]
        self.assertIn("timeout", tags)
        self.assertNotIn("collision", tags)

    def test_segment_ids_are_stable_and_rule_sensitive(self):
        self.assertEqual(stable_segment_id("r", "approach", 0, 2, "v1"),
                         stable_segment_id("r", "approach", 0, 2, "v1"))
        self.assertNotEqual(stable_segment_id("r", "approach", 0, 2, "v1"),
                            stable_segment_id("r", "approach", 0, 2, "v2"))


if __name__ == "__main__":
    unittest.main()
