#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth_stage_contract import build_depth_stage_index


def training(ep, mode="FROZEN", noise=False):
    return {"run_id": f"T{ep}", "collection_phase": "TRAINING", "training_session_id": "T",
            "global_completed_training_episode": ep, "controller_mode": mode,
            "action_noise_enabled": noise, "checkpoint_id": "c"}


class DepthStageContractTests(unittest.TestCase):
    def test_required_n2_membership_and_intentional_exploration_overlap(self):
        runs = [training(1, "RANDOM_WARMUP"), training(2), training(3), training(4), training(5),
                {"run_id": "I", "collection_phase": "INFERENCE", "evaluation_protocol_id": "STRUCTURED", "action_noise_enabled": False, "checkpoint_id": "i"},
                {"run_id": "F", "collection_phase": "FREE_ROAMING", "action_noise_enabled": False, "checkpoint_id": "f"}]
        result = build_depth_stage_index(runs, {"training_session_id": "T", "episode_interval_n": 2, "milestone_max_completed_episode": 5})
        by_view = {}
        for row in result["rows"]: by_view.setdefault(row["phase_view_id"], set()).add(row["run_id"])
        self.assertEqual(by_view["TRAIN_THROUGH_2"], {"T1", "T2"})
        self.assertEqual(by_view["TRAIN_THROUGH_4"], {"T1", "T2", "T3", "T4"})
        self.assertEqual(by_view["TRAIN_INTERVAL_3_4"], {"T3", "T4"})
        self.assertEqual(by_view["TRAIN_PARTIAL_5"], {"T1", "T2", "T3", "T4", "T5"})
        self.assertEqual(by_view["EXPLORATORY"], {"T1"})
        self.assertNotIn("I", by_view["TRAIN_THROUGH_2"])

    def test_missing_counter_is_phase_unknown(self):
        run = training(1); run["global_completed_training_episode"] = None
        result = build_depth_stage_index([run], {"training_session_id": "T", "episode_interval_n": 2, "milestone_max_completed_episode": 2})
        self.assertEqual(result["phase_unknown_run_ids"], ["T1"])
        self.assertEqual(result["rows"], [])

    def test_missing_interval_or_counter_blocks_whole_stage(self):
        self.assertEqual(build_depth_stage_index([], {"training_session_id": "T", "milestone_max_completed_episode": 2})["status"], "BLOCKED_EPISODE_INTERVAL_N")
        self.assertEqual(build_depth_stage_index([], {"training_session_id": "T", "episode_interval_n": 2})["status"], "BLOCKED_EPISODE_COUNTER")

    def test_inference_requires_structured_and_exploration_free(self):
        runs = [{"run_id": "bad", "collection_phase": "INFERENCE", "evaluation_protocol_id": "STRUCTURED", "action_noise_enabled": True, "checkpoint_id": "x"},
                {"run_id": "good", "collection_phase": "INFERENCE", "evaluation_protocol_id": "STRUCTURED", "action_noise_enabled": False, "checkpoint_id": "x"}]
        result = build_depth_stage_index(runs, {"training_session_id": "T", "episode_interval_n": 2, "milestone_max_completed_episode": 2})
        self.assertEqual([r["run_id"] for r in result["rows"] if r["phase_kind"] == "INFERENCE"], ["good"])

    def test_free_roaming_is_never_a_training_view(self):
        run = {"run_id": "F", "collection_phase": "FREE_ROAMING", "action_noise_enabled": False, "checkpoint_id": "f"}
        result = build_depth_stage_index([run], {"training_session_id": "T", "episode_interval_n": 2, "milestone_max_completed_episode": 2})
        self.assertEqual([(r["phase_view_id"], r["run_id"]) for r in result["rows"]], [("FREE_ROAMING@f", "F")])


if __name__ == "__main__":
    unittest.main()
