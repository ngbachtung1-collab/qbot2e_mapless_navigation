"""Synthetic checks for the immutable Scenario Manager facade."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training_manager_scenario import LiveResetBinding, LiveResetBindingError, ScenarioManager


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "dataset/scenario_design/results/handoff_approved/scenario_manifest.jsonl"
INDEX = ROOT / "dataset/scenario_design/generated/materialization_index.json"


class ScenarioManagerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manager = ScenarioManager(MANIFEST, INDEX)

    def test_train_selection_never_returns_holdout(self) -> None:
        row = self.manager.select_train(seed=20261016)
        self.assertEqual(row["partition"], "TRAIN_POOL")

    def test_scene_handle_is_hash_verified(self) -> None:
        row = self.manager.select_train(seed=7)
        handle = self.manager.scene_handle(row["scenario_instance_id"])
        self.assertTrue(Path(handle.generated_world_path).is_file())
        request = self.manager.reset_request(row["scenario_instance_id"], 9)
        self.assertEqual(request["status"], "BLOCKED_LIVE_RESET_BINDING")

    def test_live_reset_requires_selected_world_acknowledgement(self) -> None:
        row = self.manager.select_train(seed=8)
        handle = self.manager.scene_handle(row["scenario_instance_id"])
        binding = LiveResetBinding(lambda selected, seed: {
            "service_reply": True, "generated_world_sha256": selected.generated_world_sha256,
            "ready_entities": ["qbot2e", "goal_marker"], "seed": seed,
        })
        manager = ScenarioManager(MANIFEST, INDEX, binding)
        self.assertEqual(manager.load(row["scenario_instance_id"])["status"], "READY_FOR_LIVE_RESET")
        self.assertEqual(
            manager.reset_request(row["scenario_instance_id"], 9)["status"],
            "RESET_ACKNOWLEDGED",
        )
        with self.assertRaises(LiveResetBindingError):
            LiveResetBinding(lambda selected, seed: {"service_reply": True,
                "generated_world_sha256": "wrong", "ready_entities": ["qbot2e"]}).reset(handle, 9)


if __name__ == "__main__":
    unittest.main()
