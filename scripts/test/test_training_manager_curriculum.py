from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training_manager_curriculum import CurriculumError, CurriculumManager
from training_manager_scenario import ScenarioManager


ROOT = Path(__file__).resolve().parents[2]


class CurriculumManagerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        manager = ScenarioManager(ROOT / "dataset/scenario_design/results/handoff_approved/scenario_manifest.jsonl", ROOT / "dataset/scenario_design/generated/materialization_index.json")
        train = manager.select_train(seed=1)["scenario_instance_id"]
        cls.manager = CurriculumManager(manager, [{"stage_id": "easy", "allowed_scenario_ids": [train], "fixed_random_seed": 4, "source_sampler_config_id": "sampler-v1", "progression_rule": {"threshold_values": "UNSET"}}])

    def test_selection_is_train_only_and_repeatable(self) -> None:
        self.assertEqual(self.manager.select_world("easy", 2), self.manager.select_world("easy", 2))
        self.assertEqual(self.manager.select_world("easy", 2)["partition"], "TRAIN_POOL")

    def test_unset_gate_is_blocked(self) -> None:
        self.assertEqual(self.manager.advancement("easy", None)["status"], "BLOCKED_STAGE_GATE")


if __name__ == "__main__":
    unittest.main()
