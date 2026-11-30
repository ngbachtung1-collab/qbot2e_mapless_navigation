from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training_manager_facade import TrainingManagerFacade


ROOT = Path(__file__).resolve().parents[2]


class FacadeTest(unittest.TestCase):
    def test_five_manager_readiness_is_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            facade = TrainingManagerFacade.from_paths(
                scenario_manifest=ROOT / "dataset/scenario_design/results/handoff_approved/scenario_manifest.jsonl",
                materialization_index=ROOT / "dataset/scenario_design/generated/materialization_index.json",
                experiment_registry_root=Path(temporary) / "registry",
            )
            report = facade.readiness()
            self.assertEqual(set(report), {"ScenarioManager", "ExplorationManager", "TrainingManager", "EvaluationManager", "ExperimentManager"})
            self.assertTrue(report["TrainingManager"].startswith("BLOCKED"))


if __name__ == "__main__":
    unittest.main()
