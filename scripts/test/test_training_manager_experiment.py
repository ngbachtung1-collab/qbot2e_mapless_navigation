from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training_manager_experiment import EvaluationWriteFirewall, ExperimentContractError, ExperimentRegistry


class ExperimentManagerTest(unittest.TestCase):
    def test_firewall_detects_module_mutation(self) -> None:
        actor = torch.nn.Linear(2, 2)
        with tempfile.TemporaryDirectory() as temporary:
            bank = Path(temporary) / "bank.json"
            bank.write_text("[]", encoding="utf-8")
            firewall = EvaluationWriteFirewall({"actor": actor}, [bank])
            firewall.verify()
            with torch.no_grad():
                actor.weight.add_(1.0)
            with self.assertRaisesRegex(ExperimentContractError, "FIREWALL"):
                firewall.verify()

    def test_registry_rejects_overwrite_and_unpaired_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint.pt"
            checkpoint.write_bytes(b"checkpoint")
            registry = ExperimentRegistry(root / "registry")
            config = {"experiment_id": "run-a", "scenario_catalog_hash": "catalog", "owner_acceptance_state": "NOT_STARTED"}
            registry.create_experiment(config)
            with self.assertRaises(ExperimentContractError):
                registry.create_experiment(config)
            registry.register_checkpoint("run-a", "c1", checkpoint, resumable=True)
            self.assertEqual(registry.resume("run-a", "c1")["operation"], "RESUME")
            one = registry.register_evaluation("run-a", {"evaluation_id": "e1", "checkpoint_id": "c1", "protocol_id": "p", "scenario_seed_hash": "x", "write_firewall_status": "PASS"})
            two = {**one, "evaluation_id": "e2", "scenario_seed_hash": "different"}
            with self.assertRaisesRegex(ExperimentContractError, "UNPAIRED"):
                registry.compare([one, two], "p")


if __name__ == "__main__":
    unittest.main()
