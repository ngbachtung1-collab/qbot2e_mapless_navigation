from __future__ import annotations

from pathlib import Path
import hashlib
import json
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.scenario_manager import FixedScenarioSampler, S8RuntimeScenarioError, load_s8_runtime_scenario


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "dataset/scenario_design/results/handoff_approved/scenario_manifest.jsonl"
INDEX = ROOT / "dataset/scenario_design/generated/materialization_index.json"


class S8RuntimeScenarioTest(unittest.TestCase):
    def test_loads_hash_bound_train_scenario_and_fixed_sampler(self) -> None:
        runtime = load_s8_runtime_scenario(
            manifest_path=MANIFEST, materialization_index_path=INDEX,
            scenario_instance_id="CAND_4a5f35b3c0e23d86",
        )
        self.assertEqual(runtime.source_scenario_id, "S001")
        self.assertEqual(runtime.spec.obstacles[0].name, "O01")
        self.assertEqual(FixedScenarioSampler(runtime.spec).sample_training(), runtime.spec)
        self.assertEqual(hashlib.sha256(Path(runtime.world_path).read_bytes()).hexdigest(), runtime.world_sha256)

    def test_all_train_pool_scenarios_are_runtime_loadable(self) -> None:
        rows = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]
        train_rows = [row for row in rows if row["partition"] == "TRAIN_POOL"]
        self.assertEqual(len(train_rows), 66)
        for row in train_rows:
            runtime = load_s8_runtime_scenario(
                manifest_path=MANIFEST,
                materialization_index_path=INDEX,
                scenario_instance_id=row["scenario_instance_id"],
            )
            self.assertEqual(runtime.configuration_hash, row["configuration_hash"])

    def test_rejects_launch_world_mismatch_and_holdout_training(self) -> None:
        with self.assertRaises(S8RuntimeScenarioError):
            load_s8_runtime_scenario(
                manifest_path=MANIFEST, materialization_index_path=INDEX,
                scenario_instance_id="CAND_4a5f35b3c0e23d86", expected_world_path=ROOT / "worlds/lab_training.sdf",
            )
        holdout = next(json.loads(line)["scenario_instance_id"] for line in MANIFEST.read_text().splitlines()
                       if json.loads(line)["partition"] != "TRAIN_POOL")
        with self.assertRaises(S8RuntimeScenarioError):
            load_s8_runtime_scenario(
                manifest_path=MANIFEST, materialization_index_path=INDEX,
                scenario_instance_id=holdout,
            )


if __name__ == "__main__":
    unittest.main()
