"""Fixed-batch parity: manager adapter must not change native TLD3 math."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tld3_td3 import TD3Config, TLD3Agent
from training_manager_replay import SourceAwareReplay
from training_manager_training import TrainingManager


class TrainingAdapterParityTest(unittest.TestCase):
    def test_adapter_delegates_identical_fixed_batch_update(self) -> None:
        rng = np.random.default_rng(1)
        batch = {
            "state_sequence": rng.normal(size=(4, 9, 22)).astype(np.float32),
            "next_state_sequence": rng.normal(size=(4, 9, 22)).astype(np.float32),
            "action": np.column_stack((rng.random(4), rng.uniform(-1, 1, 4))).astype(np.float32),
            "reward": rng.normal(size=(4, 1)).astype(np.float32),
            "done": np.zeros((4, 1), dtype=np.float32),
        }
        batch["current_state"] = batch["state_sequence"][:, -1, :].copy()
        entries = [{"transition_id": f"t{i}", "replay_source": "EXPERT", "partition": "TRAIN_POOL", "history_status": "SOURCE_TRUE"} for i in range(4)]
        config = TD3Config(history_length=9, batch_size=4, warmup_transitions=4)
        baseline = TLD3Agent(config, device="cpu", seed=5)
        managed = TLD3Agent(config, device="cpu", seed=5)
        torch.manual_seed(99)
        expected = baseline.update(batch)
        manager = TrainingManager(managed, SourceAwareReplay(entries, "b1"), lambda _: batch)
        torch.manual_seed(99)
        actual = manager.update_from_snapshot(
            experiment_id="e", training_update_id="u", batch_size=4,
            stage_sampler_config={"replacement": False, "on_missing_stratum": "FAIL_CLOSED", "source_weights": {"EXPERT": 1, "FREE_EXPLORE": 0, "ONLINE_TRAINING": 0}},
            replay_snapshot_id="b1", rng_state=1,
        ).metrics
        self.assertEqual(actual.critic_update, expected.critic_update)
        self.assertEqual(actual.actor_update, expected.actor_update)
        self.assertAlmostEqual(actual.critic1_loss, expected.critic1_loss, places=7)
        self.assertAlmostEqual(actual.critic2_loss, expected.critic2_loss, places=7)


if __name__ == "__main__":
    unittest.main()
