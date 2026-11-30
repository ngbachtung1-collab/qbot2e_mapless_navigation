import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.expert_collection import Sim09ShadowActor
from core.networks import TLD3Actor, TwinCritic


class Sim09ShadowActorTests(unittest.TestCase):
    def test_legacy_actor_is_saturated_in_sim09_units(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "trained_legacy.pt"
            actor = TLD3Actor(hidden_dim=128)
            critics = TwinCritic()
            torch.save({
                "format": "qbot2e_tld3_checkpoint_v1",
                "config": {"history_length": 9, "warmup_transitions": 1,
                           "maximum_linear_speed_mps": 0.5,
                           "maximum_angular_speed_radps": 1.0},
                "environment_steps": 2, "actor_updates": 1, "critic_updates": 1,
                "actor": actor.state_dict(), "actor_target": actor.state_dict(),
                "critics": critics.state_dict(), "critics_target": critics.state_dict(),
            }, path)
            shadow = Sim09ShadowActor(path)
            proposal = shadow.propose(np.zeros((9, 22), dtype=np.float32))
        self.assertEqual(proposal["actor_output_status"], "SHADOW_FROZEN_ACTOR")
        self.assertLessEqual(abs(proposal["sim09_physical_action"][1]), 1.0 + 1e-6)
        self.assertAlmostEqual(
            proposal["actor_angular_saturation"]["normalized_sim09_cap"], 1.0 / 1.57
        )

    def test_history_shape_fails_closed(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "trained_legacy.pt"
            actor = TLD3Actor(hidden_dim=128)
            critics = TwinCritic()
            torch.save({
                "format": "qbot2e_tld3_checkpoint_v1",
                "config": {"history_length": 9, "warmup_transitions": 1,
                           "maximum_linear_speed_mps": 0.5,
                           "maximum_angular_speed_radps": 1.0},
                "environment_steps": 2, "actor_updates": 1, "critic_updates": 1,
                "actor": actor.state_dict(), "actor_target": actor.state_dict(),
                "critics": critics.state_dict(), "critics_target": critics.state_dict(),
            }, path)
            shadow = Sim09ShadowActor(path)
            with self.assertRaisesRegex(ValueError, "history shape"):
                shadow.propose(np.zeros((8, 22), dtype=np.float32))
