import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim09_checkpoint_compatibility import actor_angular_saturation_scale, inspect_checkpoint


def state(width: int) -> dict[str, torch.Tensor]:
    return {
        "lstm.weight_ih_l0": torch.zeros(512, 22),
        "lstm.weight_hh_l0": torch.zeros(512, 128),
        "fc1.weight": torch.zeros(width, 128),
        "fc2.weight": torch.zeros(width, width),
        "output_layer.weight": torch.zeros(2, width),
    }


class CheckpointCompatibilityTests(unittest.TestCase):
    def write_checkpoint(self, root: str, *, angular: float = 1.57, updates: int = 4) -> Path:
        path = Path(root) / "checkpoint.pt"
        actor = state(128)
        torch.save(
            {
                "format": "qbot2e_tld3_checkpoint_v1",
                "config": {
                    "history_length": 9,
                    "warmup_transitions": 10,
                    "maximum_linear_speed_mps": 0.5,
                    "maximum_angular_speed_radps": angular,
                },
                "environment_steps": 20,
                "actor_updates": updates,
                "critic_updates": 8,
                "actor": actor,
                "actor_target": actor,
                "critics": {"q1": torch.zeros(1)},
                "critics_target": {"q1": torch.zeros(1)},
            },
            path,
        )
        return path

    def test_supported_legacy_checkpoint_passes_when_ranges_match(self):
        with tempfile.TemporaryDirectory() as root:
            report = inspect_checkpoint(self.write_checkpoint(root))
        self.assertTrue(report["compatible"])
        self.assertEqual(report["architecture"], "SUPPORTED_LEGACY_128_MIGRATION")

    def test_range_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as root:
            report = inspect_checkpoint(self.write_checkpoint(root, angular=1.0))
        self.assertFalse(report["compatible"])
        self.assertIn("angular_range_matches_runtime", report["blockers"])

    def test_untrained_actor_fails_closed(self):
        with tempfile.TemporaryDirectory() as root:
            report = inspect_checkpoint(self.write_checkpoint(root, updates=0))
        self.assertFalse(report["compatible"])
        self.assertIn("trained_actor", report["blockers"])

    def test_untrained_checkpoint_can_pass_resume_contract_only(self):
        with tempfile.TemporaryDirectory() as root:
            report = inspect_checkpoint(
                self.write_checkpoint(root, updates=0), require_trained=False
            )
        self.assertTrue(report["compatible"])

    def test_narrower_actor_range_can_be_preserved_by_explicit_saturation(self):
        with tempfile.TemporaryDirectory() as root:
            report = inspect_checkpoint(
                self.write_checkpoint(root, angular=1.0),
                allow_actor_angular_saturation=True,
            )
        self.assertTrue(report["compatible"])
        self.assertEqual(report["status"], "COMPATIBLE_WITH_ACTOR_ANGULAR_SATURATION")
        self.assertAlmostEqual(
            report["actor_angular_saturation"]["normalized_sim09_cap"], 1.0 / 1.57
        )
        self.assertEqual(report["blockers"], [])

    def test_saturation_rejects_wider_checkpoint_range(self):
        with self.assertRaisesRegex(ValueError, "exceeds"):
            actor_angular_saturation_scale(2.0, 1.57)


if __name__ == "__main__":
    unittest.main()
