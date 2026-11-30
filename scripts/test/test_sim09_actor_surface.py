#!/usr/bin/env python3
import unittest
from pathlib import Path
import yaml


class Sim09ActorSurfaceTests(unittest.TestCase):
    def test_native_sim09_actor_is_h9_and_dry_run_by_default(self):
        path = Path(__file__).resolve().parents[2] / "params" / "qbot2e_sim09_actor.yaml"
        params = yaml.safe_load(path.read_text())["qbot2e_sim09_actor"]["ros__parameters"]
        self.assertEqual(params["history_length"], 9)
        self.assertFalse(params["enable_motion"])
        self.assertEqual(params["command_topic"], "/qbot2e/policy_cmd_vel")


if __name__ == "__main__":
    unittest.main()
