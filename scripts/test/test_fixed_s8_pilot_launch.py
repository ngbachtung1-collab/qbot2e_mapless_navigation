from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
LAUNCH = ROOT / "launch/lab_qbot2e_fixed_s8_pilot.launch.py"


class FixedS8PilotLaunchSurfaceTest(unittest.TestCase):
    def test_is_opt_in_and_bounded_without_persistence(self):
        source = LAUNCH.read_text(encoding="utf-8")
        self.assertIn('"pilot_execution_enabled", default_value="false"', source)
        self.assertIn('"maximum_environment_steps": LaunchConfiguration("pilot_maximum_environment_steps")', source)
        self.assertIn('"pilot_maximum_environment_steps", default_value="1"', source)
        self.assertIn('"maximum_episodes": "1"', source)
        self.assertIn('"resume_training": "false"', source)
        self.assertIn('"approved_pool_enabled": "false"', source)
        self.assertIn('"training_observer_enabled": "false"', source)
        self.assertIn('"persist_training_state": "false"', source)
        self.assertIn('"unified_ledger_enabled": "true"', source)
        self.assertIn('"capture_enabled": "true"', source)

    def test_uses_one_shared_artifact_root_and_fixed_s8_inputs(self):
        source = LAUNCH.read_text(encoding="utf-8")
        self.assertIn('PathJoinSubstitution([artifact_root, "level_a.jsonl"])', source)
        self.assertIn('PathJoinSubstitution([artifact_root, "capture"])', source)
        self.assertIn('PathJoinSubstitution([artifact_root, "metrics"])', source)
        self.assertIn('"approved_scenario_manifest": manifest', source)
        self.assertIn('"fixed_s8_manifest": manifest', source)
        self.assertIn('"fixed_s8_handoff_index": LaunchConfiguration("fixed_s8_handoff_index")', source)
        self.assertIn('"runtime_preflight_only": "false"', source)
        self.assertIn('"fixed_s8_use_loaded_world_for_first_episode": "true"', source)
        self.assertIn('"handler_reset_authority_enabled": "true"', source)
        self.assertIn('"handler_readiness_evidence_enabled": "true"', source)
        self.assertIn('"handler_readiness_only": LaunchConfiguration("handler_readiness_only")', source)
        self.assertIn('"handler_scenario_purpose": LaunchConfiguration("handler_scenario_purpose")', source)


if __name__ == "__main__":
    unittest.main()
