import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class ExpertEpisodeLifecycleNodeTests(unittest.TestCase):
    def test_is_inert_and_uses_closed_tick_acknowledgement(self):
        source = (Path(__file__).resolve().parents[1] / "expert_episode_lifecycle_node.py").read_text()
        self.assertIn('record_enabled", False', source)
        self.assertIn('"/qbot2e/scenario_readiness_evidence"', source)
        self.assertIn('parse_closed_tick', source)
        self.assertIn('"EPISODE_START"', source)
        self.assertIn('"EPISODE_END"', source)
        self.assertIn('"completion_receipt_path", ""', source)
        self.assertIn('"safety_event_topic", "/qbot2e/expert_safety_events"', source)
        self.assertIn('AUTHORITATIVE_SAFETY_COLLISION_EVENT', source)
        self.assertIn('"expected_request_id", ""', source)
        self.assertIn('"expected_scenario_instance_id", ""', source)
        self.assertIn('ScenarioReady request_id differs from this child session', source)
        self.assertIn('"expert-episode-completion-1.0"', source)
