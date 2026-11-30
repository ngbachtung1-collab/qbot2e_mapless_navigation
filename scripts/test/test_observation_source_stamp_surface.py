from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


class ObservationSourceStampSurfaceTest(unittest.TestCase):
    def test_repeated_depth_frame_is_not_republished_as_new_observation(self):
        source = (ROOT / "scripts/qbot_observation.py").read_text(encoding="utf-8")
        self.assertIn("depth_stamp_ns == self._last_published_depth_stamp_ns", source)
        self.assertIn("self._last_published_depth_stamp_ns = depth_stamp_ns", source)

    def test_capture_uses_exact_accepted_depth_over_reliable_additive_topic(self):
        observation = (ROOT / "scripts/qbot_observation.py").read_text(encoding="utf-8")
        launch = (ROOT / "launch/lab_qbot2e_sim09_train.launch.py").read_text(encoding="utf-8")
        recorder = (ROOT / "scripts/raw_depth_capture.py").read_text(encoding="utf-8")
        self.assertIn('declare_parameter("accepted_depth_topic", "")', observation)
        self.assertLess(
            observation.index("self._accepted_depth_publisher.publish"),
            observation.index("self._publisher.publish(message)"),
        )
        self.assertIn('"accepted_depth_topic": IfElseSubstitution(', launch)
        self.assertIn('"depth_topic": "/qbot2e/depth/observation_source"', launch)
        self.assertIn('"depth_reliability": "reliable"', launch)
        self.assertIn("ReliabilityPolicy.RELIABLE", recorder)

    def test_collection_requires_episode_references_before_publication(self):
        observation = (ROOT / "scripts/qbot_observation.py").read_text(encoding="utf-8")
        launch = (ROOT / "launch/lab_qbot2e_handler_readiness_smoke.launch.py").read_text(encoding="utf-8")
        self.assertIn('"require_episode_references", False', observation)
        self.assertIn("waiting_for=", observation)
        self.assertIn('"require_episode_references": True', launch)


if __name__ == "__main__":
    unittest.main()
