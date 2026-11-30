import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim09_expert_step_authority_node import boundary_collision_reason


class Sim09ExpertStepAuthorityNodeTests(unittest.TestCase):
    def test_boundary_collision_matches_sim09_inner_wall_faces(self):
        self.assertEqual(boundary_collision_reason(2.326, 0.0, 0.175), "boundary:east")
        self.assertEqual(boundary_collision_reason(-2.326, 0.0, 0.175), "boundary:west")
        self.assertEqual(boundary_collision_reason(0.0, 2.326, 0.175), "boundary:north")
        self.assertEqual(boundary_collision_reason(0.0, -2.326, 0.175), "boundary:south")
        self.assertIsNone(boundary_collision_reason(2.30, 0.0, 0.175))

    def test_is_explicitly_inert_and_command_passive(self):
        source = (Path(__file__).resolve().parents[1] / "sim09_expert_step_authority_node.py").read_text()
        self.assertIn('record_enabled", False', source)
        self.assertIn("static_scene_verified", source)
        self.assertIn('"/qbot2e/expert_step_results"', source)
        self.assertIn('"successor_evaluation_delay_s", 0.05', source)
        self.assertIn("_schedule_successor_evaluation", source)
        self.assertNotIn("geometry_msgs.msg import Twist", source)
        self.assertNotIn("create_publisher(Twist", source)
