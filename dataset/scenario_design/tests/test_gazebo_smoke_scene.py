#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gazebo_smoke_scene import (_run, live_components, live_model_names, parse_named_pose,
                                parse_string_message, request_generated_sdf)


class GazeboSmokeSceneTests(unittest.TestCase):
    @patch("gazebo_smoke_scene.time.sleep")
    @patch("gazebo_smoke_scene.subprocess.run")
    def test_exact_transient_glibc_client_abort_is_retried(self, run, sleep):
        run.side_effect = [
            SimpleNamespace(returncode=-6, stdout="", stderr="Fatal __pthread_tpp_change_priority assertion failed"),
            SimpleNamespace(returncode=0, stdout="pose", stderr=""),
        ]
        self.assertEqual(_run(["gz", "topic"], {}, 1.0), "pose")
        self.assertEqual(run.call_count, 2)
        sleep.assert_called_once_with(.2)

    @patch("gazebo_smoke_scene.subprocess.run")
    def test_semantic_client_failure_is_not_retried(self, run):
        run.return_value = SimpleNamespace(returncode=1, stdout="", stderr="bad request")
        with self.assertRaisesRegex(RuntimeError, "bad request"):
            _run(["gz", "service"], {}, 1.0)
        self.assertEqual(run.call_count, 1)

    def test_pose_parser_preserves_zero_defaults_and_quaternion(self):
        text = '''pose {\n  name: "O01"\n  id: 9\n  position {\n    x: -0.5\n    y: 0.25\n  }\n  orientation {\n    z: -0.8\n    w: 0.6\n  }\n}\n'''
        pose = parse_named_pose(text, "O01")
        self.assertEqual(pose["position"], [-.5, .25, 0.0])
        self.assertEqual(pose["orientation_xyzw"], [0.0, 0.0, -.8, .6])

    def test_string_message_and_live_component_parser(self):
        sdf = '<sdf version="1.10"><world name="lab"><model name="O01"><link name="geometry"><collision name="body_collision"><pose>0 0 .25 0 0 0</pose><geometry><box><size>.5 .5 .5</size></box></geometry></collision></link></model></world></sdf>'
        encoded = 'data: ' + repr(sdf)
        self.assertEqual(parse_string_message(encoded), sdf)
        components = live_components(sdf, "O01")
        self.assertEqual(components[0]["name"], "body")
        self.assertEqual(components[0]["size"], [.5, .5, .5])
        self.assertEqual(live_model_names(sdf), ["O01"])

    def test_duplicate_live_model_names_fail_closed(self):
        sdf = '<sdf><world name="lab"><model name="O01"/><model name="O01"/></world></sdf>'
        with self.assertRaisesRegex(ValueError, "duplicate"):
            live_model_names(sdf)

    def test_missing_pose_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "not found"):
            parse_named_pose('pose { name: "other" }', "O01")

    @patch("gazebo_smoke_scene.time.sleep")
    @patch("gazebo_smoke_scene.subprocess.run")
    def test_generated_sdf_request_retries_empty_ready_service(self, run, sleep):
        first = type("Result", (), {"returncode": 0, "stdout": "", "stderr": "Service call timed out"})()
        second = type("Result", (), {"returncode": 0, "stdout": 'data: "<sdf/>"', "stderr": ""})()
        run.side_effect = [first, second]
        self.assertEqual(request_generated_sdf("/world/lab/generate_world_sdf", {}), "<sdf/>")
        self.assertEqual(run.call_count, 2)
        command = run.call_args_list[0].args[0]
        self.assertIn("global_entity_gen_config { expand_include_tags { data: true } }", command)
        sleep.assert_called_once_with(.25)

    @patch("gazebo_smoke_scene.time.sleep")
    @patch("gazebo_smoke_scene.subprocess.run")
    def test_generated_sdf_request_reports_repeated_empty_reply(self, run, sleep):
        run.return_value = type("Result", (), {"returncode": 0, "stdout": "", "stderr": "timeout"})()
        with self.assertRaisesRegex(RuntimeError, "no valid StringMsg data after 2 attempts"):
            request_generated_sdf("/world/lab/generate_world_sdf", {}, attempts=2)

    @patch("gazebo_smoke_scene.subprocess.run")
    def test_generated_sdf_accepts_string_message_written_to_stderr(self, run):
        run.return_value = type(
            "Result", (), {"returncode": 0, "stdout": "", "stderr": 'data: "<sdf/>"'}
        )()
        self.assertEqual(request_generated_sdf("/world/lab/generate_world_sdf", {}), "<sdf/>")


if __name__ == "__main__":
    unittest.main()
