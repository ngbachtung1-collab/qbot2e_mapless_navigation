from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


class ExpertRecorderLaunchTests(unittest.TestCase):
    def test_launch_is_inert_and_does_not_replace_teleop(self):
        source = (ROOT / "launch" / "lab_qbot2e_expert_recorder.launch.py").read_text()
        self.assertIn('DeclareLaunchArgument("record_enabled", default_value="false"', source)
        self.assertNotIn("gz sim", source)
        self.assertNotIn("QbotTeleop", source)
        self.assertIn('"maximum_angular_speed_radps": 1.57', source)
        self.assertIn('/qbot2e/expert_episode_events', source)
        self.assertIn('sim09_expert_step_authority_node.py', source)
        self.assertIn('static_scene_verified', source)
        self.assertIn('DeclareLaunchArgument("shadow_actor_checkpoint", default_value=""', source)
        self.assertIn('"depth_topic": "/qbot2e/depth/observation_source"', source)
        self.assertIn('DeclareLaunchArgument("completion_receipt_path", default_value=""', source)
        self.assertIn('"expected_request_id": LaunchConfiguration("expected_request_id")', source)

    def test_lifecycle_identity_is_retained_for_late_recorder_startup(self):
        lifecycle = (ROOT / "core" / "expert_collection.py").read_text()
        recorder = (ROOT / "core" / "expert_collection.py").read_text()
        authority = (ROOT / "core" / "expert_collection.py").read_text()
        for source in (lifecycle, recorder, authority):
            self.assertIn("DurabilityPolicy.TRANSIENT_LOCAL", source)
            self.assertIn("ReliabilityPolicy.RELIABLE", source)

    def test_first_accepted_tick_is_retained_across_startup_endpoint_discovery(self):
        recorder = (ROOT / "core" / "expert_collection.py").read_text()
        authority = (ROOT / "core" / "expert_collection.py").read_text()
        self.assertIn("tick_qos", recorder)
        self.assertIn("self._accepted_tick_publisher", recorder)
        self.assertIn("accepted_tick_qos", authority)
        self.assertIn("self._on_tick, accepted_tick_qos", authority)


if __name__ == "__main__": unittest.main()


def test_shared_expert_entry_dispatches_all_nodes(monkeypatch, tmp_path):
    import runpy
    import sys
    import pytest
    from core import expert_collection

    calls = []
    for name in ("recorder", "lifecycle", "authority", "teleop_preflight"):
        monkeypatch.setattr(expert_collection, f"{name}_main", lambda name=name: calls.append(name))
    source = ROOT / "core" / "expert_collection.py"
    cases = [
        ("expert_transition_recorder.py", [], "recorder"),
        ("expert_episode_lifecycle_node.py", [], "lifecycle"),
        ("sim09_expert_step_authority_node.py", [], "authority"),
        ("expert_transition_recorder.py", ["--lifecycle"], "lifecycle"),
        ("expert_transition_recorder.py", ["--authority"], "authority"),
        ("teleop_preflight_recorder.py", [], "teleop_preflight"),
        ("teleop_evidence.py", [], None),
        ("expert_tick_contract.py", [], None),
    ]
    for program, options, expected in cases:
        monkeypatch.setattr(sys, "argv", [program, *options, "--ros-args"])
        installed = tmp_path / program
        installed.write_text(source.read_text())
        if expected is None:
            runpy.run_path(str(installed), run_name="__main__")
            assert not calls
        else:
            with pytest.raises(SystemExit) as result:
                runpy.run_path(str(installed), run_name="__main__")
            assert result.value.code is None
            assert calls.pop() == expected
        assert sys.argv == [program, "--ros-args"]
