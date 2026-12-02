import unittest
import runpy
import importlib.util
import pickle
import sys
import tempfile
from types import ModuleType
from unittest.mock import patch
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class CheckpointSafetySurfaceTests(unittest.TestCase):
    def test_validation_preflight_entry_delegates_to_owner(self):
        calls = []
        module = ModuleType("core.scenario_manager")
        module.validation_preflight_main = lambda: calls.append(True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sim09_validation_preflight.py"
            path.write_bytes((ROOT / "core/scenario_manager.py").read_bytes())
            with patch.dict(sys.modules, {"core.scenario_manager": module}):
                with self.assertRaises(SystemExit) as result:
                    runpy.run_path(str(path), run_name="__main__")
        self.assertIsNone(result.exception.code)
        self.assertEqual(calls, [True])

    def test_metrics_collector_ros_entry_delegates_to_owner(self):
        calls = []
        module = ModuleType("core.metrics")
        module.metric_collector_main = lambda args: calls.append(list(args))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metric_collector.py"
            path.write_bytes((ROOT / "core/metrics.py").read_bytes())
            with patch.dict(sys.modules, {"core.metrics": module}):
                with self.assertRaises(SystemExit) as result:
                    runpy.run_path(str(path), run_name="__main__")
        self.assertIsNone(result.exception.code)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], str(path))

    def test_raw_depth_ros_entry_delegates_to_capture_main(self):
        calls = []
        module = ModuleType("depth_diagnostic")
        module.raw_depth_main = lambda: calls.append(True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw_depth_capture.py"
            path.write_bytes((ROOT / "scripts/depth_diagnostic.py").read_bytes())
            with patch.dict(sys.modules, {"depth_diagnostic": module}):
                with self.assertRaises(SystemExit) as result:
                    runpy.run_path(str(path), run_name="__main__")
        self.assertIsNone(result.exception.code)
        self.assertEqual(calls, [True])

    def test_baseline_ros_names_delegate_to_matching_controllers(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, selected in (("apf_controller.py", "apf"), ("dwa_controller.py", "dwa")):
                with self.subTest(name=name):
                    calls = []
                    module = ModuleType("core.controllers")
                    module.apf_main = lambda args: calls.append(("apf", args))
                    module.dwa_main = lambda args: calls.append(("dwa", args))
                    path = Path(directory) / name
                    path.write_bytes((ROOT / "core/controllers.py").read_bytes())
                    with patch.dict(sys.modules, {"core.controllers": module}):
                        with self.assertRaises(SystemExit) as result:
                            runpy.run_path(str(path), run_name="__main__")
                    self.assertIsNone(result.exception.code)
                    self.assertEqual(calls, [(selected, sys.argv)])

    def test_legacy_training_core_exports_and_pickle_class_names(self):
        from core import gazebo_interface, replay_buffer, reward, scenario_manager

        spec = importlib.util.spec_from_file_location("tld3_training_core", ROOT / "core/replay_buffer.py")
        legacy = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: legacy}):
            spec.loader.exec_module(legacy)
            for owner, names in (
                (replay_buffer, ("Transition", "EpisodeRecord", "EpisodeReplayBuffer")),
                (scenario_manager, ("ScenarioSpec", "ScenarioSampler", "sample_randomized_spawn", "nearest_dynamic_distance")),
                (gazebo_interface, ("circle_intersects_oriented_box", "contact_collision_reason", "contact_matches_collision_geometry")),
                (reward, ("RewardConfig", "compute_reward")),
            ):
                for name in names:
                    self.assertIs(getattr(legacy, name), getattr(owner, name))
            self.assertIs(pickle.loads(b"ctld3_training_core\nEpisodeRecord\n."), replay_buffer.EpisodeRecord)

    def test_installed_ros_names_delegate_to_canonical_modules(self):
        cases = (
            ("core/observation.py", "qbot_observation.py", "core.observation"),
            ("core/episode_manager.py", "tld3_episode_manager.py", "core.episode_manager"),
            ("scripts/train.py", "tld3_train_node_sim09.py", "train"),
            ("scripts/deploy.py", "tld3_actor_node.py", "deploy"),
            ("scripts/evaluate.py", "tld3_eval_node_sim09.py", "evaluate"),
        )
        with tempfile.TemporaryDirectory() as directory:
            for source, installed_name, module_name in cases:
                with self.subTest(installed_name=installed_name):
                    called = []
                    module = ModuleType(module_name)
                    module.main = lambda: called.append(True)
                    installed_path = Path(directory) / installed_name
                    installed_path.write_bytes((ROOT / source).read_bytes())
                    with patch.dict(sys.modules, {module_name: module}):
                        with self.assertRaises(SystemExit) as result:
                            runpy.run_path(str(installed_path), run_name="__main__")
                    self.assertIsNone(result.exception.code)
                    self.assertEqual(called, [True])

    def test_terminal_authority_entry_delegates_to_owner(self):
        calls = []
        module = ModuleType("core.episode_manager")
        module.terminal_authority_main = lambda: calls.append(True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "terminal_authority_node.py"
            path.write_bytes((ROOT / "core/episode_manager.py").read_bytes())
            with patch.dict(sys.modules, {"core.episode_manager": module}):
                with self.assertRaises(SystemExit) as result:
                    runpy.run_path(str(path), run_name="__main__")
        self.assertIsNone(result.exception.code)
        self.assertEqual(calls, [True])

    def test_readiness_entry_delegates_to_owner(self):
        calls = []
        module = ModuleType("core.episode_manager")
        module.handler_readiness_main = lambda: calls.append(True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "handler_readiness_smoke.py"
            path.write_bytes((ROOT / "core/episode_manager.py").read_bytes())
            with patch.dict(sys.modules, {"core.episode_manager": module}):
                with self.assertRaises(SystemExit) as result:
                    runpy.run_path(str(path), run_name="__main__")
        self.assertIsNone(result.exception.code)
        self.assertEqual(calls, [True])

    def test_checkpoint_serialization_is_atomic_and_tensor_only_load_is_used(self):
        source = (ROOT / "core" / "td3.py").read_text()
        self.assertIn("os.replace(temporary, output)", source)
        self.assertIn("weights_only=True", source)

    def test_fresh_run_overwrite_requires_explicit_opt_in(self):
        source = (ROOT / "scripts" / "train.py").read_text()
        self.assertIn('declare_parameter("allow_checkpoint_overwrite_on_fresh_run", False)', source)
        self.assertIn("fresh Sim09 run refuses to overwrite existing checkpoint", source)

    def test_resume_checks_contract_before_state_load(self):
        source = (ROOT / "scripts" / "train.py").read_text()
        audit = source.index("compatibility = inspect_checkpoint(")
        load = source.index("payload = self._agent.load_checkpoint(", audit)
        self.assertLess(audit, load)

    def test_checkpoint_compatibility_helper_is_installed_with_runtime(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        self.assertIn("RENAME sim09_checkpoint_compatibility.py", cmake)

    def test_collection_dry_run_imported_finalizer_is_installed(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        self.assertIn("RENAME unified_capture_finalize.py", cmake)


if __name__ == "__main__":
    unittest.main()
