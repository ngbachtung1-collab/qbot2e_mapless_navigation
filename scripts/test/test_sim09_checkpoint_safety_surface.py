import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class CheckpointSafetySurfaceTests(unittest.TestCase):
    def test_checkpoint_serialization_is_atomic_and_tensor_only_load_is_used(self):
        source = (ROOT / "scripts" / "tld3_td3.py").read_text()
        self.assertIn("os.replace(temporary, output)", source)
        self.assertIn("weights_only=True", source)

    def test_fresh_run_overwrite_requires_explicit_opt_in(self):
        source = (ROOT / "scripts" / "tld3_train_node_sim09.py").read_text()
        self.assertIn('declare_parameter("allow_checkpoint_overwrite_on_fresh_run", False)', source)
        self.assertIn("fresh Sim09 run refuses to overwrite existing checkpoint", source)

    def test_resume_checks_contract_before_state_load(self):
        source = (ROOT / "scripts" / "tld3_train_node_sim09.py").read_text()
        audit = source.index("compatibility = inspect_checkpoint(")
        load = source.index("payload = self._agent.load_checkpoint(", audit)
        self.assertLess(audit, load)

    def test_checkpoint_compatibility_helper_is_installed_with_runtime(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        self.assertIn("scripts/sim09_checkpoint_compatibility.py", cmake)

    def test_collection_dry_run_imported_finalizer_is_installed(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        self.assertIn("scripts/unified_capture_finalize.py", cmake)


if __name__ == "__main__":
    unittest.main()
