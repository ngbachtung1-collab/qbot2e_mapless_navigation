import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scenario_manifest_binding import ScenarioManifestBindingError, load_source_scenario_bindings, require_binding


class ScenarioManifestBindingTests(unittest.TestCase):
    def test_bindings_require_unique_approved_source_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.jsonl"
            path.write_text(json.dumps({"source_scenario_id": "S001", "scenario_instance_id": "CAND_x", "configuration_hash": "a"}) + "\n")
            bindings = load_source_scenario_bindings(path)
            self.assertEqual(require_binding(bindings, "S001")["scenario_instance_id"], "CAND_x")
            with self.assertRaises(ScenarioManifestBindingError):
                require_binding(bindings, "other")

if __name__ == "__main__":
    unittest.main()
