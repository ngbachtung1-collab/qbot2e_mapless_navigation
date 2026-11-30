#!/usr/bin/env python3
import json
import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scenario_design import candidate_record, load_yaml
from scenario_materializer import (materialize_candidate, materialize_catalog, read_candidate,
                                   refresh_materialization_index, verify_gazebo_evidence,
                                   verify_materialization)


ROOT = Path(__file__).resolve().parents[3]


class ScenarioMaterializerTests(unittest.TestCase):
    def test_v2_certificate_binds_world_file_and_robot_goal_reset_poses(self):
        manifest_path = (Path(__file__).resolve().parents[1] / "generated" /
                         "CAND_19b9ec3aeca39a12" / "materialization_manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        evidence = json.loads(Path(manifest["gazebo_evidence_path"]).read_text(encoding="utf-8"))
        world = ET.parse(manifest["generated_world_path"]).getroot().find("world")
        signature = manifest["preserved_interface_signature"]
        robot_name = signature["robot_entity_name"]
        goal_name = signature["goal_entity_name"]
        robot = next(item for item in world.findall("include") if item.findtext("name") == robot_name)
        goal = next(item for item in world.findall("model") if item.get("name") == goal_name)

        def live_pose(element):
            pose = [float(value) for value in element.findtext("pose").split()]
            return {"position": pose[:3],
                    "orientation_zw": [math.sin(pose[5] / 2), math.cos(pose[5] / 2)]}

        evidence["schema_version"] = "scenario-gazebo-smoke-evidence-2.0"
        evidence["queried_interface_poses"] = {
            robot_name: live_pose(robot), goal_name: live_pose(goal),
        }
        for reset in evidence["reset_checks"]:
            reset["interface_poses_after"] = json.loads(json.dumps(evidence["queried_interface_poses"]))
        self.assertEqual(verify_gazebo_evidence(manifest, evidence)["status"], "PASS_REAL")

        tampered = json.loads(json.dumps(evidence))
        tampered["reset_checks"][0]["interface_poses_after"][goal_name]["position"][0] += .01
        result = verify_gazebo_evidence(manifest, tampered)
        self.assertIn(f"RESET_1_INTERFACE:{goal_name}_POSITION_MISMATCH", result["issues"])

        absent_world = json.loads(json.dumps(manifest))
        absent_world["generated_world_path"] = "/definitely/not/a/generated/world.sdf"
        result = verify_gazebo_evidence(absent_world, evidence)
        self.assertIn("GENERATED_WORLD_FILE_HASH_MISMATCH", result["issues"])

    def test_real_certificate_is_hash_bound_and_requires_two_matching_resets(self):
        manifest_path = Path(__file__).resolve().parents[1] / "generated" / "CAND_19b9ec3aeca39a12" / "materialization_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        evidence = json.loads(Path(manifest["gazebo_evidence_path"]).read_text(encoding="utf-8"))
        self.assertEqual(verify_gazebo_evidence(manifest, evidence)["status"], "PASS_REAL")

        tampered = json.loads(json.dumps(evidence))
        tampered["reset_checks"][1]["obstacle_poses_after"]["O01"]["position"][0] += 0.01
        result = verify_gazebo_evidence(manifest, tampered)
        self.assertEqual(result["status"], "LIVE_VERIFICATION_FAIL")
        self.assertIn("RESET_2_POSITION_MISMATCH:O01", result["issues"])

    def test_multi_obstacle_certificate_requires_every_obstacle_after_each_reset(self):
        manifest_path = Path(__file__).resolve().parents[1] / "generated" / "CAND_19b9ec3aeca39a12" / "materialization_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        evidence = json.loads(Path(manifest["gazebo_evidence_path"]).read_text(encoding="utf-8"))
        second = json.loads(json.dumps(manifest["obstacles"][0]))
        second["object_id"] = "O02"
        second["model_pose"] = [1.0, 1.5, 0.0, 0.0, 0.0, .4]
        manifest["obstacles"].append(second)
        first_live = evidence["queried_obstacles"][0]
        second_live = json.loads(json.dumps(first_live))
        second_live["object_id"] = "O02"
        second_live["initial_live_position"] = [1.0, 1.5, 0.0]
        second_live["initial_live_orientation_zw"] = [math.sin(.2), math.cos(.2)]
        evidence["queried_obstacles"] = [first_live, second_live]
        evidence["live_model_names"] = list(evidence["live_model_names"]) + ["O02"]
        zw = [math.sin(.2), math.cos(.2)]
        for reset in evidence["reset_checks"]:
            reset["obstacle_poses_after"]["O02"] = {
                "position": [1.0, 1.5, 0.0], "orientation_zw": zw,
            }
        self.assertEqual(verify_gazebo_evidence(manifest, evidence)["status"], "PASS_REAL")

        placeholder = json.loads(json.dumps(evidence))
        placeholder["unexpected_placeholder_obstacles"] = ["obstacle_1"]
        self.assertIn("PLACEHOLDER_OBSTACLE_PRESENT",
                      verify_gazebo_evidence(manifest, placeholder)["issues"])

        initial_tampered = json.loads(json.dumps(evidence))
        initial_tampered["queried_obstacles"][1]["initial_live_orientation_zw"] = [0.0, 1.0]
        self.assertIn("INITIAL_ORIENTATION_MISMATCH:O02",
                      verify_gazebo_evidence(manifest, initial_tampered)["issues"])

        del evidence["reset_checks"][1]["obstacle_poses_after"]["O02"]
        result = verify_gazebo_evidence(manifest, evidence)
        self.assertIn("RESET_2_OBSTACLE_SET_MISMATCH", result["issues"])

    def test_certified_materialization_is_not_downgraded_or_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = candidate_record(self.scenarios[0], self.library,
                                         {"scenarios": "fixture-s", "obstacles": "fixture-o"})
            manifest = materialize_candidate(candidate, self.base, root)
            path = root / candidate["scenario_instance_id"] / "materialization_manifest.json"
            manifest["status"] = "GAZEBO_CERTIFIED"
            manifest["gazebo_evidence_path"] = "/evidence/immutable.json"
            path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            repeated = materialize_candidate(candidate, self.base, root)
            self.assertEqual(repeated["status"], "GAZEBO_CERTIFIED")
            self.assertEqual(repeated["gazebo_evidence_path"], "/evidence/immutable.json")

            changed = json.loads(json.dumps(candidate))
            changed["configuration_hash"] = "f" * 64
            with self.assertRaisesRegex(RuntimeError, "refusing to overwrite"):
                materialize_candidate(changed, self.base, root)

    def test_batch_materialization_indexes_every_unique_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = [candidate_record(source, self.library,
                                           {"scenarios": "fixture-s", "obstacles": "fixture-o"})
                          for source in self.scenarios[:2]]
            catalog = root / "catalog.jsonl"
            catalog.write_text("".join(json.dumps(row) + "\n" for row in candidates), encoding="utf-8")
            index = materialize_catalog(catalog, self.base, root / "generated")
            self.assertEqual(index["scenario_count"], 2)
            self.assertFalse(index["gazebo_started"])
            self.assertEqual(len(index["entries"]), 2)
            self.assertTrue(Path(index["index_path"]).is_file())

    def test_batch_materialization_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = candidate_record(self.scenarios[0], self.library,
                                         {"scenarios": "fixture-s", "obstacles": "fixture-o"})
            catalog = root / "catalog.jsonl"
            catalog.write_text(json.dumps(candidate) + "\n" + json.dumps(candidate) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                materialize_catalog(catalog, self.base, root / "generated")

    def test_materialization_index_refreshes_certification_without_changing_hash_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = [candidate_record(source, self.library,
                                           {"scenarios": "fixture-s", "obstacles": "fixture-o"})
                          for source in self.scenarios[:2]]
            catalog = root / "catalog.jsonl"
            catalog.write_text("".join(json.dumps(row) + "\n" for row in candidates), encoding="utf-8")
            generated = root / "generated"
            materialize_catalog(catalog, self.base, generated)
            manifest_path = generated / candidates[0]["scenario_instance_id"] / "materialization_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["status"] = "GAZEBO_CERTIFIED"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            refreshed = refresh_materialization_index(generated)
            self.assertEqual(refreshed["status_counts"], {
                "GAZEBO_CERTIFIED": 1, "OFFLINE_MATERIALIZED_NOT_GAZEBO_VERIFIED": 1,
            })

            manifest["configuration_hash"] = "f" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "configuration_hash"):
                refresh_materialization_index(generated)

    @classmethod
    def setUpClass(cls):
        cls.scenarios = load_yaml(ROOT / "real_test/scenarios/scenarios.yaml")["scenarios"]
        cls.library = load_yaml(ROOT / "real_test/obstacle_library.yaml")["obstacles"]
        cls.base = ROOT / "worlds/lab_training.sdf"

    def materialize_source(self, source, directory):
        candidate = candidate_record(source, self.library, {"scenarios": "fixture-s", "obstacles": "fixture-o"})
        manifest = materialize_candidate(candidate, self.base, Path(directory))
        return candidate, manifest

    def test_box_world_round_trip_preserves_identity_pose_and_size(self):
        source = next(item for item in self.scenarios if item["obstacles"][0]["library_key"] == "medium_box")
        with tempfile.TemporaryDirectory() as directory:
            candidate, manifest = self.materialize_source(source, directory)
            self.assertEqual(verify_materialization(manifest)["status"], "PASS_SYNTHETIC")
            self.assertEqual(manifest["obstacles"][0]["object_id"], candidate["obstacles"][0]["object_id"])
            self.assertFalse(verify_materialization(manifest)["gazebo_verified"])

    def test_compound_l_and_v_emit_each_real_collision_arm(self):
        for shape in ("l_shape", "v_shape"):
            source = next(item for item in self.scenarios if item["obstacles"][0]["library_key"] == shape)
            with tempfile.TemporaryDirectory() as directory:
                _, manifest = self.materialize_source(source, directory)
                self.assertEqual(len(manifest["obstacles"][0]["components"]), 2)
                self.assertEqual(verify_materialization(manifest)["status"], "PASS_SYNTHETIC")

    def test_all_six_variants_materialize_with_expected_collision_count(self):
        expected = {
            "small_box": 1, "medium_box": 1, "large_box": 1, "long_bar": 1,
            "l_shape": 2, "v_shape": 2,
        }
        for source_key, component_count in expected.items():
            source = next(item for item in self.scenarios
                          if any(obstacle["library_key"] == source_key for obstacle in item["obstacles"]))
            with tempfile.TemporaryDirectory() as directory:
                candidate, manifest = self.materialize_source(source, directory)
                index = next(i for i, obstacle in enumerate(candidate["obstacles"])
                             if obstacle["source_library_key"] == source_key)
                self.assertEqual(len(manifest["obstacles"][index]["components"]), component_count, source_key)
                self.assertEqual(verify_materialization(manifest)["status"], "PASS_SYNTHETIC", source_key)

    def test_changed_generated_sdf_fails_hash_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            _, manifest = self.materialize_source(self.scenarios[0], directory)
            path = Path(manifest["generated_world_path"])
            path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            self.assertEqual(verify_materialization(manifest)["issues"], ["SDF_HASH_MISMATCH"])

    def test_manifest_status_never_claims_live_gazebo_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            _, manifest = self.materialize_source(self.scenarios[0], directory)
            saved = json.loads((Path(directory) / manifest["scenario_instance_id"] / "materialization_manifest.json").read_text())
            self.assertEqual(saved["status"], "OFFLINE_MATERIALIZED_NOT_GAZEBO_VERIFIED")

    def test_existing_world_and_entity_interfaces_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            _, manifest = self.materialize_source(self.scenarios[0], directory)
            signature = manifest["preserved_interface_signature"]
            self.assertEqual(signature["world_name"], "lab")
            self.assertEqual(signature["robot_entity_name"], "qbot2e")
            self.assertEqual(signature["goal_entity_name"], "goal_marker")
            self.assertIn("gz::sim::systems::Contact", signature["plugin_names"])
            self.assertLess(
                signature["plugin_names"].index("gz::sim::systems::UserCommands"),
                signature["plugin_names"].index("gz::sim::systems::Contact"),
            )
            self.assertLess(
                signature["plugin_names"].index("gz::sim::systems::Contact"),
                signature["plugin_names"].index("gz::sim::systems::Sensors"),
            )
            self.assertEqual(verify_materialization(manifest)["issues"], [])

    def test_materialization_refuses_base_without_contact_system(self):
        source = self.scenarios[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "no-contact.sdf"
            tree = ET.parse(self.base)
            world = tree.getroot().find("world")
            contact = next(plugin for plugin in world.findall("plugin")
                           if plugin.get("name") == "gz::sim::systems::Contact")
            world.remove(contact)
            tree.write(base, encoding="utf-8", xml_declaration=True)
            candidate = candidate_record(
                source, self.library, {"scenarios": "fixture-s", "obstacles": "fixture-o"}
            )
            with self.assertRaisesRegex(ValueError, "Contact system"):
                materialize_candidate(candidate, base, root / "generated")

    def test_materialization_refuses_user_commands_after_contact(self):
        source = self.scenarios[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "bad-order.sdf"
            tree = ET.parse(self.base)
            world = tree.getroot().find("world")
            user_commands = next(plugin for plugin in world.findall("plugin")
                                 if plugin.get("name") == "gz::sim::systems::UserCommands")
            world.remove(user_commands)
            world.append(user_commands)
            tree.write(base, encoding="utf-8", xml_declaration=True)
            candidate = candidate_record(
                source, self.library, {"scenarios": "fixture-s", "obstacles": "fixture-o"}
            )
            with self.assertRaisesRegex(ValueError, "UserCommands before Contact before Sensors"):
                materialize_candidate(candidate, base, root / "generated")

    def test_catalog_selection_requires_one_exact_safe_id(self):
        candidate = candidate_record(self.scenarios[0], self.library, {"scenarios": "fixture-s", "obstacles": "fixture-o"})
        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / "catalog.jsonl"
            catalog.write_text(json.dumps(candidate) + "\n", encoding="utf-8")
            selected = read_candidate(catalog, candidate["scenario_instance_id"])
            self.assertEqual(selected["configuration_hash"], candidate["configuration_hash"])
            with self.assertRaisesRegex(ValueError, "found 0"):
                read_candidate(catalog, "CAND_missing")
            with self.assertRaisesRegex(ValueError, "safe path component"):
                read_candidate(catalog, "../outside")


if __name__ == "__main__":
    unittest.main()
