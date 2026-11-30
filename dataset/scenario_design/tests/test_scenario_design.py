#!/usr/bin/env python3
import copy
from math import cos, pi, sin
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scenario_design import (VARIANT_BY_LIBRARY_KEY, candidate_record, canonical_hash,
                             geometry_template_signature, load_yaml, select_source_records)


ROOT = Path(__file__).resolve().parents[3]
SCENARIOS = ROOT / "real_test/scenarios/scenarios.yaml"
OBSTACLES = ROOT / "real_test/obstacle_library.yaml"


class ScenarioCandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenarios = load_yaml(SCENARIOS)["scenarios"]
        cls.library = load_yaml(OBSTACLES)["obstacles"]
        cls.hashes = {"scenarios": "fixture-s", "obstacles": "fixture-o"}

    def test_six_variant_mapping_is_complete(self):
        self.assertEqual(
            {value[0] for value in VARIANT_BY_LIBRARY_KEY.values()},
            {"BASELINE_BOX", "LONG_BOX", "SMALL_BOX", "BIG_BOX", "L_SHAPE", "V_SHAPE"},
        )

    def test_same_source_produces_same_id_and_hash(self):
        first = candidate_record(self.scenarios[0], self.library, self.hashes)
        second = candidate_record(self.scenarios[0], self.library, self.hashes)
        self.assertEqual(first["scenario_instance_id"], second["scenario_instance_id"])
        self.assertEqual(first["configuration_hash"], second["configuration_hash"])

    def test_geometry_change_changes_hash(self):
        source = copy.deepcopy(self.scenarios[0])
        first = candidate_record(source, self.library, self.hashes)
        source["obstacles"][0]["x"] += 0.01
        second = candidate_record(source, self.library, self.hashes)
        self.assertNotEqual(first["configuration_hash"], second["configuration_hash"])

    def test_compound_shapes_remain_one_object_with_two_members(self):
        for key in ("l_shape", "v_shape"):
            source = next(s for s in self.scenarios if any(o["library_key"] == key for o in s["obstacles"]))
            record = candidate_record(source, self.library, self.hashes)
            obstacle = next(o for o in record["obstacles"] if o["source_library_key"] == key)
            self.assertEqual(len(obstacle["components"]), 2)
            self.assertIn(obstacle["shape"], {"COMPOUND_L", "COMPOUND_V"})

    def test_candidate_status_never_claims_approval(self):
        record = candidate_record(self.scenarios[0], self.library, self.hashes)
        self.assertEqual(record["primary_family"], "UNKNOWN")
        self.assertEqual(record["partition"], "UNASSIGNED_REQUIRES_APPROVAL")
        self.assertEqual(record["approval_state"], "REQUIRES_APPROVAL")

    def test_template_group_is_invariant_to_global_translation(self):
        source = copy.deepcopy(self.scenarios[0])
        first = candidate_record(source, self.library, self.hashes)
        source["start"]["x"] += 3.0
        source["start"]["y"] -= 2.0
        source["goal"]["x"] += 3.0
        source["goal"]["y"] -= 2.0
        for obstacle in source["obstacles"]:
            obstacle["x"] += 3.0
            obstacle["y"] -= 2.0
        second = candidate_record(source, self.library, self.hashes)
        self.assertEqual(first["geometry_template_group"], second["geometry_template_group"])
        self.assertNotEqual(first["configuration_hash"], second["configuration_hash"])

    def test_template_group_changes_with_real_relative_geometry(self):
        source = copy.deepcopy(self.scenarios[0])
        first = candidate_record(source, self.library, self.hashes)
        source["obstacles"][0]["x"] += .01
        second = candidate_record(source, self.library, self.hashes)
        self.assertNotEqual(first["geometry_template_group"], second["geometry_template_group"])

    def test_template_group_is_invariant_to_global_rotation(self):
        source = copy.deepcopy(self.scenarios[0])
        first = candidate_record(source, self.library, self.hashes)
        angle = pi / 3
        c, s = cos(angle), sin(angle)
        for point in (source["start"], source["goal"]):
            point["x"], point["y"] = point["x"] * c - point["y"] * s, point["x"] * s + point["y"] * c
        source["start"]["yaw"] += angle
        for obstacle in source["obstacles"]:
            obstacle["x"], obstacle["y"] = obstacle["x"] * c - obstacle["y"] * s, obstacle["x"] * s + obstacle["y"] * c
            obstacle["yaw"] += angle
        second = candidate_record(source, self.library, self.hashes)
        self.assertEqual(first["geometry_template_group"], second["geometry_template_group"])

    def test_near_duplicate_tolerance_is_not_invented(self):
        record = candidate_record(self.scenarios[0], self.library, self.hashes)
        self.assertEqual(record["near_duplicate_status"], "NOT_EVALUATED_UNAPPROVED_TOLERANCE")

    def test_additive_source_range_does_not_include_frozen_prefix(self):
        records = [
            {"scenario_id": "S100"}, {"scenario_id": "S101"},
            {"scenario_id": "S120"},
        ]
        selected = select_source_records(records, "S101", "S120")
        self.assertEqual([row["scenario_id"] for row in selected], ["S101", "S120"])

    def test_additive_source_range_rejects_empty_or_reversed_range(self):
        records = [{"scenario_id": "S101"}]
        with self.assertRaisesRegex(ValueError, "must not exceed"):
            select_source_records(records, "S120", "S101")
        with self.assertRaisesRegex(ValueError, "selected no records"):
            select_source_records(records, "S200", "S220")


if __name__ == "__main__":
    unittest.main()
