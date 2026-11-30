#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from partition_contract import propose_partitions


def row(identifier, group, family="FRONTAL_BLOCKAGE", variants=()):
    return {"scenario_instance_id": identifier, "geometry_template_group": group, "primary_family": family,
            "geometry_variants": list(variants), "feasibility_status": "STATIC_PREFLIGHT_PASS"}


class PartitionContractTests(unittest.TestCase):
    def test_v_group_is_structural_holdout_as_a_whole_group(self):
        result = propose_partitions([row("v1", "g-v", variants=("V_SHAPE",)), row("v2", "g-v", variants=("V_SHAPE",))])
        self.assertEqual({r["partition"] for r in result}, {"STRUCTURAL_HOLDOUT"})

    def test_within_family_split_is_deterministic_and_group_atomic(self):
        records = [row("a1", "g-a"), row("a2", "g-a"), row("b", "g-b"), row("c", "g-c"), row("d", "g-d"), row("e", "g-e")]
        first, second = propose_partitions(records), propose_partitions(records)
        self.assertEqual(first, second)
        by_id = {r["scenario_instance_id"]: r["partition"] for r in first}
        self.assertEqual(by_id["a1"], by_id["a2"])
        self.assertIn("WITHIN_FAMILY_HOLDOUT", set(by_id.values()))
        self.assertIn("TRAIN_POOL", set(by_id.values()))

    def test_unresolved_record_is_excluded_not_assigned(self):
        item = row("x", "g-x"); item["primary_family"] = "UNKNOWN"
        result = propose_partitions([item])
        self.assertEqual(result[0]["partition"], "EXCLUDED_PENDING_RESOLUTION")

    def test_missing_template_group_is_not_invented(self):
        item = row("x", None)
        result = propose_partitions([item])
        self.assertEqual(result[0]["reason"], "MISSING_GEOMETRY_TEMPLATE_GROUP")


if __name__ == "__main__":
    unittest.main()
