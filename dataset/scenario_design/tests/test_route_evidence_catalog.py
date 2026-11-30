#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from route_evidence_catalog import audit_detailed_route, audit_direct_route


def candidate(y: float):
    return {
        "scenario_instance_id": "CAND_test", "configuration_hash": "a" * 64,
        "start": {"x": -1.0, "y": 0.0}, "goal": {"x": 1.0, "y": 0.0},
        "obstacles": [{"object_id": "O01", "pose": {"x_m": 0.0, "y_m": y, "yaw_rad": 0.0},
                       "dimensions_m": [0.2, 0.2, 0.5], "components": []}],
    }


class RouteEvidenceCatalogTests(unittest.TestCase):
    def test_clear_direct_route_emits_complete_empty_audit(self):
        result = audit_direct_route(candidate(1.0), world_half_extent_m=2.5,
                                    robot_radius_m=.175, clearance_m=.20)
        self.assertEqual(result["status"], "COMPLETE_CLEAR_DIRECT_ROUTE")
        self.assertTrue(result["route_evidence"]["complete"])
        self.assertEqual(result["route_evidence"]["interactions"], [])

    def test_close_obstacle_stays_unresolved(self):
        result = audit_direct_route(candidate(.3), world_half_extent_m=2.5,
                                    robot_radius_m=.175, clearance_m=.20)
        self.assertEqual(result["status"], "REQUIRES_DETAILED_ROUTE_AUDIT")
        self.assertFalse(result["route_evidence"]["complete"])
        self.assertEqual(result["blocking_or_close_object_ids"], ["O01"])

    def test_boundary_clearance_is_required(self):
        row = candidate(1.0)
        row["goal"]["x"] = 2.3
        result = audit_direct_route(row, world_half_extent_m=2.5,
                                    robot_radius_m=.175, clearance_m=.20)
        self.assertFalse(result["boundary_clear"])
        self.assertEqual(result["route_evidence"]["reference_route"], "UNRESOLVED")

    def test_detailed_route_binds_one_close_object_without_inventing_multi(self):
        row = candidate(.3)
        result = audit_detailed_route(row, world_half_extent_m=2.5,
                                      robot_radius_m=.175, clearance_m=.20)
        self.assertEqual(result["status"], "COMPLETE_DETAILED_ROUTE_AUDIT")
        self.assertEqual([item["obstacle_id"] for item in result["route_evidence"]["interactions"]],
                         ["O01"])
        self.assertTrue(result["corridor_pair_audit"])


if __name__ == "__main__":
    unittest.main()
