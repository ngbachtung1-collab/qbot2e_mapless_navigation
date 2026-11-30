#!/usr/bin/env python3
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scenario_handoff import (REQUIRED_VARIANTS, assess_handoff,
                              refresh_blocked_handoff_status, write_handoff)


def record(identifier="s1", **overrides):
    value = {"scenario_instance_id": identifier, "configuration_hash": "a" * 64,
             "primary_family": "FRONTAL_BLOCKAGE", "subtype_path": [], "partition": "TRAIN_POOL",
             "live_feasibility_status": "GAZEBO_CERTIFIED", "reviewer_status": "APPROVED"}
    value.update(overrides)
    return value


def coverage(status="APPROVED_FINITE"):
    return {"cells": [{"cell_id": "c1"}], "memberships": [
        {"scenario_instance_id": "s1", "cell_id": "c1", "membership_status": "DECLARED_MEMBER"}],
        "manifest": {"denominator_status": status}}


class ScenarioHandoffTests(unittest.TestCase):
    def test_current_candidate_state_is_blocked_precisely(self):
        current = record(primary_family="UNKNOWN", partition="UNASSIGNED_REQUIRES_APPROVAL",
                         live_feasibility_status="NOT_EVALUATED", reviewer_status="PENDING")
        result = assess_handoff([current], coverage("DENOMINATOR_UNKNOWN"), {}, REQUIRED_VARIANTS)
        codes = {item["code"] for item in result["blockers"]}
        self.assertEqual(result["status"], "S8_HANDOFF_BLOCKED")
        self.assertTrue({"UNRESOLVED_PRIMARY_FAMILY", "UNFROZEN_PARTITION", "LIVE_FEASIBILITY_MISSING",
                         "REVIEW_PENDING", "CERTIFIED_MATERIALIZATION_MISSING", "COVERAGE_DENOMINATOR_UNKNOWN"} <= codes)

    def test_runtime_phase_fields_are_rejected_from_scenario_handoff(self):
        result = assess_handoff([record(run_id="run-1")], coverage(), {"s1": {"status": "GAZEBO_CERTIFIED"}}, REQUIRED_VARIANTS)
        self.assertIn("RUNTIME_FIELD_IN_SCENARIO", {item["code"] for item in result["blockers"]})

    def test_ready_handoff_writes_joinable_hash_bound_files(self):
        status = assess_handoff([record()], coverage(), {"s1": {"status": "GAZEBO_CERTIFIED"}}, REQUIRED_VARIANTS)
        self.assertEqual(status["status"], "S8_HANDOFF_READY")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.yaml"; source.write_text("version: 1\n", encoding="utf-8")
            paths = write_handoff(Path(directory) / "out", status, [record()], coverage(), [source])
            exported = json.loads(Path(paths["scenario_manifest"]).read_text().splitlines()[0])
            self.assertEqual(exported["scenario_instance_id"], "s1")
            self.assertNotIn("run_id", exported)
            self.assertIn("scenario_manifest_sha256", json.loads(Path(paths["index"]).read_text()))

    def test_blocked_handoff_writes_status_only(self):
        status = assess_handoff([record(primary_family="UNKNOWN")], coverage(), {}, REQUIRED_VARIANTS)
        with tempfile.TemporaryDirectory() as directory:
            paths = write_handoff(Path(directory), status, [record()], coverage(), [])
            self.assertEqual(set(paths), {"status"})

    def test_current_status_refresh_consumes_live_catalog_without_inventing_approval(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            catalog = root / "catalog.jsonl"
            catalog.write_text(json.dumps(record(primary_family="UNKNOWN",
                                                   partition="UNASSIGNED_REQUIRES_APPROVAL")) + "\n",
                               encoding="utf-8")
            live = root / "live.jsonl"
            live.write_text(json.dumps({"scenario_instance_id": "s1",
                                        "live_feasibility_status": "GAZEBO_CERTIFIED",
                                        "live_feasibility_evidence_id": "GZCERT_test"}) + "\n",
                            encoding="utf-8")
            index = root / "index.json"
            index.write_text(json.dumps({"entries": [{"scenario_instance_id": "s1",
                                                       "status": "GAZEBO_CERTIFIED"}]}), encoding="utf-8")
            variants = root / "variants.yaml"
            variants.write_text("variants:\n" + "".join(f"  {name}: {{}}\n" for name in sorted(REQUIRED_VARIANTS)),
                                encoding="utf-8")
            status = refresh_blocked_handoff_status(catalog, live, index, variants, root / "out")
            codes = {item["code"] for item in status["blockers"]}
            self.assertNotIn("LIVE_FEASIBILITY_MISSING", codes)
            self.assertNotIn("CERTIFIED_MATERIALIZATION_MISSING", codes)
            self.assertIn("UNRESOLVED_PRIMARY_FAMILY", codes)
            self.assertIn("REVIEW_PENDING", codes)


if __name__ == "__main__":
    unittest.main()
