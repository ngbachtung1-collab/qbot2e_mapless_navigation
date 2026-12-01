from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.fixed_s8_transition_pilot_validate import PilotValidationError, validate_pilot
from core.dataset import AppendOnlyLedger


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "dataset/scenario_design/results/handoff_approved/scenario_manifest.jsonl"
INDEX = ROOT / "dataset/scenario_design/generated/materialization_index.json"
SCENARIO = "CAND_4a5f35b3c0e23d86"
WORLD = ROOT / f"dataset/scenario_design/generated/{SCENARIO}/world.sdf"
CONFIGURATION_HASH = "4a5f35b3c0e23d86d8bef511d6d2c5f90f1ecf8e50b6b79dd5f23f53ab06f3af"


class FixedS8TransitionPilotValidateTest(unittest.TestCase):
    def _artifacts(self, root: Path, actor: bool = True) -> tuple[Path, Path, Path]:
        stamps = list(range(1, 11))
        observations, frames = [], []
        raw = root / "raw_depth"
        raw.mkdir()
        for stamp in stamps:
            payload = bytes([stamp]) * 8
            path = raw / f"depth-{stamp}.bin"
            path.write_bytes(payload)
            digest = __import__("hashlib").sha256(payload).hexdigest()
            identifier = f"depth-{stamp}"
            frames.append({"raw_depth_frame_id": identifier, "sensor_timestamp_ns": stamp,
                           "encoding": "32FC1", "height": 2, "width": 1, "step_bytes": 4,
                           "payload_path": str(path), "payload_sha256": digest})
            observations.append({"observation_source_timestamp_ns": stamp,
                                 "vector": [float(stamp)] * 22,
                                 "raw_depth_frame_id": identifier,
                                 "depth_binding_status": "MATCHED_EXACT_SOURCE_TIMESTAMP"})
        observations_path, frames_path = root / "observations.jsonl", root / "depth_frames.jsonl"
        observations_path.write_text("".join(json.dumps(row) + "\n" for row in observations))
        frames_path.write_text("".join(json.dumps(row) + "\n" for row in frames))
        history = stamps[:9] if actor else [9]
        row = {
            "ledger_row_id": "pilot:1:0", "run_id": "pilot", "episode_id": 1, "step_id": 0,
            "scenario_instance_id": SCENARIO, "scenario_source_id": "S001",
            "configuration_hash": CONFIGURATION_HASH, "collection_phase": "AUTONOMOUS_EXPLORATION",
            "control_tick_start_ns": 100, "control_tick_end_ns": 200,
            "observation_t": [9.0] * 22, "observation_tp1": [10.0] * 22,
            "observation_t_source_stamp_ns": 9, "observation_tp1_source_stamp_ns": 10,
            "history_source_observation_stamps_ns": history,
            "normalized_action_executed": [0.25, -0.1], "command_v_mps": 0.1,
            "command_omega_radps": -0.2, "measured_v_mps": 0.08,
            "measured_omega_radps": -0.15, "reward_total": 0.5,
            "actor_output_status": "LIVE_ACTOR_PRE_NOISE" if actor else "ACTOR_NOT_AVAILABLE",
            "actor_pre_noise_proposal": [0.2, -0.05] if actor else None,
            "actor_exploration_noise": [0.05, -0.05] if actor else None,
            "actor_missing_reason": None if actor else "OTHER_WARMUP_RANDOM_POLICY",
        }
        ledger_path = root / "level_a.jsonl"
        AppendOnlyLedger(ledger_path).append(row)
        return ledger_path, observations_path, frames_path

    def _validate(self, paths):
        return validate_pilot(ledger_path=paths[0], observations_path=paths[1], depth_frames_path=paths[2],
                              manifest_path=MANIFEST, materialization_index_path=INDEX,
                              scenario_instance_id=SCENARIO, world_path=WORLD)

    def test_certifies_live_actor_h9_row_and_payloads(self):
        with tempfile.TemporaryDirectory() as directory:
            report = self._validate(self._artifacts(Path(directory)))
            self.assertEqual(report["status"], "PASS_REAL_SINGLE_TRANSITION")
            self.assertEqual(report["actor_evidence"], "LIVE_H9_ACTOR_VERIFIED")
            self.assertEqual(report["history_reference_count"], 9)
            self.assertFalse(report["execution_performed"])

    def test_accepts_explicit_warmup_but_reports_actor_limitation(self):
        with tempfile.TemporaryDirectory() as directory:
            report = self._validate(self._artifacts(Path(directory), actor=False))
            self.assertEqual(report["actor_evidence"], "NOT_EXERCISED_WARMUP_ACTION")
            self.assertTrue(report["limitations"])

    def test_ignores_unbound_startup_observation_not_referenced_by_transition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger, observations, frames = self._artifacts(root)
            startup = {
                "observation_source_timestamp_ns": 0,
                "vector": [0.0] * 22,
                "raw_depth_frame_id": None,
                "depth_binding_status": "RAW_DEPTH_NOT_YET_AVAILABLE",
            }
            observations.write_text(json.dumps(startup) + "\n" + observations.read_text())
            report = self._validate((ledger, observations, frames))
            self.assertEqual(report["status"], "PASS_REAL_SINGLE_TRANSITION")

    def test_rejects_unbound_observation_when_transition_references_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger, observations, frames = self._artifacts(root, actor=False)
            rows = [json.loads(line) for line in observations.read_text().splitlines()]
            rows[8]["depth_binding_status"] = "RAW_DEPTH_NOT_AVAILABLE"
            observations.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(PilotValidationError, "referenced observations lack"):
                self._validate((ledger, observations, frames))

    def test_rejects_live_actor_without_nine_history_references(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger, observations, frames = self._artifacts(root)
            row = json.loads(ledger.read_text())
            row["history_source_observation_stamps_ns"] = [9]
            row.pop("ledger_row_sha256")
            ledger.unlink()
            AppendOnlyLedger(ledger).append(row)
            with self.assertRaisesRegex(PilotValidationError, "exactly nine"):
                self._validate((ledger, observations, frames))

    def test_rejects_changed_raw_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self._artifacts(root)
            (root / "raw_depth/depth-9.bin").write_bytes(b"changed!")
            with self.assertRaisesRegex(PilotValidationError, "hash-invalid"):
                self._validate(paths)


if __name__ == "__main__":
    unittest.main()
