import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from run_capture import OFFICIAL_FIELDS, capture_result, record_official_result


class RunCaptureTests(unittest.TestCase):
    def test_wait_then_capture_once(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "metrics.csv", Path(directory) / "result.csv"
            self.assertFalse(capture_result(source, output, "baseline", "S025"))
            header = "evaluation_episode,repetition,scenario_id,outcome,steps\n"
            source.write_text(header)
            self.assertFalse(capture_result(source, output, "baseline", "S025"))
            source.write_text(header + "1,1,S025,collision,42")
            self.assertFalse(capture_result(source, output, "baseline", "S025"))
            source.write_text(header + "1,1,S025,collision,42\n")
            for _ in range(2):
                self.assertTrue(capture_result(source, output, "baseline", "S025"))
            with output.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["instance"], "baseline")
            self.assertEqual(rows[0]["steps"], "42")

    def test_reject_wrong_or_multiple_episodes(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "metrics.csv", Path(directory) / "result.csv"
            header = "evaluation_episode,repetition,scenario_id,outcome\n"
            for payload in ("1,1,S026,collision\n", "1,1,S025,unknown\n",
                            "1,1,S025,success\n2,1,S025,success\n"):
                source.write_text(header + payload)
                with self.assertRaises(ValueError):
                    capture_result(source, output, "baseline", "S025")
                self.assertFalse(output.exists())

    def test_official_row_uses_production_outcome_and_frozen_checksum(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, metrics, official = root / "result.csv", root / "metrics", root / "official.csv"
            metrics.mkdir()
            scenarios, manifest, checkpoint = root / "scenarios.yaml", root / "manifest.yaml", root / "actor.pt"
            result.write_text("instance,evaluation_episode,repetition,scenario_id,outcome,elapsed_s\nbaseline,1,1,S007,collision,8.5\n")
            (metrics / "evaluation_trajectory.csv").write_text("x_m,y_m\n0,0\n3,4\n3,8\n")
            scenarios.write_text("scenarios:\n- scenario_id: S007\n  seed: 3414\n")
            manifest.write_text("scenario_manifest_checksum: " + "a" * 64 + "\n")
            checkpoint.write_bytes(b"frozen actor")
            kwargs = dict(result_path=result, metrics_directory=metrics, official_path=official,
                          scenarios_path=scenarios, manifest_path=manifest, checkpoint_path=checkpoint,
                          run_id="run-7")
            record_official_result(**kwargs)
            record_official_result(**kwargs)
            with official.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(tuple(rows[0]), OFFICIAL_FIELDS)
            self.assertEqual((rows[0]["success"], rows[0]["collision"], rows[0]["timeout"], rows[0]["deadlock"]), ("0", "1", "0", "0"))
            self.assertEqual(rows[0]["terminal_reason"], "collision")
            self.assertEqual(rows[0]["path_length_m"], "9.000000000")
            self.assertEqual(rows[0]["time_to_goal_s"], "")
            self.assertEqual(rows[0]["scenario_manifest_checksum"], "a" * 64)

    def test_failed_production_terminal_outcomes_are_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scenarios, manifest, checkpoint = root / "scenarios.yaml", root / "manifest.yaml", root / "actor.pt"
            scenarios.write_text("scenarios:\n- scenario_id: S001\n  seed: 3408\n")
            manifest.write_text("scenario_manifest_checksum: " + "b" * 64 + "\n")
            checkpoint.write_bytes(b"actor")
            official = root / "official.csv"
            for number, outcome in enumerate(("success", "timeout", "deadlock"), 1):
                result, metrics = root / f"result{number}.csv", root / f"metrics{number}"
                metrics.mkdir()
                result.write_text(f"instance,evaluation_episode,repetition,scenario_id,outcome,elapsed_s\nlarge_1p5,1,1,S001,{outcome},4.0\n")
                record_official_result(result_path=result, metrics_directory=metrics, official_path=official,
                    scenarios_path=scenarios, manifest_path=manifest, checkpoint_path=checkpoint, run_id=f"run-{number}")
            with official.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["terminal_reason"] for row in rows], ["success", "timeout", "deadlock"])
            self.assertEqual([sum(int(row[name]) for name in ("success", "collision", "timeout", "deadlock")) for row in rows], [1, 1, 1])
