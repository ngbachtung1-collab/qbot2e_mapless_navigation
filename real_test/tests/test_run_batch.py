import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_batch


class Completed:
    def __init__(self, returncode, stdout):
        self.returncode, self.stdout = returncode, stdout


class BatchTests(unittest.TestCase):
    def test_default_plan_has_paired_100_frozen_ids_only(self):
        scenarios = run_batch._load_scenarios()
        plan = run_batch.make_plan(run_batch.VALID_INSTANCES, run_batch.parse_range("S001:S100", scenarios), None)
        self.assertEqual(len(plan), 200)
        self.assertEqual(plan[0], run_batch.BatchTrial("baseline", "S001"))
        self.assertEqual(plan[1], run_batch.BatchTrial("large_1p5", "S001"))
        self.assertEqual(plan[-1], run_batch.BatchTrial("large_1p5", "S100"))

    def test_resume_keeps_prior_rows_and_only_launches_later_pairs(self):
        scenarios = ("S001", "S002", "S003")
        plan = run_batch.make_plan(("baseline",), scenarios, "S002")
        self.assertEqual([trial.scenario_id for trial in plan], ["S002", "S003"])
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "journal.csv"
            journal.write_text("started_at_utc,instance,scenario_id,launch_returncode,status,outcome,production_result_file,detail\nold,baseline,S001,0,completed,success,/prior,result\n")
            with patch("run_batch.subprocess.run", return_value=Completed(1, "launch error")) as invoke:
                self.assertEqual(run_batch.run_plan(plan, journal), 1)
            self.assertEqual(invoke.call_count, 2)
            with journal.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["detail"], "result")
            self.assertEqual([row["scenario_id"] for row in rows], ["S001", "S002", "S003"])
            self.assertTrue(all(row["status"] == "failed" for row in rows[1:]))

    def test_each_pair_uses_only_run_launch_and_retains_result_or_failure(self):
        plan = (run_batch.BatchTrial("baseline", "S001"), run_batch.BatchTrial("large_1p5", "S001"))
        with tempfile.TemporaryDirectory() as directory:
            journal, result = Path(directory) / "journal.csv", Path(directory) / "result.csv"
            result.write_text("instance,evaluation_episode,repetition,scenario_id,outcome\nbaseline,1,1,S001,collision\n")
            calls = [Completed(0, f"[real_test][result] {result}\n"), Completed(2, "Gazebo failed")]
            with patch("run_batch.subprocess.run", side_effect=calls) as invoke:
                self.assertEqual(run_batch.run_plan(plan, journal), 1)
            command = invoke.call_args_list[0].args[0]
            self.assertEqual(command[:4], ["ros2", "launch", "qbot2e_sim", "real_test.launch.py"])
            self.assertIn("mode:=run", command)
            source = Path(run_batch.__file__).read_text()
            self.assertNotIn("tld3_td3", source)
            self.assertNotIn("cmd_vel", source)
            with journal.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["outcome"], "collision")
            self.assertEqual(rows[1]["status"], "failed")

    def test_dry_run_does_not_create_journal(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "journal.csv"
            self.assertEqual(run_batch.run_plan((run_batch.BatchTrial("baseline", "S001"),), journal, dry_run=True), 0)
            self.assertFalse(journal.exists())

    def test_recorded_pairs_are_skipped_without_mutating_official_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            official = Path(directory) / "trials.csv"
            contents = "instance,scenario_id\nbaseline,S001\n"
            official.write_text(contents)
            plan = run_batch.make_plan(run_batch.VALID_INSTANCES, ("S001", "S002"), None)
            complete = run_batch.recorded_pairs(official)
            remaining = tuple(trial for trial in plan if (trial.instance, trial.scenario_id) not in complete)
            self.assertEqual(remaining, (run_batch.BatchTrial("large_1p5", "S001"), run_batch.BatchTrial("baseline", "S002"), run_batch.BatchTrial("large_1p5", "S002")))
            self.assertEqual(official.read_text(), contents)


if __name__ == "__main__":
    unittest.main()
