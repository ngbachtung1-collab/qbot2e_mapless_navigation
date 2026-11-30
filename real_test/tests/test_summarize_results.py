import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import summarize_results as subject


def row(instance, scenario, outcome):
    flags = {"success": ("1", "0", "0", "0"), "collision": ("0", "1", "0", "0"), "timeout": ("0", "0", "1", "0"), "deadlock": ("0", "0", "0", "1")}[outcome]
    return {"instance": instance, "scenario_id": scenario, "success": flags[0], "collision": flags[1], "timeout": flags[2], "deadlock": flags[3], "terminal_reason": outcome}


class SummaryTests(unittest.TestCase):
    def test_complete_summary_has_arithmetic_and_traceability(self):
        rows = [row(instance, scenario, "success" if number % 2 else "collision")
                for number, scenario in enumerate(subject.SCENARIOS, 1) for instance in subject.INSTANCES]
        output = subject.summarize(rows)
        self.assertEqual(len(output), 102)
        instances, pairs = output[:2], output[2:]
        for aggregate in instances:
            self.assertEqual(int(aggregate["error_count"]), int(aggregate["collision_count"]) + int(aggregate["timeout_count"]) + int(aggregate["deadlock_count"]))
            self.assertEqual(int(aggregate["total_count"]), int(aggregate["success_count"]) + int(aggregate["error_count"]))
            self.assertEqual(float(aggregate["success_rate"]), int(aggregate["success_count"]) / int(aggregate["total_count"]))
        self.assertEqual([pair["scenario_id"] for pair in pairs], list(subject.SCENARIOS))

    def test_missing_pair_fails_without_writing_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path, output_path = Path(directory) / "trials.csv", Path(directory) / "summary.csv"
            with input_path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["instance", "scenario_id", "success", "collision", "timeout", "deadlock", "terminal_reason"])
                writer.writeheader()
                writer.writerow(row("baseline", "S001", "success"))
            with self.assertRaisesRegex(ValueError, "coverage incomplete"):
                subject.main(["--input", str(input_path), "--output", str(output_path)])
            self.assertFalse(output_path.exists())


if __name__ == "__main__":
    unittest.main()
