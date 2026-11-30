from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.teleop_validation import validate_mapping as validate
from core.dataset import canonical_sha256


def rows() -> list[dict[str, object]]:
    source: list[dict[str, object]] = []
    timestamp = 0
    for sequence, key in enumerate(("W", "A", "S", "D", "Q", "E"), 1):
        timestamp += 10
        source.append({"kind": "KEY_EVENT", "event": "KEYDOWN", "key": key,
                       "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": timestamp})
        timestamp += 1
        source.append({"kind": "COMMAND", "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": timestamp,
                       "linear_x_mps": 0.5 if key == "W" else -0.5 if key == "S" else 0.0,
                       "angular_z_radps": 1.57 if key == "A" else -1.57 if key == "D" else 0.0,
                       "linear_z_mps": 1.0 if key == "Q" else -1.0 if key == "E" else 0.0})
        timestamp += 1
        source.append({"kind": "KEY_EVENT", "event": "KEYUP", "key": key,
                       "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": timestamp})
        timestamp += 1
        source.append({"kind": "COMMAND", "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": timestamp,
                       "linear_x_mps": 0.0, "angular_z_radps": 0.0, "linear_z_mps": 0.0})
    timestamp += 1
    source += [{"kind": "KEY_EVENT", "event": "FOCUS_LOST", "key": "", "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": timestamp},
               {"kind": "COMMAND", "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": timestamp + 1,
                "linear_x_mps": 0.0, "angular_z_radps": 0.0, "linear_z_mps": 0.0}]
    previous = None
    output = []
    for number, row in enumerate(source, 1):
        row = dict(row, ledger_row_id=f"test:{number}", previous_ledger_row_sha256=previous)
        row["ledger_row_sha256"] = canonical_sha256(row)
        previous = row["ledger_row_sha256"]
        output.append(row)
    return output


class TeleopMappingValidationTest(unittest.TestCase):
    def test_complete_mapping_and_each_release_stop_pass(self) -> None:
        report = validate(rows())
        self.assertEqual(report["status"], ["PASS_INSTALLED_MAPPING_AND_RELEASE_STOPS"])
        self.assertEqual(report["observed_mapping"]["A"]["angular_z_radps"], 1.57)
        self.assertFalse(report["observed_mapping"]["Q"]["planar_expert_eligible"])

    def test_tamper_is_rejected(self) -> None:
        evidence = rows()
        evidence[1]["linear_x_mps"] = 99.0
        self.assertIn("FAILED_LEDGER_HASH", validate(evidence)["status"])

    def test_missing_stop_is_rejected(self) -> None:
        evidence = rows()
        evidence = [row for row in evidence if not (row.get("kind") == "COMMAND" and row.get("timestamp_ns") == 13)]
        self.assertIn("FAILED_W_RELEASE_DID_NOT_STOP", validate(evidence)["status"])


if __name__ == "__main__":
    unittest.main()
