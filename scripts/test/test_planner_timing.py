#!/usr/bin/env python3
"""Offline surface tests for the shared high-resolution timing contract."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest


SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

from core.metrics import (  # noqa: E402
    DEADLINE_BUDGET_MS,
    PlannerTimer,
    PlannerTimingRecord,
    TrialEvent,
    decode_timing_record,
    decode_trial_event,
    encode_timing_record,
    encode_trial_event,
)


class PlannerTimingSurfaceTests(unittest.TestCase):
    def test_perf_counter_ns_conversion_is_exact(self) -> None:
        samples = iter((4_000_000_000, 4_012_500_000))
        timer = PlannerTimer(lambda: next(samples))
        result, elapsed_ms = timer.measure(lambda: "action-ready")
        self.assertEqual(result, "action-ready")
        self.assertEqual(elapsed_ms, 12.5)

    def test_clock_cannot_move_backwards(self) -> None:
        samples = iter((100, 99))
        timer = PlannerTimer(lambda: next(samples))
        with self.assertRaises(RuntimeError):
            timer.measure(lambda: None)

    def test_deadline_is_strictly_greater_than_30_hz_budget(self) -> None:
        self.assertEqual(DEADLINE_BUDGET_MS, 33.33)
        at_budget = PlannerTimingRecord("apf", "open", 1, 1, 33.33)
        above_budget = PlannerTimingRecord(
            "apf", "open", 1, 2, 33.34
        )
        self.assertFalse(at_budget.deadline_miss)
        self.assertTrue(above_budget.deadline_miss)

    def test_trial_event_round_trip_preserves_identity(self) -> None:
        event = TrialEvent(7, "scenario-a", "dwa", 41, 10.0, "SUCCESS", 12.0)
        self.assertEqual(decode_trial_event(encode_trial_event(event)), event)

    def test_timing_round_trip_preserves_cycle_identity(self) -> None:
        record = PlannerTimingRecord("tld3", "scenario-a", 7, 3, 9.25)
        self.assertEqual(decode_timing_record(encode_timing_record(record)), record)

    def test_invalid_identity_and_nonfinite_time_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TrialEvent(0, "scenario-a", "apf", 1, 0.0, "TRIAL_START", 0.0).validate()
        with self.assertRaises(ValueError):
            PlannerTimingRecord("apf", "scenario-a", 1, 1, float("nan")).validate()

    def test_all_controller_nodes_use_the_shared_hook(self) -> None:
        sources = {
            "apf": SCRIPTS.parent / "core" / "controllers.py",
            "dwa": SCRIPTS.parent / "core" / "controllers.py",
            "tld3": SCRIPTS / "deploy.py",
        }
        for controller, path in sources.items():
            text = path.read_text(encoding="utf-8")
            self.assertIn("from core.metrics import PlannerTimingPublisher", text)
            if controller in {"apf", "dwa"}:
                self.assertIn("PlannerTimingPublisher(self, planner_name)", text)
                self.assertIn(f'self._initialize_controller("{controller}")', text)
            else:
                self.assertIn(f'PlannerTimingPublisher(self, "{controller}")', text)
            self.assertIn(".measure(", text)
            self.assertIn(".publish_sample(", text)

    def test_timer_uses_high_resolution_monotonic_clock(self) -> None:
        source = (SCRIPTS.parent / "core" / "metrics.py").read_text(encoding="utf-8")
        self.assertIn("time.perf_counter_ns", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
