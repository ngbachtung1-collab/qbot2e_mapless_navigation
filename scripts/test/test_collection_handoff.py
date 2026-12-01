from __future__ import annotations

import json
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.dataset import HandoffError, build_handoff
from core.dataset import UnifiedCollectionStore, read_jsonl
from core.dataset import write_transition_links


def source_row(step: int, phase: str) -> dict:
    stamp = 10 + step * 2
    return {
        "ledger_row_id": f"run:1:{step}", "run_id": "run", "episode_id": 1,
        "scenario_instance_id": "CAND_x", "scenario_source_id": "S001",
        "scenario_family_id": "OPEN_GOAL_APPROACH", "configuration_hash": "a" * 64,
        "step_id": step, "collection_phase": phase,
        "control_tick_start_ns": 100 + step * 10, "control_tick_end_ns": 105 + step * 10,
        "observation_t": [float(step)] * 22, "observation_tp1": [float(step + 1)] * 22,
        "observation_t_source_stamp_ns": stamp, "observation_tp1_source_stamp_ns": stamp + 1,
        "history_source_observation_stamps_ns": [stamp],
        "normalized_action_executed": [0.2, 0.0], "reward_total": 0.1,
        "terminated": False, "truncated": False, "terminal_reason": "NONE",
        "keyboard_pressed": phase == "EXPERT_KEYBOARD",
        "key_event_id": "teleop-event:1" if phase == "EXPERT_KEYBOARD" else None,
        "action_interrupted": phase == "EXPERT_KEYBOARD",
        "interrupting_key_event_id": "teleop-event:2" if phase == "EXPERT_KEYBOARD" else None,
        "actor_output_status": "ACTOR_NOT_AVAILABLE", "actor_missing_reason": "NO_CHECKPOINT",
    }


class CollectionHandoffTest(unittest.TestCase):
    def test_terminal_inspection_filters_episodes_and_fails_closed(self):
        tool = Path(__file__).resolve().parents[2] / "tools" / "dataset_inspection.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger = root / "terminal_handshakes.jsonl"
            ledger.write_text(json.dumps({"episode_id": 7, "status": "CONFIRMED", "outcome": "GOAL"}) + "\n")
            command = [sys.executable, str(tool), "terminal-handshake", str(root), "--episode-id"]
            result = subprocess.run([*command, "7"], capture_output=True, text=True, check=True)
            self.assertIn("Episode 7: GOAL / CONFIRMED", result.stdout)
            result = subprocess.run([*command, "8"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("No terminal record for episode 8", result.stderr)
            ledger.write_text("{broken\n")
            result = subprocess.run([*command, "7"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("invalid JSON", result.stderr)

    def test_dataset_tool_commands_expose_required_arguments(self):
        tool = Path(__file__).resolve().parents[2] / "tools" / "dataset_inspection.py"
        for command, options in {
            "collection-handoff": ("--collection-root", "--depth-links", "--output"),
            "finalize": ("--ledger", "--observations", "--out"),
            "traceability-links": ("--ledger", "--observations", "--output"),
        }.items():
            with self.subTest(command=command):
                result = subprocess.run([sys.executable, str(tool), command, "--help"],
                                        capture_output=True, text=True, check=True)
                for option in options:
                    self.assertIn(option, result.stdout)

    def _fixture(self, root: Path):
        collection = root / "collection"
        store = UnifiedCollectionStore(collection)
        store.append(source_row(0, "EXPERT_KEYBOARD"))
        store.append(source_row(1, "AUTONOMOUS_EXPLORATION"))
        stamps = (10, 11, 12, 13)
        observations = root / "observations.jsonl"
        observations.write_text("".join(json.dumps({
            "observation_source_timestamp_ns": stamp,
            "raw_depth_frame_id": f"depth-{stamp}",
            "depth_binding_status": "MATCHED_EXACT_SOURCE_TIMESTAMP",
        }) + "\n" for stamp in stamps))
        links = root / "transition_depth_links.jsonl"
        write_transition_links(collection / "level_a.jsonl", observations, links)
        return collection, links

    def test_builds_hash_bound_indexes_without_claiming_minibatches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            collection, links = self._fixture(root)
            out = root / "handoff"
            result = build_handoff(collection_root=collection, depth_links_path=links,
                                   output_directory=out)
            self.assertEqual(result["status"], "C6_HANDOFF_INDEXES_READY")
            self.assertEqual(result["source_counts"]["level_a"], 2)
            self.assertEqual(result["actual_minibatch_selections_status"],
                             "NOT_OBSERVABLE_NO_SOURCE_PROVIDED")
            self.assertEqual(len(read_jsonl(out / "raw_steps.jsonl")), 2)
            self.assertEqual(len(read_jsonl(out / "control_press_intervals.jsonl")), 1)
            raw_index = read_jsonl(out / "raw_steps.jsonl")[0]
            self.assertNotIn("observation_t", raw_index)

    def test_rejects_level_b_hash_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            collection, links = self._fixture(root)
            rows = read_jsonl(collection / "level_b.jsonl")
            rows[0]["accepted"] = not rows[0]["accepted"]
            (collection / "level_b.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(HandoffError, "row hash mismatch"):
                build_handoff(collection_root=collection, depth_links_path=links,
                              output_directory=root / "out")

    def test_requires_depth_link_for_every_raw_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            collection, links = self._fixture(root)
            links.write_text(links.read_text().splitlines()[0] + "\n")
            with self.assertRaisesRegex(HandoffError, "every Level-A row"):
                build_handoff(collection_root=collection, depth_links_path=links,
                              output_directory=root / "out")


if __name__ == "__main__":
    unittest.main()
