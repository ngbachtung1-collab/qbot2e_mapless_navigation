#!/usr/bin/env python3
"""Synthetic C0-C7 collection walkthrough; never a production collection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from collection_handoff import build_handoff
from expert_transition_core import ExpertTransitionCore
from raw_capture_core import RawDepthStore
from unified_capture_finalize import finalize
from unified_collection_store import UnifiedCollectionStore, read_jsonl


SCENARIO = {
    "scenario_instance_id": "SYNTHETIC_DRY_RUN_ONLY",
    "scenario_source_id": "SYNTHETIC_S001",
    "scenario_family_id": "SYNTHETIC_OPEN_GOAL",
    "configuration_hash": "0" * 64,
    "source_epoch_id": "default",
}
NO_ACTOR = {
    "actor_output_status": "ACTOR_NOT_AVAILABLE",
    "actor_pre_noise_proposal": None,
    "actor_missing_reason": "SYNTHETIC_DRY_RUN_NO_CHECKPOINT",
}


def _event(sequence: int, kind: str, key: str, timestamp_ns: int) -> dict[str, Any]:
    return {"event_seq": sequence, "event": kind, "key": key,
            "clock_domain": "STEADY_MONOTONIC_NS", "timestamp_ns": timestamp_ns}


def _capture(store: RawDepthStore, stamp: int, value: float) -> str:
    payload = bytes([stamp % 251]) * 8
    frame = store.add_frame(stamp_ns=stamp, encoding="32FC1", height=2, width=1,
                            step_bytes=4, frame_id_text="synthetic_depth", payload=payload)
    store.add_observation(stamp_ns=stamp, vector=[value] * 22, frame_id_text="base_footprint")
    return frame["raw_depth_frame_id"]


def _autonomous_row(*, step: int, episode: int, t: int, tp1: int,
                    state: float, next_state: float, action: list[float],
                    reward: float, collision: bool = False) -> dict[str, Any]:
    return {
        "schema_version": "unified-level-a-1.0",
        "ledger_row_id": f"synthetic-auto:{episode}:{step}", "run_id": "synthetic-auto",
        "episode_id": episode, "step_id": step, **SCENARIO,
        "collection_phase": "AUTONOMOUS_EXPLORATION", "command_source": "SYNTHETIC_FIXTURE",
        "control_mode": "SYNTHETIC_RANDOM", "control_tick_start_ns": 1000 + t * 10,
        "control_tick_end_ns": 1005 + t * 10, "observation_t": [state] * 22,
        "observation_tp1": [next_state] * 22, "observation_t_source_stamp_ns": t,
        "observation_tp1_source_stamp_ns": tp1,
        "history_source_observation_stamps_ns": list(range(max(10, t - 2), t + 1)),
        "normalized_action_executed": action, "command_v_mps": action[0] * 0.5,
        "command_omega_radps": action[1] * 1.57, "measured_v_mps": action[0] * 0.4,
        "measured_omega_radps": action[1] * 1.2, "reward_total": reward,
        "reward_components": {"synthetic_total": reward}, "terminated": collision,
        "truncated": False, "terminal_reason": "COLLISION" if collision else "NONE",
        "keyboard_pressed": False, "key_event_id": None, "action_interrupted": False,
        "actor_output_status": "ACTOR_NOT_AVAILABLE",
        "actor_missing_reason": "SYNTHETIC_DRY_RUN_NO_CHECKPOINT",
    }


def run_dry_run(output_directory: Path) -> dict[str, Any]:
    root = output_directory.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    capture_root, collection_root = root / "capture", root / "collection"
    depth, collection = RawDepthStore(capture_root), UnifiedCollectionStore(collection_root)
    depth_ids = {stamp: _capture(depth, stamp, value) for stamp, value in (
        (10, 0.0), (11, 0.1), (12, 0.1), (13, 0.1),
        (14, 0.4), (15, 0.8), (16, 0.0))}

    expert = ExpertTransitionCore(maximum_history_length=18)
    first = expert.add_observation(timestamp_ns=10, vector=[0.0] * 22,
                                   raw_depth_frame_id=depth_ids[10])
    del first
    expert.apply_key_event(_event(1, "KEYDOWN", "W", 100))
    identity = {"run_id": "synthetic-expert", "episode_id": 1, "step_id": 0, **SCENARIO}
    assert expert.open_action(tick_start_ns=101, identity=identity, normalized_action=[1.0, 0.0],
                              command_v_mps=0.5, command_omega_radps=0.0,
                              actor_evidence=NO_ACTOR).accepted
    consequence = expert.add_observation(timestamp_ns=11, vector=[0.1] * 22,
                                         raw_depth_frame_id=depth_ids[11])
    collection.append(expert.close_action(
        tick_end_ns=102, consequence=consequence, measured_v_mps=0.4, measured_omega_radps=0.0,
        reward_total=0.1, reward_components={"synthetic_progress": 0.1},
        terminated=False, truncated=False, terminal_reason="NONE"))

    identity["step_id"] = 1
    assert expert.open_action(tick_start_ns=103, identity=identity, normalized_action=[1.0, 0.0],
                              command_v_mps=0.5, command_omega_radps=0.0,
                              actor_evidence=NO_ACTOR).accepted
    expert.apply_key_event(_event(2, "KEYUP", "W", 104))
    consequence = expert.add_observation(timestamp_ns=12, vector=[0.1] * 22,
                                         raw_depth_frame_id=depth_ids[12])
    collection.append(expert.close_action(
        tick_end_ns=105, consequence=consequence, measured_v_mps=0.2, measured_omega_radps=0.0,
        reward_total=0.0, reward_components={"synthetic_progress": 0.0},
        terminated=False, truncated=False, terminal_reason="NONE"))
    rejected_after_release = expert.open_action(
        tick_start_ns=106, identity={**identity, "step_id": 2}, normalized_action=[0.0, 0.0],
        command_v_mps=0.0, command_omega_radps=0.0, actor_evidence=NO_ACTOR)

    # Repeated state, steering change, collision, then an explicit new episode.
    collection.append(_autonomous_row(step=0, episode=1, t=12, tp1=13,
                                      state=0.1, next_state=0.1, action=[0.2, 0.0], reward=0.0))
    collection.append(_autonomous_row(step=1, episode=1, t=13, tp1=14,
                                      state=0.1, next_state=0.4, action=[0.2, 0.8], reward=0.3))
    collection.append(_autonomous_row(step=2, episode=1, t=14, tp1=15,
                                      state=0.4, next_state=0.8, action=[0.2, -0.8],
                                      reward=-20.0, collision=True))
    collection.append(_autonomous_row(step=0, episode=2, t=15, tp1=16,
                                      state=0.8, next_state=0.0, action=[0.1, 0.0], reward=0.0))

    finalization = finalize(collection_root / "level_a.jsonl", capture_root / "observations.jsonl",
                            root / "finalized")
    handoff = build_handoff(collection_root=collection_root,
                            depth_links_path=Path(finalization["links_path"]),
                            output_directory=root / "handoff")
    level_a, level_b = read_jsonl(collection_root / "level_a.jsonl"), read_jsonl(collection_root / "level_b.jsonl")
    report = {
        "schema_version": "unified-collection-dry-run-1.0",
        "status": "PASS_SYNTHETIC_C0_C7_WALKTHROUGH",
        "production_collection": False,
        "level_a_rows": len(level_a), "level_b_rows": len(level_b),
        "expert_rows": sum(row["collection_phase"] == "EXPERT_KEYBOARD" for row in level_a),
        "autonomous_rows": sum(row["collection_phase"] == "AUTONOMOUS_EXPLORATION" for row in level_a),
        "post_release_open_rejected": not rejected_after_release.accepted,
        "release_completed_prior_action": bool(level_a[1]["action_interrupted"]),
        "collision_rows": sum(row["terminal_reason"] == "COLLISION" for row in level_a),
        "episode_ids": sorted({(row["run_id"], row["episode_id"]) for row in level_a}),
        "depth_links": finalization["transition_depth_link_count"],
        "handoff_status": handoff["status"],
        "quota_status": "NOT_MET_SYNTHETIC_FIXTURE_ONLY",
        "cases": ["KEYDOWN", "HELD", "KEYUP", "REPEATED_STATE", "STEERING_CHANGE",
                  "COLLISION", "EPISODE_RESET"],
    }
    (root / "dry_run_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                               encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synthetic unified collection walkthrough")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_dry_run(args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
