#!/usr/bin/env python3
"""Build a hash-bound 0.30 m replay handoff from the post-reset source banks.

Only derived indexes and rewards are written. Original collection rows and
their recorded reward metadata are never changed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
from typing import Any

from core.reward import recorded_threshold_reward

ROOT = Path(__file__).resolve().parents[1]
EXPERT = ROOT / "dataset/collection_runs/expert_extension_v2"
AUTO = ROOT / "dataset/collection_runs/autonomous_restart_clean_20261103"
AUTO_MANIFEST = AUTO / "autonomous-clean-v1/free_explore_bank_v1/manifest.json"
DEFAULT_OUTPUT = ROOT / "dataset/collection_handoff/threshold_laser_v2_20261110"


def canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_hash(record: dict, field: str, context: str) -> None:
    body = dict(record)
    claimed = body.pop(field, None)
    require(isinstance(claimed, str) and canonical(body) == claimed, f"{context}: invalid {field}")


def build(output: Path, *, reward_version: str = "sim09_threshold_laser_v2") -> dict:
    if reward_version not in {"sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"}:
        raise ValueError("unsupported derived reward version")
    threshold, penalty = ({"sim09_threshold_laser_v2": (0.30, 1.0), "sim09_threshold_laser_v3": (0.40, 5.0), "sim09_threshold_laser_v4": (0.30, 3.0), "sim09_threshold_laser_v5": (0.30, 0.5), "sim09_threshold_laser_v6": (0.30, 0.25), "sim09_threshold_laser_v7": (0.40, 0.5), "sim09_threshold_laser_v8": (0.40, 0.5), "sim09_threshold_laser_v9": (0.30, 0.2), "sim09_threshold_laser_v10": (0.40, 0.2), "sim09_threshold_laser_v11": (0.40, 0.2)}[reward_version])
    output = output.resolve()
    require(not output.exists(), f"output already exists: {output}")
    progress_path = EXPERT / "operator_progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    sessions = progress["counted_sessions"]
    require(progress["accepted_total"] == progress["target"] == sum(x["accepted_transitions"] for x in sessions),
            "expert progress does not reconcile with the frozen target")
    auto = json.loads(AUTO_MANIFEST.read_text(encoding="utf-8"))
    verify_hash(auto, "manifest_sha256", "autonomous bank manifest")
    require(auto["accepted_count"] == auto["target"] == len(auto["accepted_entries"]),
            "autonomous manifest does not reconcile with its frozen target")

    references: list[dict] = []
    labels: list[dict] = []
    seen: set[tuple[str, str]] = set()
    counts: Counter[str] = Counter()

    def add(entry: dict, a: dict, b: dict, source_path: Path, origin: str) -> None:
        key = (str(source_path.resolve().relative_to(ROOT)), str(entry["source_ledger_row_id"]))
        require(key not in seen, f"duplicate source transition: {key}")
        seen.add(key)
        verify_hash(a, "ledger_row_sha256", str(key))
        verify_hash(b, "ledger_row_sha256", str(key) + " Level B")
        require(a.get("ledger_row_sha256") == entry.get("level_a_row_sha256") == b.get("level_a_row_sha256"),
                f"{key}: Level-A identity mismatch")
        require(b.get("accepted") is True and b.get("replay_eligible") is True
                and b.get("transition_id") == entry.get("transition_id")
                and b.get("source_ledger_row_id") == entry.get("source_ledger_row_id")
                and a.get("scenario_instance_id") == b.get("scenario_instance_id") == entry.get("scenario_instance_id")
                and a.get("run_id") == b.get("run_id") == entry.get("run_id")
                and a.get("episode_id") == b.get("episode_id") == entry.get("episode_id")
                and a.get("scenario_family_id") == b.get("scenario_family_id")
                and a.get("configuration_hash") == b.get("configuration_hash")
                and a.get("collection_phase") == b.get("origin") == entry.get("origin") == origin,
                f"{key}: accepted membership or scenario mismatch")
        components = a.get("reward_components") or {}
        distance = components.get("laser_minimum_range_m")
        require(components.get("reward_version") == "sim09_threshold_laser_v2"
                and components.get("laser_valid") is True and components.get("laser_status") in ("hit", "no_hit")
                and isinstance(components.get("laser_stamp_ns"), int) and components["laser_stamp_ns"] > 0
                and isinstance(distance, (int, float)) and math.isfinite(distance) and distance > 0,
                f"{key}: missing valid timestamped laser measurement")
        values = [components.get(name) for name in ("goal", "collision", "progress", "static_proximity")]
        require(all(isinstance(x, (int, float)) and math.isfinite(x) for x in values),
                f"{key}: invalid additive reward components")
        goal, collision, progress, old_proximity = map(float, values)
        reason = a.get("terminal_reason")
        require(reason in ("NONE", "GOAL", "COLLISION", "TIMEOUT")
                and bool(a.get("terminated")) == (reason in ("GOAL", "COLLISION"))
                and bool(a.get("truncated")) == (reason == "TIMEOUT")
                and goal == (30.0 if reason == "GOAL" else 0.0)
                and collision == (-20.0 if reason == "COLLISION" else 0.0),
                f"{key}: terminal outcome and reward components disagree")
        previous, following = a.get("observation_t"), a.get("observation_tp1")
        require(isinstance(previous, list) and isinstance(following, list)
                and len(previous) == len(following) == 22,
                f"{key}: invalid observation dimensions")
        normalized = (previous[18], following[18])
        require(all(isinstance(x, (float, int)) and math.isfinite(x) and 0 <= x < 1 for x in normalized)
                and math.isclose(progress, (normalized[0] - normalized[1]) * math.sqrt(50) * 15,
                                 rel_tol=0, abs_tol=1e-4),
                f"{key}: progress does not match the recorded goal distances and gain")
        require(components.get("dynamic_clearance") == 0.0 and components.get("time_penalty") == 0.0
                and math.isclose(float(a["reward_total"]), goal + collision + progress + old_proximity,
                                 rel_tol=0, abs_tol=1e-8), f"{key}: original reward does not reconcile")
        history = a.get("history_source_ref") or {}
        require(history.get("status") == "SOURCE_TRUE", f"{key}: history is not source-true")
        lengths = []
        for side in ("t", "tp1"):
            obs = history.get(f"history_{side}_observations") or []
            stamps = history.get(f"history_{side}_observation_stamps_ns") or []
            raw = history.get(f"history_{side}_raw_depth_frame_ids") or []
            require(len(obs) == len(stamps) == len(raw) and bool(obs)
                    and all(isinstance(x, int) and x > 0 for x in stamps)
                    and all(y > x for x, y in zip(stamps, stamps[1:]))
                    and all(isinstance(x, str) and x for x in raw)
                    and obs[-1] == a.get("observation_" + side), f"{key}: invalid history references")
            lengths.append(len(obs))
        eligible = min(lengths) >= 9
        counts[f"{origin}_total"] += 1
        counts[f"{origin}_h9_eligible" if eligible else f"{origin}_h9_short_history"] += 1
        new_proximity, new_total = recorded_threshold_reward(
            goal=goal, collision=collision, progress=progress, distance=distance,
            threshold=threshold, penalty=penalty, reward_version=reward_version, terminal_reason=reason)
        if not math.isclose(old_proximity, new_proximity, abs_tol=1e-9):
            counts[f"{origin}_proximity_corrected"] += 1
        reference = {"source_level_a_path": key[0], "source_ledger_row_id": key[1],
                     "level_a_row_sha256": a["ledger_row_sha256"], "origin": origin,
                     "run_id": a["run_id"], "scenario_instance_id": a["scenario_instance_id"]}
        label = {"schema_version": "c6-threshold-laser-reward-derived-1.0",
                 "reward_version": reward_version, **reference,
                 "source_level_a_sha256": a["ledger_row_sha256"],
                 "laser_threshold_m": threshold, "laser_maximum_penalty": penalty,
                 "laser_minimum_range_m": distance,
                 "recorded_proximity": old_proximity, "derived_proximity": new_proximity,
                 "new_training_reward": new_total,
                 "td3_bootstrap_terminal": reason in ("GOAL", "COLLISION")}
        references.append(reference)
        labels.append(label)

    for session in sessions:
        sid, request = session["session_id"], session["request_id"]
        bank = json.loads((EXPERT / sid / "expert_bank_v1/progress.json").read_text(encoding="utf-8"))
        verify_hash(bank, "state_sha256", sid + " progress")
        review = json.loads((EXPERT / "reviews" / f"{request}.review.json").read_text(encoding="utf-8"))
        require(bank.get("session_id") == sid and bank.get("purpose") == "EXPERT"
                and len(bank["accepted_entries"]) == session["accepted_transitions"]
                and review.get("expert_quality_approved") is True
                and review.get("outcome") in ("GOAL", "COLLISION")
                and review.get("scenario_instance_id") == session["scenario_instance_id"],
                f"{sid}: bank or expert review mismatch")
        directory = EXPERT / "expert_sessions" / request / "collection"
        path = directory / "level_a.jsonl"
        aa = {row["ledger_row_id"]: row for row in read_rows(path)}
        bb = {row["transition_id"]: row for row in read_rows(directory / "level_b.jsonl")}
        for entry in bank["accepted_entries"]:
            require(entry.get("review_id") == review.get("review_id"), f"{sid}: review identity mismatch")
            add(entry, aa[entry["source_ledger_row_id"]], bb[entry["transition_id"]], path, "EXPERT_KEYBOARD")

    pending = {entry["transition_id"]: entry for entry in auto["accepted_entries"]}
    require(len(pending) == len(auto["accepted_entries"]), "duplicate autonomous transition IDs")
    for directory in sorted((AUTO / "autonomous_sessions").glob("*/collection")):
        a_path, b_path = directory / "level_a.jsonl", directory / "level_b.jsonl"
        if not a_path.is_file() or not b_path.is_file():
            continue
        bb = {row["transition_id"]: row for row in read_rows(b_path) if row.get("transition_id") in pending}
        if not bb:
            continue
        aa = {row["ledger_row_id"]: row for row in read_rows(a_path)}
        for transition_id, b in bb.items():
            entry = pending.pop(transition_id)
            add(entry, aa[entry["source_ledger_row_id"]], b, a_path, "AUTONOMOUS_EXPLORATION")
    require(not pending, f"{len(pending)} autonomous transitions lack their recorded source")
    require(counts["EXPERT_KEYBOARD_total"] == progress["accepted_total"]
            and counts["AUTONOMOUS_EXPLORATION_total"] == auto["accepted_count"], "source count mismatch")

    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".threshold_laser_handoff_", dir=output.parent))
    try:
        index, rewards = temp / "exact_inclusion.jsonl", temp / "reward_relabel.jsonl"
        for path, records in ((index, references), (rewards, labels)):
            path.write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                                    for row in records), encoding="utf-8")
        manifest = {"schema_version": "threshold-laser-handoff-1.0",
                    "status": "FROZEN_THRESHOLD_LASER_MEMBERSHIP_VERIFIED",
                    "reward_version": reward_version, "laser_threshold_m": threshold,
                    "laser_maximum_penalty": penalty,
                    "combined_expert": counts["EXPERT_KEYBOARD_total"],
                    "autonomous": counts["AUTONOMOUS_EXPLORATION_total"],
                    "h9_eligible": {"expert": counts["EXPERT_KEYBOARD_h9_eligible"],
                                    "autonomous": counts["AUTONOMOUS_EXPLORATION_h9_eligible"]},
                    "counts": dict(counts), "exact_inclusion_sha256": file_hash(index),
                    "reward_relabel_sha256": file_hash(rewards),
                    "source_expert_progress_sha256": file_hash(progress_path),
                    "source_autonomous_manifest_sha256": file_hash(AUTO_MANIFEST),
                    "reward_method": f"goal {50 if reward_version in {'sim09_threshold_laser_v8', 'sim09_threshold_laser_v11'} else 30}; preserve collision and progress; apply -{penalty:g} below {threshold:g} m"}
        (temp / "handoff_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temp.rename(output)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reward-version", choices=("sim09_threshold_laser_v2", "sim09_threshold_laser_v3", "sim09_threshold_laser_v4", "sim09_threshold_laser_v5", "sim09_threshold_laser_v6", "sim09_threshold_laser_v7", "sim09_threshold_laser_v8", "sim09_threshold_laser_v9", "sim09_threshold_laser_v10", "sim09_threshold_laser_v11"),
                        default="sim09_threshold_laser_v2")
    args = parser.parse_args()
    print(json.dumps(build(args.output_dir, reward_version=args.reward_version), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
