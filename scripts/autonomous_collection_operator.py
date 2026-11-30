#!/usr/bin/env python3
"""One-command, GUI-visible operator entry point for autonomous collection.

The collection host remains the authority for scene setup, terminal receipts,
and bank admission.  This small operator chooses one as-yet-unattempted v11
scenario and makes the resulting bank status easy to read at the terminal.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_ROOT = ROOT / "dataset/collection_runs/autonomous_exploration_v1"
DEFAULT_SESSION_ID = "autonomous-v11-remaining98"
DEFAULT_TARGET = 1891
DEFAULT_MANIFEST = (
    ROOT / "dataset/scenario_design/extensions/v11_scrambled_start_goal"
    / "autonomous_remaining_98/scenario_manifest.jsonl"
)
DEFAULT_INDEX = (
    ROOT / "dataset/scenario_design/extensions/v11_scrambled_start_goal"
    / "generated_eligible/materialization_index.json"
)
DEFAULT_SEED = 20261059


def json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON object required: {path}")
    return value


def json_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def progress_path(artifact_root: Path, session_id: str) -> Path:
    return artifact_root / session_id / "free_explore_bank_v1" / "progress.json"


def read_progress(artifact_root: Path, session_id: str) -> dict[str, Any]:
    path = progress_path(artifact_root, session_id)
    if not path.is_file():
        return {"accepted_entries": [], "episode_audit": [], "target": DEFAULT_TARGET}
    return json_object(path)


def attempted_ids(progress: dict[str, Any]) -> set[str]:
    result: set[str] = set()
    for audit in progress.get("episode_audit", []):
        if not isinstance(audit, dict):
            continue
        # A scene whose Gazebo session failed before readiness was never
        # attempted in the collection sense.  Keep it eligible for retry.
        if (audit.get("setup_status") == "FAILED_BEFORE_READY"
                and not audit.get("accepted_transition_ids")):
            continue
        scenario_id = audit.get("scenario_instance_id")
        if isinstance(scenario_id, str):
            result.add(scenario_id)
    return result


def next_scenario(manifest: Path, progress: dict[str, Any]) -> dict[str, Any] | None:
    used = attempted_ids(progress)
    for row in json_lines(manifest):
        if row.get("partition") != "TRAIN_POOL":
            continue
        scenario_id = row.get("scenario_instance_id")
        if isinstance(scenario_id, str) and scenario_id not in used:
            return row
    return None


def status(manifest: Path, progress: dict[str, Any], target: int) -> None:
    accepted = len(progress.get("accepted_entries", []))
    next_row = next_scenario(manifest, progress)
    rows = [row for row in json_lines(manifest) if row.get("partition") == "TRAIN_POOL"]
    print("Autonomous collection status")
    print(f"  Accepted in v11 bank: {accepted} / {target}")
    print(f"  Scenarios attempted: {len(attempted_ids(progress))} / {len(rows)}")
    if next_row is None:
        print("  New scenario available: NO")
    else:
        print("  New scenario available: YES")
        print("  Next scenario: "
              f"{next_row.get('source_scenario_id')} / {next_row['scenario_instance_id']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one reviewed autonomous GUI collection episode")
    parser.add_argument("--status", action="store_true", help="Show totals and next scenario without launching")
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--session-id", default=DEFAULT_SESSION_ID)
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--scenario-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--materialization-index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--shadow-actor-checkpoint", type=Path, default=None,
                        help="optional trained H9 shadow actor; absent proposals are recorded explicitly")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--startup-timeout-s", type=float, default=120.0)
    parser.add_argument("--completion-timeout-s", type=float, default=900.0)
    parser.add_argument("--continuous", action="store_true", help="advance to the next scene after each successful episode")
    args = parser.parse_args()

    artifact_root = args.artifact_root.expanduser().resolve()
    manifest = args.scenario_manifest.expanduser().resolve()
    index = args.materialization_index.expanduser().resolve()
    checkpoint = None if args.shadow_actor_checkpoint is None else args.shadow_actor_checkpoint.expanduser().resolve()
    if not manifest.is_file() or not index.is_file():
        raise SystemExit("The v11 manifest or materialization index is missing.")
    progress = read_progress(artifact_root, args.session_id)
    if args.status:
        status(manifest, progress, args.target)
        return
    if len(progress.get("accepted_entries", [])) >= args.target:
        print("Autonomous v11 target already reached; no episode launched.")
        return
    if checkpoint is not None and not checkpoint.is_file():
        raise SystemExit(f"Native PyTorch checkpoint is missing: {checkpoint}")
    while True:
        row = next_scenario(manifest, progress)
        if row is None:
            print("No unattempted certified TRAIN_POOL scenario remains in this pool.")
            return

        print("Launching GUI-visible autonomous episode", flush=True)
        print(f"  Scenario: {row.get('source_scenario_id')} / {row['scenario_instance_id']}", flush=True)
        command = [
        sys.executable, str(ROOT / "scripts/autonomous_collection_host.py"),
        "--artifact-root", str(artifact_root),
        "--session-id", args.session_id,
        "--scenario-manifest", str(manifest),
        "--materialization-index", str(index),
        "--scenario-instance-id", str(row["scenario_instance_id"]),
        "--target", str(args.target),
        "--seed", str(args.seed),
        "--max-episodes", "1",
        "--startup-timeout-s", str(args.startup_timeout_s),
        "--completion-timeout-s", str(args.completion_timeout_s),
        "--gui",
        ]
        if checkpoint is not None:
            command.extend(["--shadow-actor-checkpoint", str(checkpoint)])
        completed = subprocess.run(command, check=False)
        updated = read_progress(artifact_root, args.session_id)
        print(f"Collection host exit code: {completed.returncode}", flush=True)
        status(manifest, updated, args.target)
        if completed.returncode or not args.continuous:
            raise SystemExit(completed.returncode)
        if len(updated.get("accepted_entries", [])) >= args.target:
            return
        if len(updated.get("accepted_entries", [])) <= len(progress.get("accepted_entries", [])):
            raise SystemExit("No transitions were admitted; continuous collection stopped for inspection.")
        progress = updated


if __name__ == "__main__":
    main()
