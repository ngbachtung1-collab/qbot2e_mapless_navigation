#!/usr/bin/env python3
"""Interactive operator shell for one-at-a-time reviewed expert collection.

The shell delegates recording and admission to ``expert_collection_host.py``.
It only selects an unhandled certified TRAIN_POOL scenario, reports immutable
recorder evidence, writes the operator's explicit review, and requests a
fail-closed teardown when the operator types ``skip``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
# The prior v10 one-scene handoff is exhausted.  v11 retains its verified
# maximum-obstacle geometry while supplying 100 independently certified,
# hash-bound start/goal placements for the approved expert-bank extension.
DEFAULT_MANIFEST = ROOT / "dataset/scenario_design/extensions/v11_scrambled_start_goal/handoff_ready/scenario_manifest.jsonl"
DEFAULT_INDEX = ROOT / "dataset/scenario_design/extensions/v11_scrambled_start_goal/generated_eligible/materialization_index.json"
DEFAULT_ARTIFACT_ROOT = ROOT / "dataset/collection_runs/expert_extension_v2"
DEFAULT_PROGRESS = DEFAULT_ARTIFACT_ROOT / "operator_progress.json"


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def train_pool(manifest: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(manifest)
    selected = [row for row in rows if row.get("partition") == "TRAIN_POOL"]
    if not selected:
        raise RuntimeError("manifest contains no TRAIN_POOL scenario")
    return selected


def approved_scenarios(review_root: Path) -> set[str]:
    approved: set[str] = set()
    for path in review_root.glob("*.review.json"):
        try:
            row = read_json(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if (row.get("outcome") in {"GOAL", "COLLISION"}
                and row.get("expert_quality_approved") is True):
            scenario = row.get("scenario_instance_id")
            if isinstance(scenario, str):
                approved.add(scenario)
    return approved


def skipped_scenarios(path: Path) -> set[str]:
    return {str(row["scenario_instance_id"]) for row in read_jsonl(path)
            if isinstance(row.get("scenario_instance_id"), str)}


def next_session_id(artifact_root: Path) -> str:
    highest = 0
    pattern = re.compile(r"^expert-ext-v(\d+):EXPERT:")
    sessions = artifact_root / "expert_sessions"
    if sessions.is_dir():
        for path in sessions.iterdir():
            match = pattern.match(path.name)
            if match:
                highest = max(highest, int(match.group(1)))
    return f"expert-ext-v{highest + 1}"


def paths_for(artifact_root: Path, review_root: Path, session_id: str) -> dict[str, Path]:
    request_id = f"{session_id}:EXPERT:000001"
    root = artifact_root / "expert_sessions" / request_id
    return {
        "request_id": Path(request_id),
        "root": root,
        "readiness": root / "readiness.json",
        "completion": root / "completion.json",
        "level_b": root / "collection/level_b.jsonl",
        "review_request": review_root / f"{request_id}.review-request.json",
        "review": review_root / f"{request_id}.review.json",
        "cancel": artifact_root / "operator_control" / f"{request_id}.cancel.json",
        "log": artifact_root / "operator_logs" / f"{request_id}.log",
    }


def evidence(paths: dict[str, Path]) -> dict[str, Any]:
    rows = read_jsonl(paths["level_b"])
    accepted = [row for row in rows
                if row.get("accepted") is True and row.get("replay_eligible") is True]
    completion = read_json(paths["completion"]) if paths["completion"].is_file() else {}
    return {
        "recorded": len(rows),
        "accepted": len(accepted),
        "goal_reached": completion.get("terminal_reason") == "GOAL"
                        and completion.get("terminated") is True,
        "collision_reached": completion.get("terminal_reason") == "COLLISION"
                             and completion.get("terminated") is True,
        "terminal_reason": completion.get("terminal_reason", "NOT_TERMINAL"),
    }


def collision_transition_evidence(paths: dict[str, Path]) -> dict[str, Any]:
    """Distinguish a collision receipt from a recorded collision transition."""
    rows = read_jsonl(paths["level_b"].parent / "level_a.jsonl")
    matching = [row for row in rows if row.get("terminal_reason") == "COLLISION"
                and row.get("terminated") is True]
    if not matching:
        return {"recorded": False, "collision_reward_component": None}
    component = matching[-1].get("reward_components")
    value = component.get("collision") if isinstance(component, dict) else None
    return {"recorded": True, "collision_reward_component": value}


def show_status(*, row: dict[str, Any], paths: dict[str, Path], progress: dict[str, Any],
                remaining_after_current: int) -> None:
    state = evidence(paths)
    print("\nCollection status")
    print(f"  Scenario: {row.get('source_scenario_id')} / {row['scenario_instance_id']}")
    print(f"  Transitions recorded this run: {state['recorded']}")
    print(f"  Transitions currently eligible: {state['accepted']}")
    print(f"  Goal actually reached: {'YES' if state['goal_reached'] else 'NO'}")
    print(f"  Terminal state: {state['terminal_reason']}")
    if state["collision_reached"]:
        collision = collision_transition_evidence(paths)
        print(f"  Collision transition recorded: {'YES' if collision['recorded'] else 'NO'}")
        if collision["recorded"]:
            print(f"  Collision reward component: {collision['collision_reward_component']}")
        else:
            print("  Collision occurred outside a recorded expert action; no collision reward transition was created.")
    print(f"  Accepted expert total: {progress['accepted_total']} / {progress['target']}")
    print(f"  New scenario available after this: {'YES' if remaining_after_current else 'NO'}"
          f" ({remaining_after_current} remaining)")


def wait_ready(process: subprocess.Popen[Any], readiness: Path, timeout_s: float, log: Path) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if readiness.is_file():
            status = read_json(readiness).get("status")
            if status != "READY_FOR_COMMAND_PASSIVE_EXPERT_SESSION":
                raise RuntimeError(f"session readiness failed: {status}")
            return
        code = process.poll()
        if code is not None:
            raise RuntimeError(f"collection host exited before readiness ({code}); see {log}")
        time.sleep(0.2)
    raise RuntimeError(f"collection startup timed out; see {log}")


def wait_exit(process: subprocess.Popen[Any], timeout_s: float) -> int:
    try:
        return process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            return process.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            process.kill()
            return process.wait(timeout=5.0)


def approve(paths: dict[str, Path], scenario: dict[str, Any], session_id: str) -> int:
    state = evidence(paths)
    outcome = str(state["terminal_reason"])
    if outcome not in {"GOAL", "COLLISION"} or not (state["goal_reached"] or state["collision_reached"]):
        raise RuntimeError("cannot approve: the recorder has no verified GOAL or COLLISION terminal receipt")
    if not paths["review_request"].is_file():
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not paths["review_request"].is_file():
            time.sleep(0.1)
    request = read_json(paths["review_request"])
    review = {
        "schema_version": "expert-episode-review-1.0",
        "request_id": request["request_id"],
        "run_id": request["run_id"],
        "episode_id": request["episode_id"],
        "scenario_instance_id": request["scenario_instance_id"],
        "review_id": f"USER_CLI_APPROVAL_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{session_id}",
        "reviewer_id": "USER_OPERATOR",
        "outcome": outcome,
        "expert_quality_approved": True,
        "note": ("Operator approved a successful expert demonstration."
                 if outcome == "GOAL" else
                 "Operator approved an intentional collision-terminal expert demonstration."),
    }
    if review["scenario_instance_id"] != scenario["scenario_instance_id"]:
        raise RuntimeError("review request scenario identity mismatch")
    atomic_json(paths["review"], review)
    return int(state["accepted"])


def load_progress(path: Path, target: int) -> dict[str, Any]:
    if path.is_file():
        value = read_json(path)
        if int(value.get("target", -1)) != target:
            raise RuntimeError("progress target differs from requested target")
        return value
    # A deliberate exploration reset removes the previous progress file.
    # Start a fresh, empty expert bank rather than requiring deleted history
    # or accidentally restoring an old accepted count.
    value = {
        "schema_version": "expert-operator-progress-1.0",
        "accepted_total": 0,
        "target": int(target),
        "counted_sessions": [],
    }
    atomic_json(path, value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive one-scene expert collection command")
    parser.add_argument("--scenario-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--materialization-index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--progress", type=Path, default=DEFAULT_PROGRESS)
    parser.add_argument("--source-scenario-prefix", default="",
                        help="limit selection to TRAIN_POOL rows whose source_scenario_id starts with this prefix")
    parser.add_argument("--repeat-approved-scenarios", action="store_true",
                        help="cycle through selected TRAIN_POOL scenes until the transition target is reached")
    parser.add_argument("--repeat-skipped-scenarios", action="store_true",
                        help="allow skipped TRAIN_POOL scenes to be selected again")
    parser.add_argument("--approved-scenes-once", action="store_true",
                        help="visit previously approved TRAIN_POOL scenes once in manifest order, then stop")
    parser.add_argument("--start-scenario-instance-id", default="",
                        help="start the filtered scene queue at this exact instance ID")
    # Expert collection is frozen by the operator at the accepted bank size
    # recorded in operator_progress.json.  A future, explicit extension can
    # still pass --target with a new approved target and update that durable
    # progress contract deliberately.
    parser.add_argument("--target", type=int, default=4575)
    parser.add_argument("--startup-timeout-s", type=float, default=90.0)
    args = parser.parse_args()

    if args.approved_scenes_once and args.repeat_approved_scenarios:
        parser.error("--approved-scenes-once cannot be combined with --repeat-approved-scenarios")

    manifest = args.scenario_manifest.expanduser().resolve()
    index = args.materialization_index.expanduser().resolve()
    artifact_root = args.artifact_root.expanduser().resolve()
    review_root = artifact_root / "reviews"
    progress_path = args.progress.expanduser().resolve()
    skip_log = artifact_root / "operator_skips.jsonl"
    rows = train_pool(manifest)
    if args.source_scenario_prefix:
        rows = [row for row in rows
                if str(row.get("source_scenario_id", "")).startswith(args.source_scenario_prefix)]
        if not rows:
            raise RuntimeError(f"no TRAIN_POOL rows match source scenario prefix {args.source_scenario_prefix!r}")
    skipped = skipped_scenarios(skip_log)
    skipped_for_queue = set() if args.repeat_skipped_scenarios else skipped
    approved = approved_scenarios(review_root)
    if args.approved_scenes_once:
        queue = [row for row in rows if row["scenario_instance_id"] in approved]
    else:
        handled = (skipped_for_queue if args.repeat_approved_scenarios
                   else approved | skipped_for_queue)
        queue = [row for row in rows if row["scenario_instance_id"] not in handled]
    if args.start_scenario_instance_id:
        matches = [index for index, row in enumerate(queue)
                   if row["scenario_instance_id"] == args.start_scenario_instance_id]
        if not matches:
            raise RuntimeError(
                f"requested starting scenario is not available in the selected TRAIN_POOL: "
                f"{args.start_scenario_instance_id}"
            )
        offset = matches[0]
        if args.approved_scenes_once:
            # A one-pass visit may be resumed after a failed startup.  Continue
            # from the requested row to the end without revisiting rows already
            # completed earlier in that pass.
            queue = queue[offset:]
        else:
            queue = queue[offset:] + queue[:offset]
    progress = load_progress(progress_path, args.target)
    remaining_quota = args.target - int(progress["accepted_total"])
    if remaining_quota <= 0:
        print(f"Expert quota already reached: {progress['accepted_total']} / {progress['target']}")
        return
    if not queue:
        print("No new certified TRAIN_POOL scenario remains in this manifest.")
        print(f"Accepted expert total: {progress['accepted_total']} / {progress['target']}")
        return

    while queue:
        remaining_quota = args.target - int(progress["accepted_total"])
        if remaining_quota <= 0:
            print(f"Expert quota reached: {progress['accepted_total']} / {progress['target']}")
            return
        row = queue[0]
        session_id = next_session_id(artifact_root)
        paths = paths_for(artifact_root, review_root, session_id)
        paths["cancel"].parent.mkdir(parents=True, exist_ok=True)
        paths["log"].parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, str(ROOT / "scripts/expert_collection_host.py"),
            "--scenario-manifest", str(manifest),
            "--materialization-index", str(index),
            "--artifact-root", str(artifact_root),
            "--review-root", str(review_root),
            "--session-id", session_id,
            "--target", str(remaining_quota),
            "--scenario-instance-id", str(row["scenario_instance_id"]),
            "--max-episodes", "1",
            "--startup-timeout-s", str(args.startup_timeout_s),
            "--review-timeout-s", "86400",
            "--cancel-path", str(paths["cancel"]),
        ]
        with paths["log"].open("w", encoding="utf-8") as log_handle:
            process = subprocess.Popen(command, stdout=log_handle, stderr=subprocess.STDOUT, text=True)
            try:
                wait_ready(process, paths["readiness"], args.startup_timeout_s + 10.0, paths["log"])
                print(f"\nREADY: {row.get('source_scenario_id')} / {row['scenario_instance_id']}")
                print("Drive in Gazebo. Commands: status | done | skip | quit")
                while True:
                    command_text = input("expert> ").strip().lower()
                    if command_text in {"status", "s"}:
                        show_status(row=row, paths=paths, progress=progress,
                                    remaining_after_current=len(queue) - 1)
                    elif command_text in {"done", "d"}:
                        try:
                            accepted = approve(paths, row, session_id)
                        except RuntimeError as exc:
                            print(str(exc))
                            show_status(row=row, paths=paths, progress=progress,
                                        remaining_after_current=len(queue) - 1)
                            continue
                        code = wait_exit(process, 30.0)
                        if code != 0:
                            raise RuntimeError(f"host failed while admitting review ({code}); see {paths['log']}")
                        admitted = min(accepted, remaining_quota)
                        progress["accepted_total"] = int(progress["accepted_total"]) + admitted
                        progress.setdefault("counted_sessions", []).append({
                            "session_id": session_id,
                            "request_id": str(paths["request_id"]),
                            "scenario_instance_id": row["scenario_instance_id"],
                            "accepted_transitions": admitted,
                            "recorder_eligible_transitions": accepted,
                        })
                        atomic_json(progress_path, progress)
                        print(f"APPROVED: {admitted} transitions admitted"
                              f" ({accepted} recorder-eligible); total "
                              f"{progress['accepted_total']} / {progress['target']}")
                        state = evidence(paths)
                        if state["collision_reached"]:
                            collision = collision_transition_evidence(paths)
                            if collision["recorded"]:
                                print(f"Collision transition reward component: {collision['collision_reward_component']}")
                            else:
                                print("Collision occurred outside a recorded expert action; no collision reward transition was created.")
                        if args.repeat_approved_scenarios and progress["accepted_total"] < progress["target"]:
                            queue.append(queue.pop(0))
                            print(f"Next scene: {queue[0].get('source_scenario_id')} / "
                                  f"{queue[0]['scenario_instance_id']}")
                            break
                        if args.approved_scenes_once:
                            queue.pop(0)
                            if queue:
                                print(f"Next scene: {queue[0].get('source_scenario_id')} / "
                                      f"{queue[0]['scenario_instance_id']}")
                                break
                            print("One-pass approved-scene visit complete. Waiting for your next instruction.")
                            return
                        print(f"New scenario available: {'YES' if len(queue) > 1 else 'NO'}")
                        return
                    elif command_text in {"skip", "k"}:
                        atomic_json(paths["cancel"], {
                            "schema_version": "expert-operator-cancel-1.0",
                            "reason": "OPERATOR_SKIP",
                            "scenario_instance_id": row["scenario_instance_id"],
                            "session_id": session_id,
                        })
                        wait_exit(process, 30.0)
                        append_jsonl(skip_log, {
                            "schema_version": "expert-operator-skip-1.0",
                            "scenario_instance_id": row["scenario_instance_id"],
                            "source_scenario_id": row.get("source_scenario_id"),
                            "session_id": session_id,
                            "recorded_transitions_discarded": evidence(paths)["recorded"],
                        })
                        queue.pop(0)
                        print("SKIPPED: active Gazebo session closed; its rows were not approved.")
                        if args.approved_scenes_once and not queue:
                            print("One-pass approved-scene visit complete. Waiting for your next instruction.")
                            return
                        print(f"New scenario available: {'YES' if queue else 'NO'}")
                        break
                    elif command_text in {"quit", "q", "exit"}:
                        atomic_json(paths["cancel"], {
                            "schema_version": "expert-operator-cancel-1.0",
                            "reason": "OPERATOR_QUIT",
                            "scenario_instance_id": row["scenario_instance_id"],
                            "session_id": session_id,
                        })
                        wait_exit(process, 30.0)
                        print("Stopped. The active attempt was not approved or counted.")
                        return
                    else:
                        print("Use: status | done | skip | quit")
            except (EOFError, KeyboardInterrupt):
                atomic_json(paths["cancel"], {
                    "schema_version": "expert-operator-cancel-1.0",
                    "reason": "OPERATOR_INTERRUPT",
                    "scenario_instance_id": row["scenario_instance_id"],
                    "session_id": session_id,
                })
                wait_exit(process, 30.0)
                print("\nStopped. The active attempt was not approved or counted.")
                return
            except BaseException:
                if process.poll() is None:
                    atomic_json(paths["cancel"], {
                        "schema_version": "expert-operator-cancel-1.0",
                        "reason": "OPERATOR_SHELL_ERROR",
                        "scenario_instance_id": row["scenario_instance_id"],
                        "session_id": session_id,
                    })
                    wait_exit(process, 30.0)
                raise


if __name__ == "__main__":
    main()
