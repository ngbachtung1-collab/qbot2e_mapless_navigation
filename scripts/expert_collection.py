#!/usr/bin/env python3
"""Interactive operator shell for one-at-a-time reviewed expert collection.

The operator delegates recording and admission to the shared host mode.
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
from core import project_root
import re
import subprocess
import signal
from core.scenario_manager import CatalogAdapter, ScenarioHandler, ScenarioHandlerError
import sys
import time
from typing import Any


ROOT = project_root(__file__)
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


def operator_main() -> None:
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
            sys.executable, str(ROOT / "scripts/expert_collection.py"), "--host",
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




class ExpertCollectionHostError(RuntimeError):
    pass


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExpertCollectionHostError(f"INVALID_JSON:{path}") from exc
    if not isinstance(value, dict):
        raise ExpertCollectionHostError(f"JSON_OBJECT_REQUIRED:{path}")
    return value


class SubprocessExpertSceneBackend:
    """ScenarioHandler backend that starts and verifies one child session."""

    def __init__(
        self, *, manifest_path: Path, materialization_index_path: Path,
        artifact_root: Path, review_root: Path, startup_timeout_s: float,
        completion_timeout_s: float, gui: bool, cancel_path: Path | None = None,
        purpose: str = "EXPERT", shadow_actor_checkpoint: Path | None = None,
        exploration_seed: int = 20261023,
    ) -> None:
        self.manifest_path = manifest_path.expanduser().resolve()
        self.index_path = materialization_index_path.expanduser().resolve()
        self.artifact_root = artifact_root.expanduser().resolve()
        self.review_root = review_root.expanduser().resolve()
        self.startup_timeout_s = startup_timeout_s
        self.completion_timeout_s = completion_timeout_s
        self.gui = gui
        self.cancel_path = None if cancel_path is None else cancel_path.expanduser().resolve()
        if purpose not in {"EXPERT", "FREE_EXPLORE"}:
            raise ValueError("purpose must be EXPERT or FREE_EXPLORE")
        self.purpose = purpose
        self.shadow_actor_checkpoint = (None if shadow_actor_checkpoint is None else
                                        shadow_actor_checkpoint.expanduser().resolve())
        self.exploration_seed = int(exploration_seed)
        index = _read_json(self.index_path)
        self._index = {str(row["scenario_instance_id"]): row for row in index.get("entries", [])}
        self._process: subprocess.Popen[str] | None = None
        self._log_handle: Any | None = None
        self._paths: dict[str, Path] = {}

    def _paths_for(self, request_id: str) -> dict[str, Path]:
        folder = "expert_sessions" if self.purpose == "EXPERT" else "autonomous_sessions"
        root = self.artifact_root / folder / request_id
        return {
            "root": root,
            "readiness": root / "readiness.json",
            "completion": root / "completion.json",
            "review_request": self.review_root / f"{request_id}.review-request.json",
            "review": self.review_root / f"{request_id}.review.json",
            "ledger": root / "collection" / "level_b.jsonl",
            "log": root / "session.log",
        }

    def _world_path(self, record: dict[str, Any]) -> Path:
        entry = self._index.get(str(record.get("scenario_instance_id", "")))
        if entry is None:
            raise ScenarioHandlerError("MATERIALIZATION_INDEX_ENTRY_MISSING")
        if entry.get("status") != "GAZEBO_CERTIFIED":
            raise ScenarioHandlerError("MATERIALIZATION_NOT_GAZEBO_CERTIFIED")
        if entry.get("configuration_hash") != record.get("configuration_hash"):
            raise ScenarioHandlerError("MATERIALIZATION_CONFIGURATION_HASH_MISMATCH")
        manifest_text = entry.get("manifest_path")
        if not isinstance(manifest_text, str) or not manifest_text:
            raise ScenarioHandlerError("MATERIALIZATION_MANIFEST_PATH_MISSING")
        world = Path(manifest_text).expanduser().resolve().parent / "world.sdf"
        if not world.is_file():
            raise ScenarioHandlerError("MATERIALIZED_WORLD_MISSING")
        if "gz::sim::systems::Contact" not in world.read_text(encoding="utf-8"):
            raise ScenarioHandlerError("CONTACT_SYSTEM_MISSING")
        return world

    def prepare(self, record: dict[str, Any], reset_generation: int,
                clock_epoch_id: str, request: Any) -> dict[str, Any]:
        if self._process is not None:
            raise ScenarioHandlerError("PREVIOUS_EXPERT_SESSION_NOT_TORN_DOWN")
        paths = self._paths_for(str(request.request_id))
        for path in (paths["readiness"], paths["completion"], paths["review_request"]):
            if path.exists():
                raise ScenarioHandlerError(f"SESSION_ARTIFACT_ALREADY_EXISTS:{path}")
        world = self._world_path(record)
        try:
            request_ordinal = int(str(request.request_id).rsplit(":", 1)[1])
        except (IndexError, ValueError) as exc:
            raise ScenarioHandlerError("REQUEST_ORDINAL_INVALID") from exc
        if request_ordinal < 1:
            raise ScenarioHandlerError("REQUEST_ORDINAL_INVALID")
        durable_run_id = f"{self.purpose}:{request.request_id}:{request_ordinal}"
        launch_file = ("lab_qbot2e_expert_session.launch.py" if self.purpose == "EXPERT"
                       else "lab_qbot2e_autonomous_session.launch.py")
        enable_arg = ("expert_session_enabled:=true" if self.purpose == "EXPERT"
                      else "autonomous_session_enabled:=true")
        command = [
            "ros2", "launch", "qbot2e_sim", launch_file,
            enable_arg, f"world:={world}",
            f"scenario_manifest:={self.manifest_path}", f"materialization_index:={self.index_path}",
            f"scenario_instance_id:={record['scenario_instance_id']}",
            f"request_id:={request.request_id}", f"output_path:={paths['readiness']}",
            f"run_id:={durable_run_id}",
            f"artifact_root:={paths['root']}", f"completion_receipt_path:={paths['completion']}",
            f"reset_generation:={reset_generation}", f"clock_epoch_id:={clock_epoch_id}",
            f"setup_timeout_s:={self.startup_timeout_s}",
            f"gui:={'true' if self.gui else 'false'}",
        ]
        if record.get("dynamic_motion") is not None:
            if self.purpose != "EXPERT" or not isinstance(record["dynamic_motion"], dict):
                raise ScenarioHandlerError("DYNAMIC_SCENE_REQUIRES_EXPERT_MOTION_CONTRACT")
            command.append("dynamic_scene_enabled:=true")
        if self.purpose == "FREE_EXPLORE" and self.gui:
            # Make a GUI scene observable before autonomous motion begins.
            # This changes launch timing only; readiness and admission remain
            # owned by the existing Scenario/Episode/recorder chain.
            command.append("controller_start_delay_s:=15.0")
        if self.purpose == "FREE_EXPLORE":
            if self.shadow_actor_checkpoint is not None:
                if not self.shadow_actor_checkpoint.is_file():
                    raise ScenarioHandlerError("AUTONOMOUS_SHADOW_ACTOR_CHECKPOINT_NOT_FOUND")
                command.append(f"shadow_actor_checkpoint:={self.shadow_actor_checkpoint}")
            command.extend([
                # Reset generation is process-local and returns to one after
                # host resume.  The durable request ordinal never repeats.
                f"exploration_seed:={self.exploration_seed + request_ordinal - 1}",
            ])
        paths["root"].mkdir(parents=True, exist_ok=False)
        self._log_handle = paths["log"].open("w", encoding="utf-8")
        self._process = subprocess.Popen(
            command, text=True, start_new_session=True,
            stdout=self._log_handle, stderr=subprocess.STDOUT)
        self._paths = paths
        try:
            deadline = time.monotonic() + self.startup_timeout_s
            while time.monotonic() < deadline:
                self._raise_if_cancelled()
                if self._process.poll() is not None:
                    raise ScenarioHandlerError(
                        f"EXPERT_SESSION_EXITED_BEFORE_READY:{self._process.returncode}")
                if paths["readiness"].is_file():
                    value = _read_json(paths["readiness"])
                    expected_status = ("READY_FOR_COMMAND_PASSIVE_EXPERT_SESSION"
                        if self.purpose == "EXPERT" else
                        "READY_FOR_COMMAND_PASSIVE_FREE_EXPLORE_SESSION")
                    if value.get("status") != expected_status:
                        raise ScenarioHandlerError(f"EXPERT_SESSION_NOT_READY:{value.get('status')}")
                    ready = value.get("scenario_ready_evidence")
                    if not isinstance(ready, dict):
                        raise ScenarioHandlerError("READY_EVIDENCE_MISSING")
                    if (ready.get("scenario_instance_id") != record["scenario_instance_id"]
                            or ready.get("configuration_hash") != record["configuration_hash"]
                            or ready.get("request_id") != request.request_id):
                        raise ScenarioHandlerError("READY_EVIDENCE_IDENTITY_MISMATCH")
                    # ScenarioHandler owns the final token construction and fills
                    # this reset generation/epoch; measured fields come only from
                    # the child readiness proof.
                    return dict(ready)
                time.sleep(0.1)
            raise ScenarioHandlerError("EXPERT_SESSION_READINESS_TIMEOUT")
        except BaseException:
            # Preparation occurs before CollectionSessionRuntime receives an
            # ActiveCollectionEpisode, so its normal finally block cannot own
            # this child yet. Never leave a partial ROS/Gazebo group behind.
            self._terminate_process_group()
            raise

    def wait_terminal_receipt(self, active: ActiveCollectionEpisode) -> dict[str, Any]:
        self._require_active(active)
        path = self._paths["completion"]
        deadline = time.monotonic() + self.completion_timeout_s
        while time.monotonic() < deadline:
            self._raise_if_cancelled()
            if path.is_file():
                receipt = _read_json(path)
                if receipt.get("terminal_evidence") == "DATA_INTEGRITY_FAILURE":
                    raise ExpertCollectionHostError("EPISODE_DATA_INTEGRITY_FAILURE:" + str(receipt.get("failure_reason", "UNKNOWN")))
                return receipt
            if self._process is None or self._process.poll() is not None:
                raise ExpertCollectionHostError("EXPERT_SESSION_EXITED_BEFORE_TERMINAL_RECEIPT")
            time.sleep(0.2)
        raise ExpertCollectionHostError("EXPERT_SESSION_TERMINAL_RECEIPT_TIMEOUT")

    def read_review(self, active: ActiveCollectionEpisode) -> EpisodeReview:
        from core.episode_manager import EpisodeReview
        self._require_active(active)
        ready = active.coordinator.episode_handler.ready
        assert ready is not None
        receipt = _read_json(self._paths["completion"])
        if self.purpose == "FREE_EXPLORE":
            outcome = str(receipt.get("terminal_reason", ""))
            if outcome not in {"GOAL", "COLLISION", "TIMEOUT", "OTHER"}:
                raise ExpertCollectionHostError("AUTONOMOUS_TERMINAL_OUTCOME_REQUIRED")
            return EpisodeReview(
                review_id=f"AUTOMATED_SOURCE_VALIDATION:{active.request.request_id}",
                reviewer_id="AUTONOMOUS_COLLECTION_HOST",
                outcome=outcome,
                expert_quality_approved=False,
                note="Autonomous episodes require source integrity, not expert quality approval.")
        _atomic_json(self._paths["review_request"], {
            "schema_version": "expert-episode-review-request-1.0",
            "request_id": active.request.request_id, "run_id": active.run_id,
            "episode_id": ready.reset_generation,
            "scenario_instance_id": ready.scenario_instance_id,
            "terminal_receipt": receipt,
            "required_review_path": str(self._paths["review"]),
        })
        deadline = time.monotonic() + self.completion_timeout_s
        while time.monotonic() < deadline:
            self._raise_if_cancelled()
            if self._paths["review"].is_file():
                value = _read_json(self._paths["review"])
                identity = (value.get("request_id"), value.get("run_id"), value.get("episode_id"),
                            value.get("scenario_instance_id"))
                expected = (active.request.request_id, active.run_id, ready.reset_generation,
                            ready.scenario_instance_id)
                if identity != expected:
                    raise ExpertCollectionHostError("REVIEW_IDENTITY_MISMATCH")
                return EpisodeReview(
                    review_id=str(value.get("review_id", "")),
                    reviewer_id=str(value.get("reviewer_id", "")),
                    outcome=str(value.get("outcome", "")),
                    expert_quality_approved=value.get("expert_quality_approved") is True,
                    note=str(value.get("note", "")),
                )
            time.sleep(0.2)
        raise ExpertCollectionHostError("EPISODE_REVIEW_TIMEOUT")

    def read_level_b_candidates(self, active: ActiveCollectionEpisode) -> list[dict[str, Any]]:
        self._require_active(active)
        path = self._paths["ledger"]
        if not path.is_file():
            return []
        ready = active.coordinator.episode_handler.ready
        assert ready is not None
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        return [row for row in rows if row.get("run_id") == active.run_id
                and row.get("episode_id") == ready.reset_generation
                and row.get("scenario_instance_id") == ready.scenario_instance_id]

    def teardown(self, active: ActiveCollectionEpisode) -> None:
        self._require_active(active)
        self._terminate_process_group()

    def _terminate_process_group(self) -> None:
        process, self._process = self._process, None
        log_handle, self._log_handle = self._log_handle, None
        self._paths = {}
        if process is None:
            if log_handle is not None:
                log_handle.close()
            return
        # A failed ``ros2 launch`` parent can exit while Gazebo and its ROS
        # children in the dedicated process group continue to run.  The
        # group, rather than the direct parent, defines the collection
        # session's ownership boundary, so it must be signalled even when the
        # parent has already exited.
        try:
            os.killpg(process.pid, signal.SIGINT)
        except ProcessLookupError:
            if log_handle is not None:
                log_handle.close()
            return
        try:
            process.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            # `ros2 launch` may have exited while descendant Gazebo/ROS
            # processes are still alive.  Killing only the direct launcher
            # leaves them publishing retained lifecycle data into the next
            # collection attempt.  The child was deliberately started in a
            # new process group, so escalate the whole group.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                if log_handle is not None:
                    log_handle.close()
                return
            process.wait(timeout=5.0)
        finally:
            if log_handle is not None:
                log_handle.close()

    def _require_active(self, active: ActiveCollectionEpisode) -> None:
        if not self._paths or self._paths.get("root") is None:
            raise ExpertCollectionHostError("NO_ACTIVE_CHILD_SESSION")
        if active.request.request_id != self._paths["root"].name:
            raise ExpertCollectionHostError("ACTIVE_CHILD_REQUEST_MISMATCH")

    def _raise_if_cancelled(self) -> None:
        if self.cancel_path is not None and self.cancel_path.is_file():
            raise ExpertCollectionHostError("OPERATOR_SKIP_REQUESTED")


def host_main() -> None:
    from core.episode_manager import CollectionSessionManager
    from core.episode_manager import CollectionSessionRuntime
    from core.episode_manager import EpisodeHandler
    parser = argparse.ArgumentParser(description="Run a bounded serial expert collection host.")
    parser.add_argument("--scenario-manifest", required=True)
    parser.add_argument("--materialization-index", required=True)
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--review-root", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--target", type=int, default=5000)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--selector-config-id")
    selection.add_argument("--scenario-instance-id",
                           help="Explicit certified TRAIN_POOL scene for a bounded operator session.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Used only by seeded selection; recorded for a bounded exact-ID session.")
    parser.add_argument("--max-episodes", type=int, default=1,
                        help="Bounded by default; never starts quota-scale collection implicitly.")
    parser.add_argument("--startup-timeout-s", type=float, default=60.0)
    parser.add_argument("--review-timeout-s", type=float, default=3600.0)
    parser.add_argument("--cancel-path",
                        help="Optional operator-owned file whose presence aborts and tears down this session.")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if args.target <= 0 or args.max_episodes <= 0 or args.startup_timeout_s <= 0 or args.review_timeout_s <= 0:
        raise SystemExit("target, max-episodes, and timeouts must be positive")
    backend = SubprocessExpertSceneBackend(
        manifest_path=Path(args.scenario_manifest), materialization_index_path=Path(args.materialization_index),
        artifact_root=Path(args.artifact_root), review_root=Path(args.review_root),
        startup_timeout_s=args.startup_timeout_s, completion_timeout_s=args.review_timeout_s,
        gui=not args.headless,
        cancel_path=None if not args.cancel_path else Path(args.cancel_path),
    )
    catalog = CatalogAdapter(Path(args.scenario_manifest))
    manager = CollectionSessionManager(
        scenario_handler=ScenarioHandler(catalog, backend),
        episode_handler_factory=lambda: EpisodeHandler(Path(args.artifact_root) / "handler_artifacts"),
        purpose="EXPERT", session_id=args.session_id, target=args.target,
        artifact_root=Path(args.artifact_root),
    )
    runtime = CollectionSessionRuntime(
        manager=manager, launch=lambda active: None,
        wait_terminal_receipt=backend.wait_terminal_receipt, read_review=backend.read_review,
        read_level_b_candidates=backend.read_level_b_candidates, teardown=backend.teardown,
    )
    for _ in range(args.max_episodes):
        if manager.frozen or manager.accepted_count >= manager.target:
            break
        try:
            result = runtime.run_one(
                selector_config_id=args.selector_config_id,
                reset_seed=(args.seed + manager.next_episode_ordinal - 1)
                if args.selector_config_id else None,
                scenario_instance_id=args.scenario_instance_id,
            )
        except ScenarioHandlerError as exc:
            print(json.dumps({"status": manager.status(), "setup_failure": str(exc)},
                             sort_keys=True), flush=True)
            continue
        print(json.dumps({"status": manager.status(), "audit": result.audit}, sort_keys=True))
    if manager.accepted_count == manager.target and not manager.frozen:
        print(json.dumps({"frozen": manager.freeze()}, sort_keys=True))


if __name__ == "__main__":
    if Path(sys.argv[0]).name == "expert_collection_host.py":
        host_main()
    elif sys.argv[1:2] == ["--host"]:
        del sys.argv[1]
        host_main()
    else:
        operator_main()
