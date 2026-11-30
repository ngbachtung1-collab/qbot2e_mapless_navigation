#!/usr/bin/env python3
"""Operate the visually reviewed training pool, without recording or training."""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from certify_staged_catalog import certify_staged_catalog
from geometry_classifier import box_corners, obstacle_boxes
from geometry_feasibility import geometric_path_check, static_preflight
from scenario_materializer import materialize_catalog, materialize_candidate

ROOT = Path(__file__).resolve().parents[2]
POOL = ROOT / "dataset/scenario_design/reviewed_training_pool_20261105"
GENERATED = POOL / "generated"
CANDIDATE = POOL / "candidate_manifest.jsonl"
MANIFEST = POOL / "scenario_manifest.jsonl"
CATALOG = POOL / "materialization_catalog.jsonl"
LEDGER = POOL / "candidate_revisions.jsonl"
STATUS = POOL / "pool_status.json"
STATE = POOL / "preview_operator_state.json"
SOURCE = ROOT / "dataset/scenario_design/scenario_candidates.jsonl"
BASE_WORLD = ROOT / "worlds/lab_training.sdf"
GUI_CONFIG = ROOT / "install/qbot2e_sim/share/qbot2e_sim/gui/teleop_recording.config"
UNIT_M = 0.25
HALF_EXTENT = 2.5
ROBOT_RADIUS = 0.175
CLEARANCE = 0.2


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json(path: Path, value: object) -> None:
    write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_rows(path: Path, values: list[dict]) -> None:
    write_text(path, "".join(json.dumps(value, sort_keys=True) + "\n" for value in values))


def append_once(path: Path, value: dict, keys: tuple[str, ...]) -> None:
    existing = rows(path)
    if not any(all(item.get(key) == value.get(key) for key in keys) for item in existing):
        existing.append(value)
        write_rows(path, existing)


def source_name(record: dict) -> str:
    return str(record["source_scenario_id"]).split("__", 1)[0]


def current() -> dict:
    candidates = rows(CANDIDATE)
    if len(candidates) != 1:
        raise RuntimeError("There is no single pending layout. Run status to inspect the pool.")
    return candidates[0]


def assess(record: dict) -> dict:
    preflight = static_preflight(record, HALF_EXTENT, ROBOT_RADIUS, CLEARANCE)
    paths = [geometric_path_check(record, HALF_EXTENT, ROBOT_RADIUS, resolution, CLEARANCE)
             for resolution in (0.10, 0.05)]
    wall = {point: {axis: HALF_EXTENT - abs(float(record[point][axis])) - ROBOT_RADIUS
                    for axis in ("x", "y")} for point in ("start", "goal")}
    exact_wall_ok = all(distance >= CLEARANCE for point in wall.values() for distance in point.values())
    passed = (preflight["status"] == "STATIC_PREFLIGHT_PASS" and exact_wall_ok
              and all(item["GEOMETRIC_PATH_EXISTS"] for item in paths))
    return {"schema_version": "reviewed-layout-geometric-review-1.0",
            "scenario_instance_id": record["scenario_instance_id"],
            "configuration_hash": record["configuration_hash"],
            "start": record["start"], "goal": record["goal"],
            "static_preflight": preflight, "geometric_paths": paths,
            "exact_endpoint_wall_clearance_after_robot_radius_m": wall,
            "exact_endpoint_wall_clearance_pass": exact_wall_ok,
            "status": "PASS_SYNTHETIC" if passed else "FAIL_SYNTHETIC",
            "gazebo_certified": False}


def describe_assessment(evidence: dict) -> None:
    if evidence["status"] == "PASS_SYNTHETIC":
        print("Clearance and route checks passed.")
        return
    print("Clearance or route check failed:")
    for issue in evidence["static_preflight"]["issues"]:
        print(f"  {issue['kind']}: {issue['object_id']}")
    if not evidence["exact_endpoint_wall_clearance_pass"]:
        print("  Start or goal is too close to a wall for the configured clearance.")
    for path in evidence["geometric_paths"]:
        if not path["GEOMETRIC_PATH_EXISTS"]:
            print(f"  Route at {path['resolution_m']} m: {path['reason']}")


def save_evidence(record: dict, evidence: dict) -> None:
    write_json(GENERATED / record["scenario_instance_id"] / "geometric_review.json", evidence)


def make_identity(record: dict) -> None:
    identity = record["identity_contract"]
    for field in ("start", "goal", "obstacles"):
        identity[field] = copy.deepcopy(record[field])
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode()).hexdigest()
    record["configuration_hash"] = digest
    record["scenario_instance_id"] = "CAND_" + digest[:16]


def materialize(record: dict) -> None:
    # Build the immutable asset before switching the pending catalog to it.
    materialize_candidate(record, BASE_WORLD, GENERATED)
    approved = rows(MANIFEST)
    write_rows(CANDIDATE, [record])
    write_rows(CATALOG, approved + [record])
    materialize_catalog(CATALOG, BASE_WORLD, GENERATED)


def update_status(pending: bool) -> None:
    status = json.loads(STATUS.read_text(encoding="utf-8"))
    approved = rows(MANIFEST)
    skipped = {item["source_scenario_id"] for item in rows(LEDGER)
               if item.get("status") == "SKIPPED_BY_USER"}
    status.update({"candidate_count": len(approved) + int(pending),
                   "training_ready_count": len(approved), "pending_review_count": int(pending),
                   "skipped_layout_count": len(skipped),
                   "status": (f"ACTIVE_REVIEW_WITH_{len(approved)}_TRAIN_READY_SCENES"
                              if pending else "SOURCE_LAYOUT_REVIEW_FINISHED")})
    write_json(STATUS, status)


def decided_sources() -> set[str]:
    decided = {source_name(record) for record in rows(MANIFEST)}
    decided.update(item["source_scenario_id"] for item in rows(LEDGER)
                   if item.get("status") == "SKIPPED_BY_USER")
    return decided


def stage_next() -> dict | None:
    decided = decided_sources()
    source = next((item for item in rows(SOURCE)
                   if re.fullmatch(r"S\d{3}", str(item.get("source_scenario_id", "")))
                   and item["source_scenario_id"] not in decided), None)
    if source is None:
        write_rows(CANDIDATE, [])
        write_rows(CATALOG, rows(MANIFEST))
        materialize_catalog(CATALOG, BASE_WORLD, GENERATED)
        update_status(False)
        print("No unreviewed source layout remains.")
        return None
    record = copy.deepcopy(source)
    base = source_name(record)
    parent_id, parent_hash = record["scenario_instance_id"], record["configuration_hash"]
    record.update({"source_scenario_id": base + "__REVIEW_001", "partition": "TRAIN_POOL",
                   "partition_reason": "USER_SELECTED_SEPARATE_TRAINING_POOL",
                   "approval_state": "REQUIRES_APPROVAL", "reviewer_status": "REQUIRES_REVIEW",
                   "reviewer_decision_id": None, "live_feasibility_status": "NOT_EVALUATED",
                   "live_feasibility_evidence_id": None, "feasibility_status": "NOT_EVALUATED",
                   "feasibility": {"evidence": None, "method": "NONE", "status": "NOT_EVALUATED"},
                   "placement_adjustment": {"review_action": "SOURCE_LAYOUT_UNMODIFIED"},
                   "review_proposal": f"Source {base} layout staged unchanged for visual review.",
                   "review_revision": 1})
    record["identity_contract"] = {"schema_version": "reviewed-start-goal-obstacle-1.0",
        "parent_scenario_instance_id": parent_id, "parent_configuration_hash": parent_hash,
        "partition": "TRAIN_POOL", "start": copy.deepcopy(record["start"]),
        "goal": copy.deepcopy(record["goal"]), "obstacles": copy.deepcopy(record["obstacles"])}
    make_identity(record)
    evidence = assess(record)
    materialize(record)
    save_evidence(record, evidence)
    append_once(LEDGER, {"candidate_scenario_id": record["scenario_instance_id"],
                "parent_scenario_instance_id": parent_id, "revision": 1,
                "source_scenario_id": base, "status": "QUEUED_FOR_VISUAL_REVIEW"},
                ("candidate_scenario_id", "status"))
    update_status(True)
    print(f"Next layout: {base} ({record['scenario_instance_id']}).")
    describe_assessment(evidence)
    return record


def process_groups(partition: str) -> set[int]:
    groups: set[int] = set()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            env = (proc / "environ").read_bytes().split(b"\0")
            if ("GZ_PARTITION=" + partition).encode() not in env:
                continue
            command = (proc / "cmdline").read_bytes().replace(b"\0", b" ")
            if b"gz" not in command and b"ruby" not in command:
                continue
            groups.add(os.getpgid(int(proc.name)))
        except (OSError, ProcessLookupError, PermissionError):
            continue
    return groups


def stop_preview() -> None:
    if not STATE.exists():
        return
    state = json.loads(STATE.read_text(encoding="utf-8"))
    partition, group = state["partition"], int(state["process_group"])
    if group in process_groups(partition):
        os.killpg(group, signal.SIGINT)
        deadline = time.monotonic() + 12
        while group in process_groups(partition) and time.monotonic() < deadline:
            time.sleep(0.2)
        if group in process_groups(partition):
            os.killpg(group, signal.SIGTERM)
            time.sleep(1)
        if group in process_groups(partition):
            raise RuntimeError("The previous preview is still running; close it before continuing.")
    STATE.unlink(missing_ok=True)


def external_review_processes() -> list[int]:
    found = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            command = (proc / "cmdline").read_bytes().replace(b"\0", b" ")
            env = (proc / "environ").read_bytes().split(b"\0")
            if (any(item.startswith(b"GZ_PARTITION=qbot_layout_review") for item in env)
                    and (b"gz" in command or b"ruby" in command)):
                found.append(int(proc.name))
        except (OSError, ProcessLookupError, PermissionError):
            continue
    return found


def preview(record: dict) -> None:
    stop_preview()
    others = external_review_processes()
    if others:
        raise RuntimeError(f"Another layout preview is running (PIDs {others}). Close it first.")
    world = GENERATED / record["scenario_instance_id"] / "world.sdf"
    if not world.is_file():
        raise RuntimeError(f"Missing generated world: {world}")
    logs = POOL / "operator_logs"
    logs.mkdir(exist_ok=True)
    log = logs / f"preview_{record['scenario_instance_id']}.log"
    partition = f"qbot_layout_review_operator_{os.getpid()}_{time.time_ns()}"
    env = os.environ.copy()
    env["GZ_PARTITION"] = partition
    env["GZ_SIM_RESOURCE_PATH"] = str(ROOT / "models") + ":" + env.get("GZ_SIM_RESOURCE_PATH", "")
    with log.open("a", encoding="utf-8") as stream:
        process = subprocess.Popen(["gz", "sim", "-r", "-v", "3", "--gui-config", str(GUI_CONFIG),
                                    str(world)], cwd=ROOT, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    write_json(STATE, {"scenario_instance_id": record["scenario_instance_id"],
                       "partition": partition, "process_group": process.pid, "log": str(log)})
    time.sleep(2)
    if process.poll() is not None:
        STATE.unlink(missing_ok=True)
        raise RuntimeError(f"Gazebo preview exited during startup; see {log}")
    print(f"Opened {source_name(record)} in Gazebo. Preview log: {log}")


def ensure_preview(record: dict) -> None:
    if STATE.exists():
        state = json.loads(STATE.read_text(encoding="utf-8"))
        if (state.get("scenario_instance_id") == record["scenario_instance_id"]
                and int(state["process_group"]) in process_groups(state["partition"])):
            print(f"{source_name(record)} is already open in Gazebo.")
            return
    preview(record)


def list_obstacles(record: dict) -> None:
    obstacles = record.get("obstacles", [])
    if not obstacles:
        print("No obstacles in this layout.")
        return
    start = record["start"]
    print("Obstacles (approximate positions relative to the robot start, in the default view):")
    for obstacle in obstacles:
        corners = [point for box in obstacle_boxes(obstacle, 0.0)
                   for point in box_corners(box["x"], box["y"], box["length"], box["width"], box["yaw"])]
        centre_x = (min(point[0] for point in corners) + max(point[0] for point in corners)) / 2
        centre_y = (min(point[1] for point in corners) + max(point[1] for point in corners)) / 2
        dx, dy = centre_x - float(start["x"]), centre_y - float(start["y"])
        vertical = (f"{abs(dx) / UNIT_M:.1f} units {'above' if dx > 0 else 'below'}"
                    if abs(dx) >= UNIT_M / 2 else "roughly level vertically")
        horizontal = (f"{abs(dy) / UNIT_M:.1f} units {'left' if dy > 0 else 'right'}"
                      if abs(dy) >= UNIT_M / 2 else "roughly level horizontally")
        shape = {"RECTANGLE": "box", "COMPOUND_L": "L-shaped"}.get(
            obstacle.get("shape"), str(obstacle.get("shape", "obstacle")).lower())
        print(f"  {obstacle['object_id']}: {shape}; {vertical}, {horizontal}; "
              f"centre x={centre_x:.2f}, y={centre_y:.2f} m")


def status() -> None:
    approved = rows(MANIFEST)
    skipped = sorted(item["source_scenario_id"] for item in rows(LEDGER)
                     if item.get("status") == "SKIPPED_BY_USER")
    pending = rows(CANDIDATE)
    print(f"Training-ready layouts: {len(approved)}; skipped: {len(set(skipped))}.")
    if pending:
        record = pending[0]
        print(f"Current layout: {source_name(record)} ({record['scenario_instance_id']}).")
        print(f"Robot start: {record['start']}; goal: {record['goal']}.")
        list_obstacles(record)
        describe_assessment(assess(record))
    else:
        print("No pending layout.")
    if STATE.exists():
        state = json.loads(STATE.read_text(encoding="utf-8"))
        running = int(state["process_group"]) in process_groups(state["partition"])
        print("Managed preview: " + ("running" if running else "stopped"))


def promote(record: dict) -> None:
    evidence = assess(record)
    if evidence["status"] != "PASS_SYNTHETIC":
        describe_assessment(evidence)
        raise RuntimeError("Adjust the layout before approval.")
    stop_preview()
    others = external_review_processes()
    if others:
        raise RuntimeError(f"Another layout preview is running (PIDs {others}). Close it first.")
    print(f"Certifying {source_name(record)} in isolated Gazebo...", flush=True)
    result = certify_staged_catalog(GENERATED, ROOT / "models", max_scenes=1,
                                     partition_prefix="qbot_review_operator_cert")
    index = json.loads((GENERATED / "materialization_index.json").read_text(encoding="utf-8"))
    entry = next((item for item in index["entries"]
                  if item["scenario_instance_id"] == record["scenario_instance_id"]), None)
    if result["failures"] or not entry or entry["status"] != "GAZEBO_CERTIFIED":
        raise RuntimeError("Gazebo did not certify the current layout; it remains pending.")
    approval = "USER_VISUAL_APPROVAL_" + time.strftime("%Y%m%d")
    output = POOL / f"{source_name(record)}_promoted.jsonl"
    subprocess.run([sys.executable, str(ROOT / "dataset/scenario_design/promote_scrambled_start_goal_catalog.py"),
                    "--catalog", str(CANDIDATE), "--materialization-index", str(GENERATED / "materialization_index.json"),
                    "--out", str(output), "--approval-id", approval], cwd=ROOT, check=True)
    promoted = rows(output)
    if len(promoted) != 1 or promoted[0]["scenario_instance_id"] != record["scenario_instance_id"]:
        raise RuntimeError("Promotion output did not match the current layout.")
    append_once(MANIFEST, promoted[0], ("scenario_instance_id",))
    append_once(LEDGER, {"candidate_scenario_id": record["scenario_instance_id"],
                "reviewer_decision_id": approval, "revision": record.get("review_revision", 1),
                "source_scenario_id": source_name(record), "status": "APPROVED_GAZEBO_CERTIFIED"},
                ("candidate_scenario_id", "status"))
    print(f"{source_name(record)} approved and certified.")
    next_record = stage_next()
    if next_record:
        preview(next_record)
    status()


def skip(record: dict) -> None:
    stop_preview()
    others = external_review_processes()
    if others:
        raise RuntimeError(f"Another layout preview is running (PIDs {others}). Close it first.")
    decision = "USER_SKIP_" + time.strftime("%Y%m%d")
    snapshot = copy.deepcopy(record)
    snapshot.update({"reviewer_status": "SKIPPED", "reviewer_decision_id": decision,
                     "approval_state": "REJECTED", "review_proposal": "User skipped this layout."})
    write_rows(POOL / f"{source_name(record)}_skipped.jsonl", [snapshot])
    append_once(LEDGER, {"candidate_scenario_id": record["scenario_instance_id"],
                "reviewer_decision_id": decision, "revision": record.get("review_revision", 1) + 1,
                "source_scenario_id": source_name(record), "status": "SKIPPED_BY_USER"},
                ("candidate_scenario_id", "status"))
    print(f"{source_name(record)} skipped.")
    next_record = stage_next()
    if next_record:
        preview(next_record)
    status()


def finite_nonnegative(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError("Amounts must be finite and nonnegative.")
    return number


def revise(record: dict, description: str, old_id: str) -> None:
    record["review_revision"] = int(record.get("review_revision", 1)) + 1
    record["placement_adjustment"] = {"review_action": description, "previous_candidate_id": old_id}
    record["review_proposal"] = description
    record.update({"reviewer_status": "REQUIRES_REVIEW", "reviewer_decision_id": None,
                   "approval_state": "REQUIRES_APPROVAL", "live_feasibility_status": "NOT_EVALUATED",
                   "live_feasibility_evidence_id": None, "feasibility_status": "NOT_EVALUATED",
                   "feasibility": {"evidence": None, "method": "NONE", "status": "NOT_EVALUATED"}})
    make_identity(record)
    if record["scenario_instance_id"] == old_id:
        print("The requested change leaves the layout unchanged.")
        return
    evidence = assess(record)
    if evidence["status"] != "PASS_SYNTHETIC":
        describe_assessment(evidence)
        raise ValueError("The current layout was not changed.")
    stop_preview()
    others = external_review_processes()
    if others:
        raise RuntimeError(f"Another layout preview is running (PIDs {others}). Close it first.")
    materialize(record)
    save_evidence(record, evidence)
    append_once(LEDGER, {"candidate_scenario_id": record["scenario_instance_id"],
                "parent_scenario_instance_id": old_id, "revision": record["review_revision"],
                "source_scenario_id": source_name(record), "status": "QUEUED_FOR_VISUAL_REVIEW",
                "change": description}, ("candidate_scenario_id", "status"))
    update_status(True)
    describe_assessment(evidence)
    preview(record)
    status()


def move(record: dict, words: list[str]) -> None:
    if not words:
        raise ValueError("Use: move goal|robot|obstacle [O01] left|right|up|down AMOUNT ...")
    target = words.pop(0).lower()
    if target in ("robot", "start"):
        position, xkey, ykey = record["start"], "x", "y"
    elif target == "goal":
        position, xkey, ykey = record["goal"], "x", "y"
    elif target == "obstacle" and words:
        object_id = words.pop(0)
        obstacle = next((item for item in record["obstacles"] if item["object_id"] == object_id), None)
        if obstacle is None:
            raise ValueError(f"No obstacle named {object_id}.")
        position, xkey, ykey = obstacle["pose"], "x_m", "y_m"
    else:
        raise ValueError("Target must be goal, robot, or obstacle O01.")
    if not words or len(words) % 2:
        raise ValueError("Give direction and amount pairs, e.g. left 7 down 12.")
    description = "MOVE " + target + " " + " ".join(words) + " (0.25 m per unit)"
    for direction, amount in zip(words[::2], words[1::2]):
        distance = finite_nonnegative(amount) * UNIT_M
        if direction == "up": position[xkey] += distance
        elif direction == "down": position[xkey] -= distance
        elif direction == "left": position[ykey] += distance
        elif direction == "right": position[ykey] -= distance
        else: raise ValueError(f"Unknown direction: {direction}")
    position[xkey] = round(float(position[xkey]), 9)
    position[ykey] = round(float(position[ykey]), 9)
    revise(record, description, record["scenario_instance_id"])


def yaw(record: dict, words: list[str]) -> None:
    if words and words[0] in ("robot", "start"):
        words.pop(0)
    if words and words[0] == "obstacle":
        words.pop(0)
        if not words: raise ValueError("Specify obstacle ID, for example O01.")
        object_id = words.pop(0)
        obstacle = next((item for item in record["obstacles"] if item["object_id"] == object_id), None)
        if obstacle is None: raise ValueError(f"No obstacle named {object_id}.")
        position, key = obstacle["pose"], "yaw_rad"
    else:
        position, key = record["start"], "yaw"
    if len(words) != 2 or words[0] not in ("cw", "ccw"):
        raise ValueError("Use: yaw [robot|obstacle O01] cw|ccw DEGREES")
    angle = math.radians(finite_nonnegative(words[1])) * (1 if words[0] == "ccw" else -1)
    value = float(position[key]) + angle
    position[key] = round(math.atan2(math.sin(value), math.cos(value)), 12)
    revise(record, "YAW " + " ".join(words), record["scenario_instance_id"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Review the separate training pool (one unit = 0.25 m).",
        epilog="Examples: obstacles | move obstacle O01 left 2 | yaw obstacle O02 ccw 40 | approve | skip")
    parser.add_argument("command", nargs="?", default="help",
                        choices=("help", "status", "obstacles", "preview", "ensure-preview", "approve", "skip", "stop", "move", "yaw"))
    parser.add_argument("arguments", nargs="*")
    args = parser.parse_args()
    if args.command == "help":
        parser.print_help()
        return 0
    POOL.mkdir(parents=True, exist_ok=True)
    with (POOL / ".review_operator.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another review command is already running.")
        if args.command == "status": status()
        elif args.command == "obstacles": list_obstacles(current())
        elif args.command == "stop": stop_preview(); print("Managed preview stopped.")
        elif args.command == "preview": preview(current())
        elif args.command == "ensure-preview": ensure_preview(current())
        elif args.command == "approve": promote(current())
        elif args.command == "skip": skip(current())
        elif args.command == "move": move(copy.deepcopy(current()), list(args.arguments))
        elif args.command == "yaw": yaw(copy.deepcopy(current()), list(args.arguments))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print(f"Review command stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)
