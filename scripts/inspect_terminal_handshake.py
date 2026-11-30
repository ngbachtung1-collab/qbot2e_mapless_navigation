#!/usr/bin/env python3
"""Show terminal confirmation evidence for one or more Sim09 episodes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON in {path}:{line_number}: {error}") from error
        if not isinstance(value, dict):
            raise ValueError(f"expected a JSON object in {path}:{line_number}")
        rows.append(value)
    return rows


def _metrics_path(value: Path) -> Path:
    path = value.expanduser().resolve()
    return path / "metrics" if (path / "metrics").is_dir() else path


def collect(metrics: Path) -> list[dict]:
    rows = []
    found_ledger = False
    for name in ("terminal_handshakes.jsonl", "evaluation_terminal_handshakes.jsonl"):
        path = metrics / name
        if path.is_file():
            found_ledger = True
            rows.extend(_read_jsonl(path))

    unverified_root = metrics / "unverified_episodes"
    for path in sorted(unverified_root.glob("unverified-*/inspection.json")):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as error:
            raise ValueError(f"cannot read inspection record {path}: {error}") from error
        if not isinstance(item, dict):
            raise ValueError(f"expected a JSON object in {path}")
        item["inspection_path"] = str(path)
        rows.append(item)

    if not found_ledger and not rows:
        raise FileNotFoundError(
            f"No terminal handshake ledger or unverified episode records in {metrics}\n"
            "Pass a run directory or its metrics directory."
        )
    return rows


def describe(row: dict) -> str:
    candidate = row.get("candidate") or {}
    notice = row.get("notice") or {}
    outcome = candidate.get("outcome") or notice.get("outcome") or row.get("outcome") or "UNKNOWN"
    status = row.get("status") or "UNKNOWN"
    episode = row.get("episode_id", "?")
    count = row.get("transition_count", "?")
    admitted = row.get("replay_admitted")
    if admitted is None:
        admitted = row.get("transition_records_are_training_eligible", False)
    admitted_text = "YES" if admitted is True else "NO"
    evidence_ref = candidate.get("evidence_ref") or notice.get("evidence_ref") or "none"
    lines = [
        f"Episode {episode}: {outcome} / {status}",
        f"  Transitions: {count}",
        f"  Admitted to replay: {admitted_text}",
        f"  Evidence: {evidence_ref}",
    ]
    goal = row.get("gazebo_goal_evidence") or row.get("latest_gazebo_pose")
    if isinstance(goal, dict):
        distance = goal.get("center_distance_m")
        robot = goal.get("robot_xy")
        target = goal.get("goal_xy")
        if distance is not None:
            lines.append(f"  Gazebo robot-to-goal distance: {float(distance):.3f} m")
        if robot is not None and target is not None:
            lines.append(f"  Gazebo robot / goal positions: {robot} / {target}")
    if row.get("reason"):
        lines.append(f"  Reason: {row['reason']}")
    if row.get("scenario_instance_id"):
        lines.append(f"  Scenario: {row['scenario_instance_id']}")
    if row.get("inspection_path"):
        lines.append(f"  Inspection file: {row['inspection_path']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect the GOAL/COLLISION/TIMEOUT confirmation record for a Sim09 episode."
    )
    parser.add_argument("run_or_metrics_directory", type=Path)
    parser.add_argument("--episode-id", type=int, help="show only this episode")
    args = parser.parse_args(argv)
    try:
        metrics = _metrics_path(args.run_or_metrics_directory)
        rows = collect(metrics)
        if args.episode_id is not None:
            rows = [row for row in rows if row.get("episode_id") == args.episode_id]
            if not rows:
                print(f"No terminal record for episode {args.episode_id} in {metrics}", file=sys.stderr)
                return 2
        rows.sort(key=lambda row: (int(row.get("episode_id", -1)), row.get("status", "")))
        print(f"Terminal handshake records: {metrics}\n")
        print("\n\n".join(describe(row) for row in rows))
    except (OSError, ValueError) as error:
        print(f"inspect-terminal-handshake: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
