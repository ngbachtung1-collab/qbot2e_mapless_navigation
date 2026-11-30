#!/usr/bin/env python3
"""Validate a TM2 manual teleop preflight evidence ledger without replay use."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("teleop evidence ledger is empty")
    return rows


def _is_zero(command: dict[str, Any]) -> bool:
    return float(command["linear_x_mps"]) == 0.0 and float(command["angular_z_radps"]) == 0.0


def causal_status(events: list[dict[str, Any]], commands: list[dict[str, Any]]) -> str:
    """Prove a small live W-key trace, not merely that messages exist."""
    if any(event.get("clock_domain") != "STEADY_MONOTONIC_NS" or
           not isinstance(event.get("timestamp_ns"), int) for event in events):
        return "BLOCKED_EVENT_CLOCK_UNAVAILABLE"
    if any(command.get("clock_domain") != "STEADY_MONOTONIC_NS" or
           not isinstance(command.get("timestamp_ns"), int) for command in commands):
        return "BLOCKED_COMMAND_CLOCK_UNAVAILABLE"
    commands = sorted(commands, key=lambda row: int(row["timestamp_ns"]))
    chronological_events = sorted(events, key=lambda row: int(row["timestamp_ns"]))
    for index, event in enumerate(chronological_events):
        event_time = int(event["timestamp_ns"])
        next_keydown = next((int(candidate["timestamp_ns"])
                            for candidate in chronological_events[index + 1:]
                            if candidate.get("event") == "KEYDOWN"), None)
        after = [command for command in commands if int(command["timestamp_ns"]) >= event_time]
        bounded = [command for command in after if next_keydown is None or int(command["timestamp_ns"]) < next_keydown]
        if event.get("event") == "KEYDOWN" and event.get("key") == "W":
            if not bounded or not any(not _is_zero(command) for command in bounded):
                return "FAILED_KEYDOWN_DID_NOT_PRODUCE_MOTION"
        elif event.get("event") == "KEYUP" and event.get("key") == "W":
            if not bounded or any(not _is_zero(command) for command in bounded):
                return "FAILED_KEYUP_DID_NOT_STOP"
        elif event.get("event") == "FOCUS_LOST":
            if not after or not _is_zero(after[0]):
                return "FAILED_FOCUS_LOSS_DID_NOT_STOP"
    return "PASS_CAUSAL_KEY_RELEASE_AND_FOCUS_STOP"


def validate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    events = [row for row in rows if row.get("kind") == "KEY_EVENT"]
    commands = [row for row in rows if row.get("kind") == "COMMAND"]
    odometry = [row for row in rows if row.get("kind") == "ODOMETRY"]
    invalid = [row for row in rows if row.get("kind") in {"INVALID_KEY_EVENT", "INVALID_COMMAND"}]
    sequences = [row.get("event_seq") for row in events]
    monotonic = all(isinstance(value, int) for value in sequences) and sequences == list(range(1, len(sequences) + 1))
    command_sequences = [row.get("command_seq") for row in commands]
    command_monotonic = (all(isinstance(value, int) for value in command_sequences) and
                         command_sequences == list(range(1, len(commands) + 1)))
    kinds = {row.get("event") for row in events}
    required = {"KEYDOWN", "KEYUP", "FOCUS_LOST"}
    missing = sorted(required - kinds)
    statuses: list[str] = []
    if invalid:
        statuses.append("FAILED_INVALID_EVENT")
    if not monotonic:
        statuses.append("FAILED_EVENT_SEQUENCE")
    if commands and all(isinstance(value, int) for value in command_sequences) and not command_monotonic:
        statuses.append("FAILED_COMMAND_SEQUENCE")
    if missing:
        statuses.append("BLOCKED_MISSING_LIVE_EVENT_" + "_".join(missing))
    if not commands:
        statuses.append("BLOCKED_NO_COMMAND_TRACE")
    if not odometry:
        statuses.append("BLOCKED_NO_ODOMETRY_TRACE")
    causal = "BLOCKED_PREREQUISITE"
    if not statuses:
        causal = causal_status(events, commands)
        statuses.append(causal)
    return {
        "schema_version": "tm2-teleop-preflight-validation-v1",
        "status": statuses,
        "event_count": len(events),
        "command_count": len(commands),
        "odometry_count": len(odometry),
        "event_sequence_monotonic": monotonic,
        "command_sequence_monotonic": command_monotonic,
        "observed_event_types": sorted(kind for kind in kinds if isinstance(kind, str)),
        "missing_required_event_types": missing,
        "causal_gate_status": causal,
        "replay_status": "NO_REPLAY_CREATED",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(validate(read_rows(args.ledger)), indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(rendered, encoding="utf-8")
        temporary.replace(args.output)
    print(rendered, end="")


if __name__ == "__main__":
    main()
