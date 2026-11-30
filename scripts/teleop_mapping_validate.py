#!/usr/bin/env python3
"""Certify the installed Gazebo Teleop mapping from immutable observer evidence.

This is an offline reader.  It never sends commands, starts Gazebo, or creates
replay entries.  It deliberately reports the mapping it observed instead of
hard-coding a presumed keyboard layout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from teleop_preflight_validate import read_rows
from unified_ledger import canonical_sha256


EXPECTED_KEYS = ("W", "A", "S", "D", "Q", "E")
PLANAR_EXPERT_KEYS = frozenset(("W", "A", "S", "D"))


def _zero(row: dict[str, Any]) -> bool:
    return all(float(row.get(field, 0.0)) == 0.0
               for field in ("linear_x_mps", "angular_z_radps", "linear_z_mps"))


def _verify_chain(rows: list[dict[str, Any]]) -> str | None:
    previous = None
    seen: set[str] = set()
    for row in rows:
        identity = row.get("ledger_row_id")
        claimed = row.get("ledger_row_sha256")
        unhashed = dict(row)
        unhashed.pop("ledger_row_sha256", None)
        if not isinstance(identity, str) or not identity or identity in seen:
            return "FAILED_LEDGER_IDENTITY"
        if row.get("previous_ledger_row_sha256") != previous:
            return "FAILED_LEDGER_PREDECESSOR"
        if not isinstance(claimed, str) or canonical_sha256(unhashed) != claimed:
            return "FAILED_LEDGER_HASH"
        seen.add(identity)
        previous = claimed
    return None


def _between(commands: list[dict[str, Any]], start: int, end: int | None) -> list[dict[str, Any]]:
    return [row for row in commands if int(row["timestamp_ns"]) >= start and
            (end is None or int(row["timestamp_ns"]) < end)]


def validate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    chain_error = _verify_chain(rows)
    events = sorted((row for row in rows if row.get("kind") == "KEY_EVENT"),
                    key=lambda row: int(row.get("timestamp_ns", -1)))
    commands = sorted((row for row in rows if row.get("kind") == "COMMAND"),
                      key=lambda row: int(row.get("timestamp_ns", -1)))
    failures: list[str] = []
    if chain_error:
        failures.append(chain_error)
    if any(row.get("clock_domain") != "STEADY_MONOTONIC_NS" or
           not isinstance(row.get("timestamp_ns"), int) for row in events + commands):
        failures.append("FAILED_STEADY_CLOCK_PROVENANCE")

    mappings: dict[str, dict[str, Any]] = {}
    for key in EXPECTED_KEYS:
        down_indexes = [index for index, row in enumerate(events)
                        if row.get("event") == "KEYDOWN" and row.get("key") == key]
        up_indexes = [index for index, row in enumerate(events)
                      if row.get("event") == "KEYUP" and row.get("key") == key]
        if len(down_indexes) != 1 or len(up_indexes) != 1 or up_indexes[0] <= down_indexes[0]:
            failures.append(f"FAILED_{key}_KEY_LIFECYCLE")
            continue
        down, up = events[down_indexes[0]], events[up_indexes[0]]
        active = _between(commands, int(down["timestamp_ns"]), int(up["timestamp_ns"]))
        next_keydown = next((int(row["timestamp_ns"]) for row in events[up_indexes[0] + 1:]
                             if row.get("event") == "KEYDOWN"), None)
        after_release = _between(commands, int(up["timestamp_ns"]), next_keydown)
        nonzero = next((row for row in active if not _zero(row)), None)
        stop = next((row for row in after_release if _zero(row)), None)
        if nonzero is None:
            failures.append(f"FAILED_{key}_NO_ACTIVE_COMMAND")
            continue
        if stop is None:
            failures.append(f"FAILED_{key}_RELEASE_DID_NOT_STOP")
        mappings[key] = {
            "linear_x_mps": float(nonzero["linear_x_mps"]),
            "angular_z_radps": float(nonzero["angular_z_radps"]),
            "linear_z_mps": float(nonzero.get("linear_z_mps", 0.0)),
            "keydown_timestamp_ns": int(down["timestamp_ns"]),
            "keyup_timestamp_ns": int(up["timestamp_ns"]),
            "first_stop_timestamp_ns": None if stop is None else int(stop["timestamp_ns"]),
            "planar_expert_eligible": key in PLANAR_EXPERT_KEYS,
        }
    focus = [row for row in events if row.get("event") == "FOCUS_LOST"]
    if not focus:
        failures.append("FAILED_MISSING_FOCUS_LOSS")
    else:
        for event in focus:
            following = _between(commands, int(event["timestamp_ns"]), None)
            if not following or not _zero(following[0]):
                failures.append("FAILED_FOCUS_LOSS_DID_NOT_STOP")
                break
    return {
        "schema_version": "tm2-teleop-mapping-validation-v1",
        "status": ["PASS_INSTALLED_MAPPING_AND_RELEASE_STOPS"] if not failures else sorted(set(failures)),
        "ledger_row_count": len(rows),
        "ledger_hash_chain": "PASS" if chain_error is None else "FAILED",
        "observed_mapping": mappings,
        "planar_expert_keys": sorted(PLANAR_EXPERT_KEYS),
        "excluded_nonplanar_keys": ["Q", "E"],
        "replay_status": "NO_REPLAY_CREATED",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(validate(read_rows(args.ledger)), indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(rendered, encoding="utf-8")
        temporary.replace(args.output)
    print(rendered, end="")


if __name__ == "__main__":
    main()
