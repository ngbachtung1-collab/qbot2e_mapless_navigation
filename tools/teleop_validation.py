#!/usr/bin/env python3
"""Validate recorded teleoperation evidence without creating replay."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

def read_rows(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows:
        raise ValueError('teleop evidence ledger is empty')
    return rows

def _is_zero(command: dict[str, Any]) -> bool:
    return float(command['linear_x_mps']) == 0.0 and float(command['angular_z_radps']) == 0.0

def causal_status(events: list[dict[str, Any]], commands: list[dict[str, Any]]) -> str:
    """Prove a small live W-key trace, not merely that messages exist."""
    if any((event.get('clock_domain') != 'STEADY_MONOTONIC_NS' or not isinstance(event.get('timestamp_ns'), int) for event in events)):
        return 'BLOCKED_EVENT_CLOCK_UNAVAILABLE'
    if any((command.get('clock_domain') != 'STEADY_MONOTONIC_NS' or not isinstance(command.get('timestamp_ns'), int) for command in commands)):
        return 'BLOCKED_COMMAND_CLOCK_UNAVAILABLE'
    commands = sorted(commands, key=lambda row: int(row['timestamp_ns']))
    chronological_events = sorted(events, key=lambda row: int(row['timestamp_ns']))
    for index, event in enumerate(chronological_events):
        event_time = int(event['timestamp_ns'])
        next_keydown = next((int(candidate['timestamp_ns']) for candidate in chronological_events[index + 1:] if candidate.get('event') == 'KEYDOWN'), None)
        after = [command for command in commands if int(command['timestamp_ns']) >= event_time]
        bounded = [command for command in after if next_keydown is None or int(command['timestamp_ns']) < next_keydown]
        if event.get('event') == 'KEYDOWN' and event.get('key') == 'W':
            if not bounded or not any((not _is_zero(command) for command in bounded)):
                return 'FAILED_KEYDOWN_DID_NOT_PRODUCE_MOTION'
        elif event.get('event') == 'KEYUP' and event.get('key') == 'W':
            if not bounded or any((not _is_zero(command) for command in bounded)):
                return 'FAILED_KEYUP_DID_NOT_STOP'
        elif event.get('event') == 'FOCUS_LOST':
            if not after or not _is_zero(after[0]):
                return 'FAILED_FOCUS_LOSS_DID_NOT_STOP'
    return 'PASS_CAUSAL_KEY_RELEASE_AND_FOCUS_STOP'

def validate_preflight(rows: list[dict[str, Any]]) -> dict[str, Any]:
    events = [row for row in rows if row.get('kind') == 'KEY_EVENT']
    commands = [row for row in rows if row.get('kind') == 'COMMAND']
    odometry = [row for row in rows if row.get('kind') == 'ODOMETRY']
    invalid = [row for row in rows if row.get('kind') in {'INVALID_KEY_EVENT', 'INVALID_COMMAND'}]
    sequences = [row.get('event_seq') for row in events]
    monotonic = all((isinstance(value, int) for value in sequences)) and sequences == list(range(1, len(sequences) + 1))
    command_sequences = [row.get('command_seq') for row in commands]
    command_monotonic = all((isinstance(value, int) for value in command_sequences)) and command_sequences == list(range(1, len(commands) + 1))
    kinds = {row.get('event') for row in events}
    required = {'KEYDOWN', 'KEYUP', 'FOCUS_LOST'}
    missing = sorted(required - kinds)
    statuses: list[str] = []
    if invalid:
        statuses.append('FAILED_INVALID_EVENT')
    if not monotonic:
        statuses.append('FAILED_EVENT_SEQUENCE')
    if commands and all((isinstance(value, int) for value in command_sequences)) and (not command_monotonic):
        statuses.append('FAILED_COMMAND_SEQUENCE')
    if missing:
        statuses.append('BLOCKED_MISSING_LIVE_EVENT_' + '_'.join(missing))
    if not commands:
        statuses.append('BLOCKED_NO_COMMAND_TRACE')
    if not odometry:
        statuses.append('BLOCKED_NO_ODOMETRY_TRACE')
    causal = 'BLOCKED_PREREQUISITE'
    if not statuses:
        causal = causal_status(events, commands)
        statuses.append(causal)
    return {'schema_version': 'tm2-teleop-preflight-validation-v1', 'status': statuses, 'event_count': len(events), 'command_count': len(commands), 'odometry_count': len(odometry), 'event_sequence_monotonic': monotonic, 'command_sequence_monotonic': command_monotonic, 'observed_event_types': sorted((kind for kind in kinds if isinstance(kind, str))), 'missing_required_event_types': missing, 'causal_gate_status': causal, 'replay_status': 'NO_REPLAY_CREATED'}

EXPECTED_KEYS = ('W', 'A', 'S', 'D', 'Q', 'E')

PLANAR_EXPERT_KEYS = frozenset(('W', 'A', 'S', 'D'))

def _zero(row: dict[str, Any]) -> bool:
    return all((float(row.get(field, 0.0)) == 0.0 for field in ('linear_x_mps', 'angular_z_radps', 'linear_z_mps')))

def _verify_chain(rows: list[dict[str, Any]]) -> str | None:
    from core.dataset import canonical_sha256
    previous = None
    seen: set[str] = set()
    for row in rows:
        identity = row.get('ledger_row_id')
        claimed = row.get('ledger_row_sha256')
        unhashed = dict(row)
        unhashed.pop('ledger_row_sha256', None)
        if not isinstance(identity, str) or not identity or identity in seen:
            return 'FAILED_LEDGER_IDENTITY'
        if row.get('previous_ledger_row_sha256') != previous:
            return 'FAILED_LEDGER_PREDECESSOR'
        if not isinstance(claimed, str) or canonical_sha256(unhashed) != claimed:
            return 'FAILED_LEDGER_HASH'
        seen.add(identity)
        previous = claimed
    return None

def _between(commands: list[dict[str, Any]], start: int, end: int | None) -> list[dict[str, Any]]:
    return [row for row in commands if int(row['timestamp_ns']) >= start and (end is None or int(row['timestamp_ns']) < end)]

def validate_mapping(rows: list[dict[str, Any]]) -> dict[str, Any]:
    chain_error = _verify_chain(rows)
    events = sorted((row for row in rows if row.get('kind') == 'KEY_EVENT'), key=lambda row: int(row.get('timestamp_ns', -1)))
    commands = sorted((row for row in rows if row.get('kind') == 'COMMAND'), key=lambda row: int(row.get('timestamp_ns', -1)))
    failures: list[str] = []
    if chain_error:
        failures.append(chain_error)
    if any((row.get('clock_domain') != 'STEADY_MONOTONIC_NS' or not isinstance(row.get('timestamp_ns'), int) for row in events + commands)):
        failures.append('FAILED_STEADY_CLOCK_PROVENANCE')
    mappings: dict[str, dict[str, Any]] = {}
    for key in EXPECTED_KEYS:
        down_indexes = [index for index, row in enumerate(events) if row.get('event') == 'KEYDOWN' and row.get('key') == key]
        up_indexes = [index for index, row in enumerate(events) if row.get('event') == 'KEYUP' and row.get('key') == key]
        if len(down_indexes) != 1 or len(up_indexes) != 1 or up_indexes[0] <= down_indexes[0]:
            failures.append(f'FAILED_{key}_KEY_LIFECYCLE')
            continue
        down, up = (events[down_indexes[0]], events[up_indexes[0]])
        active = _between(commands, int(down['timestamp_ns']), int(up['timestamp_ns']))
        next_keydown = next((int(row['timestamp_ns']) for row in events[up_indexes[0] + 1:] if row.get('event') == 'KEYDOWN'), None)
        after_release = _between(commands, int(up['timestamp_ns']), next_keydown)
        nonzero = next((row for row in active if not _zero(row)), None)
        stop = next((row for row in after_release if _zero(row)), None)
        if nonzero is None:
            failures.append(f'FAILED_{key}_NO_ACTIVE_COMMAND')
            continue
        if stop is None:
            failures.append(f'FAILED_{key}_RELEASE_DID_NOT_STOP')
        mappings[key] = {'linear_x_mps': float(nonzero['linear_x_mps']), 'angular_z_radps': float(nonzero['angular_z_radps']), 'linear_z_mps': float(nonzero.get('linear_z_mps', 0.0)), 'keydown_timestamp_ns': int(down['timestamp_ns']), 'keyup_timestamp_ns': int(up['timestamp_ns']), 'first_stop_timestamp_ns': None if stop is None else int(stop['timestamp_ns']), 'planar_expert_eligible': key in PLANAR_EXPERT_KEYS}
    focus = [row for row in events if row.get('event') == 'FOCUS_LOST']
    if not focus:
        failures.append('FAILED_MISSING_FOCUS_LOSS')
    else:
        for event in focus:
            following = _between(commands, int(event['timestamp_ns']), None)
            if not following or not _zero(following[0]):
                failures.append('FAILED_FOCUS_LOSS_DID_NOT_STOP')
                break
    return {'schema_version': 'tm2-teleop-mapping-validation-v1', 'status': ['PASS_INSTALLED_MAPPING_AND_RELEASE_STOPS'] if not failures else sorted(set(failures)), 'ledger_row_count': len(rows), 'ledger_hash_chain': 'PASS' if chain_error is None else 'FAILED', 'observed_mapping': mappings, 'planar_expert_keys': sorted(PLANAR_EXPERT_KEYS), 'excluded_nonplanar_keys': ['Q', 'E'], 'replay_status': 'NO_REPLAY_CREATED'}

def main() -> None:
    command = Path(sys.argv[0]).name
    if command == "teleop_preflight_validate.py":
        validate = validate_preflight
        arguments = sys.argv[1:]
    elif command == "teleop_mapping_validate.py":
        validate = validate_mapping
        arguments = sys.argv[1:]
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("mode", choices=("preflight", "mapping"))
        mode, arguments = parser.parse_known_args()
        validate = validate_preflight if mode.mode == "preflight" else validate_mapping
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(arguments)
    rendered = json.dumps(validate(read_rows(args.ledger)), indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(rendered, encoding="utf-8")
        temporary.replace(args.output)
    print(rendered, end="")


if __name__ == "__main__":
    main()
