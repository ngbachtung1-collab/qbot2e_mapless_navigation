#!/usr/bin/env python3
"""Offline dataset walkthrough and checklist inspection commands."""
from __future__ import annotations
import argparse
from collections import Counter
import math
import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CHECKBOX = re.compile('^\\s*-\\s*\\[([ xX])\\]\\s+(.+?)\\s*$')

HEADING = re.compile('^(#{1,6})\\s+(.+?)\\s*$')

STATUSES = ('NOT_STARTED', 'READY', 'RUNNING', 'PASS', 'BLOCKED', 'FAIL', 'NOT_APPLICABLE')

def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def item_id(section: str, text: str) -> str:
    digest = hashlib.sha256(f'{section}\n{text}'.encode('utf-8')).hexdigest()[:12]
    return f'check-{digest}'

def parse_checklist(path: Path) -> tuple[str, list[dict[str, Any]]]:
    raw = path.read_bytes()
    section = 'Unsectioned'
    items: list[dict[str, Any]] = []
    for line_number, line in enumerate(raw.decode('utf-8').splitlines(), start=1):
        heading = HEADING.match(line)
        if heading:
            section = heading.group(2)
            continue
        checkbox = CHECKBOX.match(line)
        if not checkbox:
            continue
        text = checkbox.group(2)
        items.append({'id': item_id(section, text), 'ordinal': len(items) + 1, 'section': section, 'text': text, 'source_line': line_number, 'source_checked': checkbox.group(1).lower() == 'x'})
    if not items:
        raise ValueError(f'no Markdown checklist items found in {path}')
    return (sha256_bytes(raw), items)

def load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict) or value.get('schema_version') != 'validation-checklist-tracker-v1':
        raise ValueError(f'unsupported or invalid state file: {path}')
    return value

def synchronize(checklist: Path, state_path: Path) -> dict[str, Any]:
    source_hash, parsed = parse_checklist(checklist)
    previous = load_state(state_path)
    previous_items = {item['id']: item for item in previous.get('items', [])}
    synchronized = []
    for source in parsed:
        old = previous_items.get(source['id'], {})
        synchronized.append({**source, 'status': old.get('status', 'NOT_STARTED'), 'notes': list(old.get('notes', [])), 'evidence': list(old.get('evidence', [])), 'operator': old.get('operator'), 'updated_at': old.get('updated_at')})
    return {'schema_version': 'validation-checklist-tracker-v1', 'checklist_path': str(checklist.resolve()), 'checklist_sha256': source_hash, 'synchronized_at': now_utc(), 'items': synchronized}

def atomic_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, sort_keys=True) + '\n'
    descriptor, temporary = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise

def resolve_item(state: dict[str, Any], selector: str) -> dict[str, Any]:
    for item in state['items']:
        if selector == item['id'] or (selector.isdigit() and int(selector) == item['ordinal']):
            return item
    raise ValueError(f'unknown checklist item: {selector}')

def print_summary(state: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(state, indent=2, sort_keys=True))
        return
    counts = {status: 0 for status in STATUSES}
    for item in state['items']:
        counts[item['status']] += 1
        evidence_count = len(item['evidence'])
        print(f'{item['ordinal']:>2}  {item['status']:<14}  {item['section']} :: {item['text']}  [evidence={evidence_count}]')
    print('\nSummary: ' + ', '.join((f'{name}={count}' for name, count in counts.items() if count)))
    print(f'Checklist SHA-256: {state['checklist_sha256']}')

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checklist', type=Path, required=True, help='Read-only Markdown checklist')
    parser.add_argument('--state', type=Path, default=Path('validation_artifacts/validation_checklist_state.json'), help='Separate JSON tracker file')
    subparsers = parser.add_subparsers(dest='command', required=True)
    subparsers.add_parser('init', help='Create or synchronize the tracker')
    show = subparsers.add_parser('show', help='Synchronize and display current state')
    show.add_argument('--json', action='store_true')
    update = subparsers.add_parser('set', help='Update one item by ordinal or stable ID')
    update.add_argument('--item', required=True)
    update.add_argument('--status', choices=STATUSES, required=True)
    update.add_argument('--note', action='append', default=[])
    update.add_argument('--evidence', action='append', default=[])
    update.add_argument('--operator')
    return parser

def checklist_main() -> None:
    args = build_parser().parse_args()
    state = synchronize(args.checklist, args.state)
    if args.command == 'set':
        item = resolve_item(state, args.item)
        item['status'] = args.status
        item['notes'].extend(args.note)
        item['evidence'].extend(args.evidence)
        if args.operator is not None:
            item['operator'] = args.operator
        item['updated_at'] = now_utc()
    atomic_write(args.state, state)
    print_summary(state, getattr(args, 'json', False))

SCENARIO = {'scenario_instance_id': 'SYNTHETIC_DRY_RUN_ONLY', 'scenario_source_id': 'SYNTHETIC_S001', 'scenario_family_id': 'SYNTHETIC_OPEN_GOAL', 'configuration_hash': '0' * 64, 'source_epoch_id': 'default'}

NO_ACTOR = {'actor_output_status': 'ACTOR_NOT_AVAILABLE', 'actor_pre_noise_proposal': None, 'actor_missing_reason': 'SYNTHETIC_DRY_RUN_NO_CHECKPOINT'}

def _event(sequence: int, kind: str, key: str, timestamp_ns: int) -> dict[str, Any]:
    return {'event_seq': sequence, 'event': kind, 'key': key, 'clock_domain': 'STEADY_MONOTONIC_NS', 'timestamp_ns': timestamp_ns}

def _capture(store: RawDepthStore, stamp: int, value: float) -> str:
    payload = bytes([stamp % 251]) * 8
    frame = store.add_frame(stamp_ns=stamp, encoding='32FC1', height=2, width=1, step_bytes=4, frame_id_text='synthetic_depth', payload=payload)
    store.add_observation(stamp_ns=stamp, vector=[value] * 22, frame_id_text='base_footprint')
    return frame['raw_depth_frame_id']

def _autonomous_row(*, step: int, episode: int, t: int, tp1: int, state: float, next_state: float, action: list[float], reward: float, collision: bool=False) -> dict[str, Any]:
    return {'schema_version': 'unified-level-a-1.0', 'ledger_row_id': f'synthetic-auto:{episode}:{step}', 'run_id': 'synthetic-auto', 'episode_id': episode, 'step_id': step, **SCENARIO, 'collection_phase': 'AUTONOMOUS_EXPLORATION', 'command_source': 'SYNTHETIC_FIXTURE', 'control_mode': 'SYNTHETIC_RANDOM', 'control_tick_start_ns': 1000 + t * 10, 'control_tick_end_ns': 1005 + t * 10, 'observation_t': [state] * 22, 'observation_tp1': [next_state] * 22, 'observation_t_source_stamp_ns': t, 'observation_tp1_source_stamp_ns': tp1, 'history_source_observation_stamps_ns': list(range(max(10, t - 2), t + 1)), 'normalized_action_executed': action, 'command_v_mps': action[0] * 0.5, 'command_omega_radps': action[1] * 1.57, 'measured_v_mps': action[0] * 0.4, 'measured_omega_radps': action[1] * 1.2, 'reward_total': reward, 'reward_components': {'synthetic_total': reward}, 'terminated': collision, 'truncated': False, 'terminal_reason': 'COLLISION' if collision else 'NONE', 'keyboard_pressed': False, 'key_event_id': None, 'action_interrupted': False, 'actor_output_status': 'ACTOR_NOT_AVAILABLE', 'actor_missing_reason': 'SYNTHETIC_DRY_RUN_NO_CHECKPOINT'}

def run_dry_run(output_directory: Path) -> dict[str, Any]:
    from core.dataset import build_handoff, RawDepthStore, finalize, UnifiedCollectionStore, read_jsonl
    from core.expert_collection import ExpertTransitionCore
    root = output_directory.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    capture_root, collection_root = (root / 'capture', root / 'collection')
    depth, collection = (RawDepthStore(capture_root), UnifiedCollectionStore(collection_root))
    depth_ids = {stamp: _capture(depth, stamp, value) for stamp, value in ((10, 0.0), (11, 0.1), (12, 0.1), (13, 0.1), (14, 0.4), (15, 0.8), (16, 0.0))}
    expert = ExpertTransitionCore(maximum_history_length=18)
    first = expert.add_observation(timestamp_ns=10, vector=[0.0] * 22, raw_depth_frame_id=depth_ids[10])
    del first
    expert.apply_key_event(_event(1, 'KEYDOWN', 'W', 100))
    identity = {'run_id': 'synthetic-expert', 'episode_id': 1, 'step_id': 0, **SCENARIO}
    assert expert.open_action(tick_start_ns=101, identity=identity, normalized_action=[1.0, 0.0], command_v_mps=0.5, command_omega_radps=0.0, actor_evidence=NO_ACTOR).accepted
    consequence = expert.add_observation(timestamp_ns=11, vector=[0.1] * 22, raw_depth_frame_id=depth_ids[11])
    collection.append(expert.close_action(tick_end_ns=102, consequence=consequence, measured_v_mps=0.4, measured_omega_radps=0.0, reward_total=0.1, reward_components={'synthetic_progress': 0.1}, terminated=False, truncated=False, terminal_reason='NONE'))
    identity['step_id'] = 1
    assert expert.open_action(tick_start_ns=103, identity=identity, normalized_action=[1.0, 0.0], command_v_mps=0.5, command_omega_radps=0.0, actor_evidence=NO_ACTOR).accepted
    expert.apply_key_event(_event(2, 'KEYUP', 'W', 104))
    consequence = expert.add_observation(timestamp_ns=12, vector=[0.1] * 22, raw_depth_frame_id=depth_ids[12])
    collection.append(expert.close_action(tick_end_ns=105, consequence=consequence, measured_v_mps=0.2, measured_omega_radps=0.0, reward_total=0.0, reward_components={'synthetic_progress': 0.0}, terminated=False, truncated=False, terminal_reason='NONE'))
    rejected_after_release = expert.open_action(tick_start_ns=106, identity={**identity, 'step_id': 2}, normalized_action=[0.0, 0.0], command_v_mps=0.0, command_omega_radps=0.0, actor_evidence=NO_ACTOR)
    collection.append(_autonomous_row(step=0, episode=1, t=12, tp1=13, state=0.1, next_state=0.1, action=[0.2, 0.0], reward=0.0))
    collection.append(_autonomous_row(step=1, episode=1, t=13, tp1=14, state=0.1, next_state=0.4, action=[0.2, 0.8], reward=0.3))
    collection.append(_autonomous_row(step=2, episode=1, t=14, tp1=15, state=0.4, next_state=0.8, action=[0.2, -0.8], reward=-20.0, collision=True))
    collection.append(_autonomous_row(step=0, episode=2, t=15, tp1=16, state=0.8, next_state=0.0, action=[0.1, 0.0], reward=0.0))
    finalization = finalize(collection_root / 'level_a.jsonl', capture_root / 'observations.jsonl', root / 'finalized')
    handoff = build_handoff(collection_root=collection_root, depth_links_path=Path(finalization['links_path']), output_directory=root / 'handoff')
    level_a, level_b = (read_jsonl(collection_root / 'level_a.jsonl'), read_jsonl(collection_root / 'level_b.jsonl'))
    report = {'schema_version': 'unified-collection-dry-run-1.0', 'status': 'PASS_SYNTHETIC_C0_C7_WALKTHROUGH', 'production_collection': False, 'level_a_rows': len(level_a), 'level_b_rows': len(level_b), 'expert_rows': sum((row['collection_phase'] == 'EXPERT_KEYBOARD' for row in level_a)), 'autonomous_rows': sum((row['collection_phase'] == 'AUTONOMOUS_EXPLORATION' for row in level_a)), 'post_release_open_rejected': not rejected_after_release.accepted, 'release_completed_prior_action': bool(level_a[1]['action_interrupted']), 'collision_rows': sum((row['terminal_reason'] == 'COLLISION' for row in level_a)), 'episode_ids': sorted({(row['run_id'], row['episode_id']) for row in level_a}), 'depth_links': finalization['transition_depth_link_count'], 'handoff_status': handoff['status'], 'quota_status': 'NOT_MET_SYNTHETIC_FIXTURE_ONLY', 'cases': ['KEYDOWN', 'HELD', 'KEYUP', 'REPEATED_STATE', 'STEERING_CHANGE', 'COLLISION', 'EPISODE_RESET']}
    (root / 'dry_run_report.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return report

def dry_run_main() -> None:
    parser = argparse.ArgumentParser(description='Run synthetic unified collection walkthrough')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_dry_run(args.output), indent=2, sort_keys=True))

def _load(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'expected JSON object: {path}')
    return value

def evaluate_readiness(*, integration_state: dict[str, Any], quota_summary: dict[str, Any] | None, handoff_manifest: dict[str, Any] | None, training_authorized: bool, cuda_available: bool) -> dict[str, Any]:
    stages = {str(row.get('stage')): row for row in integration_state.get('stages', []) if isinstance(row, dict)}
    collection_stage = stages.get('08-09', {})
    quota_ready = bool(quota_summary and quota_summary.get('status') == 'READY_TO_FREEZE' and (quota_summary.get('freeze_allowed') is True) and (quota_summary.get('banks', {}).get('EXPERT_KEYBOARD', {}).get('accepted_count') == 5998) and (quota_summary.get('banks', {}).get('AUTONOMOUS_EXPLORATION', {}).get('accepted_count') == 2968))
    handoff_ready = bool(handoff_manifest and handoff_manifest.get('status') == 'C6_HANDOFF_INDEXES_READY' and (handoff_manifest.get('source_counts', {}).get('level_a') == 8966) and (handoff_manifest.get('source_counts', {}).get('level_b') == 8966))
    checks = {'explicit_h9_training_authorization': bool(training_authorized), 'collection_stage_pass_real': collection_stage.get('status') == 'PASS_REAL', 'exact_frozen_5998_expert_2968_autonomous_banks': quota_ready, 'c6_handoff_has_8966_level_a_and_level_b_rows': handoff_ready, 'cuda_device_available_for_extended_run': bool(cuda_available)}
    blockers = [name for name, passed in checks.items() if not passed]
    return {'schema_version': 'h9-training-readiness-1.0', 'status': 'READY_FOR_H9_TRAINING' if not blockers else 'BLOCKED_H9_TRAINING', 'ready': not blockers, 'checks': checks, 'blockers': blockers, 'collection_stage_status': collection_stage.get('status', 'MISSING'), 'scope': 'NATIVE_PYTORCH_SIM09_H9_1P57_RADPS', 'execution_performed': False}

def h9_readiness_main() -> None:
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument('--integration-state', type=Path, required=True)
    parser.add_argument('--quota-summary', type=Path)
    parser.add_argument('--handoff-manifest', type=Path)
    parser.add_argument('--authorized', action='store_true')
    args = parser.parse_args()
    report = evaluate_readiness(integration_state=_load(args.integration_state) or {}, quota_summary=_load(args.quota_summary), handoff_manifest=_load(args.handoff_manifest), training_authorized=args.authorized, cuda_available=torch.cuda.is_available())
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report['ready'] else 2)

MAX_GOAL_DISTANCE_M = math.sqrt(50.0)

GOAL_DISTANCE_VECTOR_INDEX = 18

def rows(path: Path):
    with path.open(encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f'{path}:{line_number}: expected JSON object')
                yield value

def goal_distance(row: dict[str, Any], field: str) -> float:
    vector = row.get(field)
    if not isinstance(vector, list) or len(vector) != 22:
        raise ValueError(f'{row.get('ledger_row_id')}: invalid {field}')
    value = float(vector[GOAL_DISTANCE_VECTOR_INDEX])
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f'{row.get('ledger_row_id')}: invalid normalized goal distance')
    return value * MAX_GOAL_DISTANCE_M

def derive(*, project_root: Path, inclusion: Path, output: Path) -> dict[str, Any]:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if scripts_dir.is_dir() and str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from sim09_step_evaluator import evaluate_sim09_step
    from core.reward import RewardConfig
    root = project_root.resolve()
    source_cache: dict[Path, dict[str, dict[str, Any]]] = {}
    reward = RewardConfig()
    reward.validate()
    counts: Counter[str] = Counter()
    rejected: list[dict[str, str]] = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as target:
        for ref in rows(inclusion):
            counts['references'] += 1
            try:
                source_path = (root / str(ref['source_level_a_path'])).resolve()
                if root not in source_path.parents:
                    raise ValueError('source path escapes project root')
                if source_path not in source_cache:
                    source_cache[source_path] = {str(item.get('ledger_row_id')): item for item in rows(source_path)}
                source = source_cache[source_path][str(ref['source_ledger_row_id'])]
                if source.get('ledger_row_sha256') != ref.get('level_a_row_sha256'):
                    raise ValueError('Level-A hash mismatch')
                previous = goal_distance(source, 'observation_t')
                current = goal_distance(source, 'observation_tp1')
                reason = str(source.get('terminal_reason', 'NONE'))
                success, collision = (reason == 'GOAL', reason == 'COLLISION')
                timeout = bool(source.get('truncated')) or reason == 'TIMEOUT'
                if bool(source.get('terminated')) != (success or collision):
                    raise ValueError('terminated flag disagrees with terminal reason')
                result = evaluate_sim09_step(previous_goal_distance_m=previous, current_goal_distance_m=current, collision=collision, goal_threshold_m=0.15, episode_step_limit=timeout, environment_step_limit=False, reward_config=reward, previous_dynamic_distance_m=None, current_dynamic_distance_m=None, step_penalty=0.0, reward_scale=1.0, nearest_depth_normalized=1.0, depth_near_range_m=0.15, depth_far_range_m=6.0, static_collision_distance_m=0.15, static_safe_distance_m=0.85, static_proximity_max_penalty=0.0)
                item = {'schema_version': 'c6-simple-static-reward-derived-1.0', 'reward_version': 'SIMPLE_STATIC_V1', 'source_level_a_path': ref['source_level_a_path'], 'source_ledger_row_id': ref['source_ledger_row_id'], 'source_level_a_sha256': ref['level_a_row_sha256'], 'origin': ref['origin'], 'run_id': ref['run_id'], 'scenario_instance_id': source.get('scenario_instance_id'), 'configuration_hash': source.get('configuration_hash'), 'episode_id': source.get('episode_id'), 'step_id': source.get('step_id'), 'history_source_ref': source.get('history_source_ref'), 'terminated': bool(source.get('terminated')), 'truncated': bool(source.get('truncated')), 'terminal_reason': reason, 'td3_bootstrap_terminal': result.bootstrap_terminal, 'previous_goal_distance_m': previous, 'current_goal_distance_m': current, 'old_reward_total': source.get('reward_total'), 'new_environment_reward': result.environment_reward, 'new_training_reward': result.training_reward, 'new_real_reward': result.real_reward, 'new_reward_components': {'progress': result.progress_reward, 'dynamic_clearance': 0.0, 'time_penalty': 0.0, 'static_proximity': 0.0, 'terminal': result.terminal_reward}}
                target.write(json.dumps(item, sort_keys=True, separators=(',', ':')) + '\n')
                counts['derived'] += 1
                counts[f'origin:{ref['origin']}'] += 1
            except (KeyError, TypeError, ValueError, OSError) as exc:
                rejected.append({'source_level_a_path': str(ref.get('source_level_a_path')), 'source_ledger_row_id': str(ref.get('source_ledger_row_id')), 'reason': str(exc)})
    summary = {'schema_version': 'c6-simple-static-reward-summary-1.0', 'reward_version': 'SIMPLE_STATIC_V1', 'input_exact_inclusion': str(inclusion), 'output': str(output), 'counts': dict(counts), 'rejected': rejected, 'status': 'PASS' if not rejected and counts['derived'] == counts['references'] else 'FAILED'}
    return summary

def derive_c6_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--exact-inclusion', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--summary', type=Path, required=True)
    args = parser.parse_args()
    report = derive(project_root=args.project_root, inclusion=args.exact_inclusion, output=args.output)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report['status'] == 'PASS' else 2)

if __name__ == "__main__":
    name = Path(sys.argv[0]).name
    if name == "validation_checklist_tracker.py":
        checklist_main()
    elif name == "unified_collection_dry_run.py":
        dry_run_main()
    elif len(sys.argv) > 1 and sys.argv[1] in {"checklist", "dry-run", "h9-readiness", "derive-c6"}:
        command = sys.argv.pop(1)
        {"checklist": checklist_main, "dry-run": dry_run_main, "h9-readiness": h9_readiness_main, "derive-c6": derive_c6_main}[command]()
    else:
        raise SystemExit("Usage: dataset_inspection.py {checklist,dry-run,h9-readiness,derive-c6} [options]")
