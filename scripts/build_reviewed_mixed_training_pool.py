#!/usr/bin/env python3
"""Stage a mixed reviewed/frontal/dynamic pool without changing active training."""
import hashlib
import json
from pathlib import Path

from dynamic_obstacle_evidence import validate_dynamic_scene
from core.scenario_manager import load_s8_runtime_scenario, pool_environment_signature

ROOT = Path(__file__).resolve().parents[1]
REVIEWED = ROOT / 'dataset/scenario_design/reviewed_training_pool_20261105'
EXISTING = ROOT / 'dataset/scenario_design/extensions/v14_moving_box_expert_pool'
OUT = ROOT / 'dataset/scenario_design/reviewed_mixed_training_pool_staged'
EXCLUSIONS = ROOT / 'dataset/scenario_design/frontal_review_20261112/excluded_scenarios.json'
VALIDATION_SPLIT = ROOT / 'dataset/scenario_design/four_obstacle_validation_test/split.json'
REVIEW_OVERRIDES = ROOT / 'dataset/scenario_design/active_pool_review/overrides.json'
REVIEWED_DYNAMIC = ROOT / 'dataset/scenario_design/dynamic_box_approach/reviewed_dynamic_additions_20261116/handoff'


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build():
    excluded = set(json.loads(EXCLUSIONS.read_text()).get('scenario_instance_ids', [])) if EXCLUSIONS.exists() else set()
    if VALIDATION_SPLIT.exists():
        split = json.loads(VALIDATION_SPLIT.read_text())
        if split.get('active') is True:
            excluded.update(split['scenario_instance_ids'])
    overrides = json.loads(REVIEW_OVERRIDES.read_text()) if REVIEW_OVERRIDES.exists() else {}
    sources = [(REVIEWED / 'scenario_manifest.jsonl', REVIEWED / 'generated/materialization_index.json', False),
               (EXISTING / 'scenario_manifest.jsonl', EXISTING / 'materialization_index.json', True)]
    if (REVIEWED_DYNAMIC / 'scenario_manifest.jsonl').exists():
        sources.append((REVIEWED_DYNAMIC / 'scenario_manifest.jsonl', REVIEWED_DYNAMIC / 'materialization_index.json', True))
    rows, entries, seen, signatures = [], [], set(), set()
    composition = {"reviewed": 0, "frontal_static": 0, "dynamic": 0}
    for manifest, index_path, frontal_only in sources:
        index = json.loads(index_path.read_text())
        by_id = {entry['scenario_instance_id']: entry for entry in index['entries']}
        for row in read_rows(manifest):
            if frontal_only and row.get('primary_family') != 'FRONTAL_BLOCKAGE':
                continue
            sid = row['scenario_instance_id']
            if sid in excluded:
                continue
            if sid in overrides:
                override = overrides[sid]
                row = json.loads(Path(override['record_path']).read_text())
                if row['scenario_instance_id'] in excluded:
                    continue
                entry = json.loads(Path(override['index_path']).read_text())['entries'][0]
                scenario = load_s8_runtime_scenario(manifest_path=Path(override['catalog_path']), materialization_index_path=Path(override['index_path']), scenario_instance_id=row['scenario_instance_id'], require_contact_system=True)
                signatures.add(pool_environment_signature(scenario))
                if row['scenario_instance_id'] in seen:
                    raise ValueError('duplicate revised scenario identity')
                seen.add(row['scenario_instance_id']); rows.append(row); entries.append(entry)
                composition['frontal_static' if frontal_only else 'reviewed'] += 1
                continue
            if sid in seen:
                raise ValueError(f'duplicate scenario identity: {sid}')
            scenario = load_s8_runtime_scenario(manifest_path=manifest, materialization_index_path=index_path,
                                                scenario_instance_id=sid, require_contact_system=True)
            signatures.add(pool_environment_signature(scenario))
            entry = by_id[sid]
            if not frontal_only:
                composition["reviewed"] += 1
            elif row.get("dynamic_motion"):
                composition["dynamic"] += 1
            else:
                composition["frontal_static"] += 1
            if row.get('dynamic_motion'):
                validate_dynamic_scene(row, entry, Path(scenario.world_path))
            seen.add(sid)
            rows.append(row)
            entries.append(entry)
    if len(signatures) != 1:
        raise ValueError("source worlds differ beyond obstacle, start, and goal configuration")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_out = OUT / 'scenario_manifest.jsonl'
    serialized = ''.join(json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n' for row in rows)
    manifest_out.write_text(serialized)
    index_out = {'schema_version': 'scenario-materialization-index-1.0',
                 'source_catalog_path': str(manifest_out),
                 'source_catalog_sha256': hashlib.sha256(serialized.encode()).hexdigest(),
                 'scenario_count': len(rows), 'status_counts': {'GAZEBO_CERTIFIED': len(rows)},
                 'entries': entries, 'status': 'CERTIFIED_ASSETS_BOUND_TO_TRAINING',
                 'composition': composition}
    (OUT / 'materialization_index.json').write_text(json.dumps(index_out, indent=2, sort_keys=True) + '\n')
    print(f'Staged {len(rows)} validated scenarios in {OUT}; the training launcher uses this mixed pool.')


if __name__ == '__main__':
    build()
