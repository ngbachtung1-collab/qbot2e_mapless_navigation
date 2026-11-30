"""Read-only diagnostic cases selected from the approved training pool."""
from pathlib import Path
import hashlib
import json
from sim09_validation_protocol import ValidationCase


def load_validation_protocol(path):
    protocol = json.loads(Path(path).read_text())
    if protocol.get('schema_version') != 'USER_SELECTED_VALIDATION_V1':
        raise ValueError('invalid diagnostic protocol')
    for key in ('catalog', 'materialization_index', 'handoff_index'):
        p = Path(protocol[key + '_path'])
        if hashlib.sha256(p.read_bytes()).hexdigest() != protocol[key + '_sha256']:
            raise ValueError(f'{key} hash mismatch')
    rows = [json.loads(line) for line in Path(protocol['catalog_path']).read_text().splitlines() if line.strip()]
    protocol['_protocol_path'] = str(Path(path).resolve())
    protocol['selection_priority'] = []
    protocol['_rows'] = {row['scenario_instance_id']: row for row in rows if row.get('partition') == 'VALIDATION_POOL'}
    if not protocol['scenario_instance_ids'] or len(set(protocol['scenario_instance_ids'])) != len(protocol['scenario_instance_ids']):
        raise ValueError('expected distinct scenarios')
    if not set(protocol['scenario_instance_ids']).issubset(protocol['_rows']):
        raise ValueError('selected scenario is not in training pool')
    return protocol


def select_validation_case(protocol, *, panel, scenario_instance_id, allow_final_test=False):
    if panel != 'selected_validation' or scenario_instance_id not in protocol['scenario_instance_ids']:
        raise ValueError('scenario not selected for this diagnostic')
    row = protocol['_rows'][scenario_instance_id]
    return ValidationCase(panel=panel, scenario_instance_id=scenario_instance_id,
        source_scenario_id=row['source_scenario_id'], partition='VALIDATION_POOL',
        catalog_sha256=protocol['catalog_sha256'], allow_model_selection=False)
