#!/usr/bin/env python3
"""Prepare a single read-only controller trial from the selected training pool."""
import argparse
import json
import os
from pathlib import Path
import sys
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(HERE))
from train_pool_eval_contract import load_validation_protocol, select_validation_case
from core.scenario_manager import load_binding

p = argparse.ArgumentParser()
p.add_argument('index', type=int)
p.add_argument('controller', choices=('apf', 'tld3'))
a = p.parse_args()
protocol = load_validation_protocol(HERE / 'protocol.json')
if not 1 <= a.index <= len(protocol['scenario_instance_ids']):
    p.error('index is outside the selected scenario pool')
scene = protocol['scenario_instance_ids'][a.index - 1]
select_validation_case(protocol, panel='selected_validation', scenario_instance_id=scene)
binding = load_binding(manifest_path=Path(protocol['catalog_path']), handoff_index_path=Path(protocol['handoff_index_path']), materialization_index_path=Path(protocol['materialization_index_path']), scenario_instance_id=scene, purpose='EVAL', require_contact_system=True)
run_root = Path(os.environ.get('QBOT_VALIDATION_OUTPUT', str(ROOT / 'training_runs/apf_selected_validation_20261116'))).expanduser().resolve()
checkpoint = Path(os.environ.get('QBOT_VALIDATION_CHECKPOINT', str(ROOT / 'training_runs/apf_selected_validation_20261116/checkpoint.pt'))).expanduser().resolve()
if not checkpoint.is_file():
    p.error(f'checkpoint does not exist: {checkpoint}; set QBOT_VALIDATION_CHECKPOINT')
run = run_root / f'{a.index:02d}_{scene}' / a.controller
run.mkdir(parents=True, exist_ok=True)
config = yaml.safe_load((ROOT / 'dataset/scenario_design/experimental_l_corner_20261028/l_corner_eval_params.yaml').read_text())
settings = config['qbot_tld3_evaluator']['ros__parameters']
settings.update({'validation_protocol_path': str(HERE / 'protocol.json'), 'evaluation_panel': 'selected_validation', 'fixed_s8_scenario_instance_id': scene, 'fixed_s8_manifest': protocol['catalog_path'], 'fixed_s8_materialization_index': protocol['materialization_index_path'], 'fixed_s8_handoff_index': protocol['handoff_index_path'], 'fixed_s8_world_path': binding.runtime.world_path, 'metrics_directory': str(run), 'checkpoint_path': str(checkpoint)})
params = run / 'params.yaml'
params.write_text(yaml.safe_dump(config, sort_keys=False))
print(json.dumps({'index':a.index,'controller':a.controller,'scenario_id':scene,'world':binding.runtime.world_path,'params_file':str(params),'metrics_directory':str(run),'checkpoint':settings['checkpoint_path']}))
