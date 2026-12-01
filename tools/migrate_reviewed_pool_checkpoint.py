#!/usr/bin/env python3
"""Create a checkpoint continuation after user-approved pool removals only."""
import copy, hashlib, json, shutil
from pathlib import Path
import numpy as np
import torch
from core.scenario_manager import ApprovedPoolSampler

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'training_runs/sim09_laser_training_8jn2se7q'
DEST=ROOT/'training_runs/sim09_reviewed_pool_migration_20261112'
OLD=ROOT/'dataset/scenario_design/frontal_review_20261112/before_first_exclusion'
NEW=ROOT/'dataset/scenario_design/reviewed_mixed_training_pool_staged'
EXCLUSIONS=ROOT/'dataset/scenario_design/frontal_review_20261112/excluded_scenarios.json'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p): return {r['scenario_instance_id']:r for r in (json.loads(l) for l in p.read_text().splitlines() if l.strip())}
def main():
 if DEST.exists(): raise FileExistsError(f'refusing to overwrite {DEST}')
 oldman,oldidx=OLD/'scenario_manifest.jsonl',OLD/'materialization_index.json'
 newman,newidx=NEW/'scenario_manifest.jsonl',NEW/'materialization_index.json'
 old,new=rows(oldman),rows(newman); removed=set(json.loads(EXCLUSIONS.read_text())['scenario_instance_ids'])
 if set(old)-set(new)!=removed or set(new)-set(old) or any(old[k]!=new[k] for k in new): raise ValueError('pool is not precisely the requested removals')
 oi=json.loads(oldidx.read_text()); ni=json.loads(newidx.read_text()); oe={x['scenario_instance_id']:x for x in oi['entries']}; ne={x['scenario_instance_id']:x for x in ni['entries']}
 if set(oe)-set(ne)!=removed or any(oe[k]!=ne[k] for k in ne): raise ValueError('remaining materializations differ')
 checkpoint=SOURCE/'checkpoint.pt'; original=torch.load(checkpoint,map_location='cpu',weights_only=False); x=copy.deepcopy(original); extra=x['extra']; state=extra['approved_pool_sampler_state']
 if state['catalog_hash']!=sha(oldman) or state['materialization_index_sha256']!=sha(oldidx): raise ValueError('checkpoint source pool differs')
 if state['current_scenario_instance_id'] not in new: raise ValueError('checkpoint current scene was removed')
 replay=SOURCE/'replay.npz'
 if sha(replay)!=extra['replay_sha256']: raise ValueError('replay hash mismatch')
 before=list(state['remaining']);state['remaining']=[i for i in before if i not in removed];state['catalog_hash']=sha(newman);state['materialization_index_sha256']=sha(newidx)
 sampler=ApprovedPoolSampler(newman,newidx,state['seed'],obstacle_schedule_enabled=True);sampler.restore_checkpoint_state(state)
 manifest=json.loads((SOURCE/'metrics/run_manifest.json').read_text())
 if manifest['scenario_manifest_sha256']!=sha(oldman) or manifest['scenario_materialization_index_sha256']!=sha(oldidx): raise ValueError('source run manifest pool differs')
 manifest['scenario_manifest_sha256']=sha(newman);manifest['scenario_materialization_index_sha256']=sha(newidx)
 manifest['pool_review_migration']={'source_checkpoint_sha256':sha(checkpoint),'source_manifest_sha256':sha(oldman),'removed_scenario_instance_ids':sorted(removed),'removed_from_remaining_shuffle':[i for i in before if i in removed],'policy':'retain historical replay and sampler RNG; remove only excluded future scenes'}
 DEST.mkdir(parents=True); (DEST/'metrics').mkdir();torch.save(x,DEST/'checkpoint.pt');shutil.copy2(replay,DEST/'replay.npz');shutil.copy2(SOURCE/'metrics/scenario_selections.jsonl',DEST/'metrics/scenario_selections.jsonl');(DEST/'metrics/run_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
 print(json.dumps({'destination':str(DEST),'episode':x['episode_id'],'environment_steps':x['environment_steps'],'removed':sorted(removed),'removed_from_pending_shuffle':[i for i in before if i in removed],'source_checkpoint_sha256':sha(checkpoint),'migrated_checkpoint_sha256':sha(DEST/'checkpoint.pt'),'replay_sha256':sha(replay)},indent=2))
if __name__=='__main__':main()
