#!/usr/bin/env python3
"""Build an immutable replay view excluding validation scenes and their recorded parents."""
import collections,hashlib,json,os,shutil,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
VALIDATION=ROOT/'dataset/scenario_design/four_obstacle_validation_test/validation_pool/scenario_manifest.jsonl'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def materialize(source):
 source=source.resolve();validation=VALIDATION.resolve();rows=read(validation);forbidden=set()
 for r in rows:
  for key in ('scenario_instance_id','parent_scenario_instance_id'):
   if isinstance(r.get(key),str):forbidden.add(r[key])
 refs=read(source/'exact_inclusion.jsonl');labels=read(source/'reward_relabel.jsonl');vhash=sha(validation);orig=sha(source/'exact_inclusion.jsonl');rh=sha(source/'reward_relabel.jsonl');out=source.parent/f'{source.name}_exclude_validation_{vhash[:16]}'
 if out.exists():
  m=json.loads((out/'handoff_manifest.json').read_text())
  if (m.get('validation_manifest_sha256')!=vhash or m.get('source_inclusion_sha256')!=orig or m.get('source_rewards_sha256')!=rh or sha(out/'exact_inclusion.jsonl')!=m['exact_inclusion_sha256'] or sha(out/'reward_relabel.jsonl')!=m['reward_relabel_sha256']):raise ValueError('existing filtered replay does not match current validation or source')
  return out
 kept=[r for r in refs if r.get('scenario_instance_id') not in forbidden]; keys={(r['source_level_a_path'],r['source_ledger_row_id']) for r in kept};kept_labels=[x for x in labels if (x['source_level_a_path'],x['source_ledger_row_id']) in keys]
 if len(kept_labels)!=len(kept):raise ValueError('filtered replay labels do not match')
 if not kept:raise ValueError('validation selection leaves empty frozen replay')
 cache={}; counts=collections.Counter();eligible=collections.Counter()
 for r in kept:
  path=(ROOT/r['source_level_a_path']).resolve()
  if ROOT not in path.parents:raise ValueError('source path outside project')
  if path not in cache:cache[path]={str(x['ledger_row_id']):x for x in read(path)}
  x=cache[path][r['source_ledger_row_id']];hist=x['history_source_ref'];counts[r['origin']]+=1
  if len(hist['history_t_observations'])>=9 and len(hist['history_tp1_observations'])>=9:eligible[r['origin']]+=1
 temp=Path(tempfile.mkdtemp(prefix='.validation_replay_',dir=source.parent))
 try:
  for name,data in [('exact_inclusion.jsonl',kept),('reward_relabel.jsonl',kept_labels)]:(temp/name).write_text(''.join(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n' for x in data))
  m=json.loads((source/'handoff_manifest.json').read_text());m.update(combined_expert=counts['EXPERT_KEYBOARD'],autonomous=counts['AUTONOMOUS_EXPLORATION'],h9_eligible={'expert':eligible['EXPERT_KEYBOARD'],'autonomous':eligible['AUTONOMOUS_EXPLORATION']},exact_inclusion_sha256=sha(temp/'exact_inclusion.jsonl'),reward_relabel_sha256=sha(temp/'reward_relabel.jsonl'),validation_manifest_sha256=vhash,source_inclusion_sha256=orig,source_rewards_sha256=rh,excluded_validation_and_parent_ids=sorted(forbidden),excluded_transition_count=len(refs)-len(kept));m['counts']={'EXPERT_KEYBOARD_total':counts['EXPERT_KEYBOARD'],'AUTONOMOUS_EXPLORATION_total':counts['AUTONOMOUS_EXPLORATION'],'EXPERT_KEYBOARD_h9_eligible':eligible['EXPERT_KEYBOARD'],'AUTONOMOUS_EXPLORATION_h9_eligible':eligible['AUTONOMOUS_EXPLORATION']};(temp/'handoff_manifest.json').write_text(json.dumps(m,indent=2,sort_keys=True)+'\n');temp.rename(out)
 except BaseException:shutil.rmtree(temp,ignore_errors=True);raise
 return out
if __name__=='__main__':
 import sys
 p=materialize(Path(sys.argv[1]));m=json.loads((p/'handoff_manifest.json').read_text());print('filtered replay:',p,'excluded:',m['excluded_transition_count'])
