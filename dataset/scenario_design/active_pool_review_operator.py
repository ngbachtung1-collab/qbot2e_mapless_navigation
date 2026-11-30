#!/usr/bin/env python3
"""Review and revise existing active training scenes using the original review tools."""
import argparse,copy,fcntl,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
import review_training_pool_operator as old
from scenario_materializer import materialize_candidate,materialize_catalog
from certify_staged_catalog import certify_staged_catalog
ROOT=old.ROOT
WORK=ROOT/'dataset/scenario_design/active_pool_review'
ACTIVE=ROOT/'dataset/scenario_design/reviewed_mixed_training_pool_staged'
STATE=WORK/'session.json'; CAND=WORK/'candidate_manifest.jsonl'; GEN=WORK/'generated'; OVERRIDE=WORK/'overrides.json'; SPLIT=ROOT/'dataset/scenario_design/four_obstacle_validation_test/split.json'
POOLS=ROOT/'dataset/scenario_design/user_selected_scenario_pools'; TOTAL=POOLS/'total_pool'; SELECTION=POOLS/'selection_state.json'; GUIDED=POOLS/'guided_review_state.json'
old.POOL=WORK; old.GENERATED=GEN; old.CANDIDATE=CAND; old.CATALOG=WORK/'materialization_catalog.jsonl';old.LEDGER=WORK/'candidate_revisions.jsonl';old.STATUS=WORK/'pool_status.json';old.STATE=WORK/'preview_operator_state.json'
def read(p):return json.loads(p.read_text())
def write(p,x):old.write_json(p,x)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def current():return old.rows(CAND)[0]
def active_rows():return old.rows(ACTIVE/'scenario_manifest.jsonl')
def init():
 if STATE.exists():return
 rs=active_rows();WORK.mkdir(parents=True,exist_ok=True);write(STATE,{'queue':[r['scenario_instance_id'] for r in rs],'position':0,'origin_catalog_sha256':sha(ACTIVE/'scenario_manifest.jsonl')}); stage()
def restart():
 old.stop_preview()
 if STATE.exists():
  state=read(STATE)
  if state['position'] < len(state['queue']):raise ValueError('The current review is unfinished; finish it before restarting.')
  archive=WORK/'session_history';archive.mkdir(exist_ok=True);shutil.copy2(STATE,archive/f"session_{time.time_ns()}.json")
  STATE.unlink()
 init()
def stage():
 state=read(STATE);i=state['position'];queue=state['queue']
 if i>=len(queue):old.write_rows(CAND,[]);print('Review complete.');return
 sid=queue[i]; matches=[r for r in active_rows() if r['scenario_instance_id']==sid]
 if len(matches)!=1:raise ValueError('Active pool changed since review started; inspect before continuing.')
 old.write_rows(CAND,[matches[0]])
 print(f"Scene {i+1}/{len(queue)}: {matches[0]['source_scenario_id']} ({sid})")
def world(record):
 local=GEN/record['scenario_instance_id']/'world.sdf'
 if local.exists():return local
 idx=read(ACTIVE/'materialization_index.json'); matches=[x for x in idx['entries'] if x['scenario_instance_id']==record['scenario_instance_id']]
 if len(matches)!=1:raise ValueError('Scene world not found in active pool')
 return Path(matches[0]['manifest_path']).parent/'world.sdf'
def preview(record):
 old.stop_preview();others=old.external_review_processes()
 if others:raise RuntimeError(f'Another review window is running: {others}')
 path=world(record); partition=f'qbot_layout_review_active_{os.getpid()}_{time.time_ns()}';env=os.environ.copy();env['GZ_PARTITION']=partition;env['GZ_GUI_PLUGIN_PATH']='/home/tung/qbot2e_path_planning/install/qbot2e_sim/lib/qbot2e_sim';env['GZ_SIM_RESOURCE_PATH']=str(ROOT/'models')+':'+env.get('GZ_SIM_RESOURCE_PATH','');(WORK/'operator_logs').mkdir(parents=True,exist_ok=True);log=WORK/'operator_logs'/f"preview_{record['scenario_instance_id']}.log"
 with log.open('a') as f:proc=subprocess.Popen(['gz','sim','-r','-v','2','--gui-config',str(old.GUI_CONFIG),str(path)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 write(old.STATE,{'scenario_instance_id':record['scenario_instance_id'],'partition':partition,'process_group':proc.pid,'log':str(log)});time.sleep(2)
 if proc.poll() is not None:raise RuntimeError(f'Gazebo exited; inspect {log}')
 print('Gazebo preview opened:',record['source_scenario_id'])
def materialize(record):
 materialize_candidate(record,old.BASE_WORLD,GEN);old.write_rows(CAND,[record]);old.write_rows(old.CATALOG,[record]);materialize_catalog(old.CATALOG,old.BASE_WORLD,GEN)
def update_status(_):pass
old.preview=preview;old.materialize=materialize;old.update_status=update_status;old.status=lambda:None

def mark_split_changed():
 if SPLIT.exists():
  split=read(SPLIT)
  if split.get('active'):
   split['split_manifest_sha256']=sha(ACTIVE/'scenario_manifest.jsonl');split['split_index_sha256']=sha(ACTIVE/'materialization_index.json');split['pool_edited_since_split']=True;write(SPLIT,split)

def sync_total(previous_id, replacement_id=None):
 """Update the selectable total pool and archive its previous state for recovery."""
 if not SELECTION.exists():return
 selection=read(SELECTION);oldcat=TOTAL/'scenario_manifest.jsonl';oldidx=TOTAL/'materialization_index.json'
 if sha(oldcat)!=selection['total_manifest_sha256'] or sha(oldidx)!=selection['total_index_sha256']:
  raise ValueError('Total pool snapshot changed unexpectedly; cannot update it safely')
 prior=old.rows(oldcat);training=active_rows();validation=old.rows(SPLIT.parent/'validation_pool/scenario_manifest.jsonl')
 byid={r['scenario_instance_id']:r for r in training};validation_ids={r['scenario_instance_id'] for r in validation};oldbyid={r['scenario_instance_id']:r for r in prior}
 if previous_id not in oldbyid or not validation_ids.issubset(oldbyid):raise ValueError('Total-pool membership no longer matches this review')
 combined=[]
 for row in prior:
  sid=row['scenario_instance_id']
  if sid==previous_id:sid=replacement_id
  if sid is None:continue
  if sid in byid:combined.append(byid.pop(sid))
  elif sid in validation_ids:combined.append(oldbyid[sid])
  else:raise ValueError('A total-pool scene is missing from both pools')
 if byid:raise ValueError('Unexpected new training scenes; restart the pool manager')
 ai=read(ACTIVE/'materialization_index.json');vi=read(SPLIT.parent/'validation_pool/materialization_index.json');entries={e['scenario_instance_id']:e for e in ai['entries']+vi['entries']}
 if set(entries)!={r['scenario_instance_id'] for r in combined}:raise ValueError('Total-pool assets do not match membership')
 archive=POOLS/'history'/f"before_edit_{time.time_ns()}";archive.mkdir(parents=True)
 shutil.copy2(oldcat,archive/'scenario_manifest.jsonl');shutil.copy2(oldidx,archive/'materialization_index.json');shutil.copy2(SELECTION,archive/'selection_state.json')
 if GUIDED.exists():shutil.copy2(GUIDED,archive/'guided_review_state.json')
 old.write_rows(oldcat,combined)
 write(oldidx,{'schema_version':'scenario-materialization-index-1.0','source_catalog_path':str(oldcat),'source_catalog_sha256':sha(oldcat),'scenario_count':len(combined),'status_counts':{'GAZEBO_CERTIFIED':len(combined)},'entries':[entries[r['scenario_instance_id']] for r in combined],'status':'RECOVERABLE_TOTAL_POOL'})
 selection.update(total_manifest_sha256=sha(oldcat),total_index_sha256=sha(oldidx),initial_training_manifest_sha256=sha(ACTIVE/'scenario_manifest.jsonl'),initial_validation_manifest_sha256=sha(SPLIT.parent/'validation_pool/scenario_manifest.jsonl'))
 write(SELECTION,selection)
 GUIDED.unlink(missing_ok=True)

def commit_change(config_path, data, previous_id, replacement_id=None):
 """Apply the catalog edit or restore all previous membership files on failure."""
 paths=[config_path,ACTIVE/'scenario_manifest.jsonl',ACTIVE/'materialization_index.json',SPLIT,
        TOTAL/'scenario_manifest.jsonl',TOTAL/'materialization_index.json',SELECTION,GUIDED]
 before={p:p.read_bytes() if p.exists() else None for p in paths}
 try:
  write(config_path,data)
  subprocess.run([sys.executable,str(ROOT/'tools/scenario_design.py'),'build-reviewed-pool'],check=True,env={**os.environ,'PYTHONPATH':str(ROOT/'scripts')})
  mark_split_changed();sync_total(previous_id,replacement_id)
 except BaseException:
  for path,content in before.items():
   if content is None:path.unlink(missing_ok=True)
   else:path.write_bytes(content)
  raise

def advance():
 old.stop_preview(); s=read(STATE);s['position']+=1;write(STATE,s);stage()
 if old.rows(CAND):preview(current())
def approve():
 record=current();s=read(STATE);original=s['queue'][s['position']]
 if record['scenario_instance_id']==original:print('Kept unchanged.');advance();return
 if record.get('dynamic_motion'):raise ValueError('Dynamic-scene changes need motion-specific materialization; this editor does not yet support them.')
 e=old.assess(record)
 if e['status']!='PASS_SYNTHETIC':old.describe_assessment(e);raise ValueError('Clearance or path checks failed')
 old.stop_preview();result=certify_staged_catalog(GEN,ROOT/'models',max_scenes=1,partition_prefix='qbot_active_review_cert')
 if result['failures']:raise RuntimeError('Gazebo certification failed; staged edit preserved')
 index=GEN/'materialization_index.json';entry=next((x for x in read(index)['entries'] if x['scenario_instance_id']==record['scenario_instance_id']),None)
 if not entry or entry['status']!='GAZEBO_CERTIFIED':raise RuntimeError('No certified asset for edited scene')
 scene=GEN/record['scenario_instance_id'];promoted=scene/'approved.jsonl';subprocess.run([sys.executable,str(ROOT/'dataset/scenario_design/promote_scrambled_start_goal_catalog.py'),'--catalog',str(CAND),'--materialization-index',str(index),'--out',str(promoted),'--approval-id','USER_VISUAL_APPROVAL_'+time.strftime('%Y%m%d')],check=True)
 promoted_row=old.rows(promoted)[0];one=scene/'approved_record.json';write(one,promoted_row)
 # Store an immutable per-revision single-scene index and catalog.
 cat=scene/'approved_catalog.jsonl';old.write_rows(cat,[promoted_row]);idx=scene/'approved_index.json';data=read(index);data['entries']=[entry];data['scenario_count']=1;write(idx,data)
 overrides=read(OVERRIDE) if OVERRIDE.exists() else {};source=original
 for k,v in overrides.items():
  if read(Path(v['record_path']))['scenario_instance_id']==original:source=k;break
 overrides[source]={'record_path':str(one),'catalog_path':str(cat),'index_path':str(idx)}
 commit_change(OVERRIDE,overrides,original,record['scenario_instance_id'])
 print('Approved revision is in the active training pool. Existing training checkpoints may need a pool migration.');advance()
def main():
 p=argparse.ArgumentParser();p.add_argument('command',choices=['status','preview','keep','approve','next','skip','obstacles','move','yaw','stop','restart']);p.add_argument('args',nargs='*');a=p.parse_args();WORK.mkdir(parents=True,exist_ok=True)
 POOLS.mkdir(parents=True,exist_ok=True)
 with (WORK/'.lock').open('a') as lock, (POOLS/'.lock').open('a') as pool_lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(pool_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);init()
  if a.command=='restart':restart();return
  if a.command=='stop':old.stop_preview();print('Preview closed.');return
  if not old.rows(CAND):print('Review complete.');return
  r=current()
  if a.command=='status':
   s=read(STATE);print(f"Scene {s['position']+1}/{len(s['queue'])}: {r['source_scenario_id']}; robot {r['start']}; goal {r['goal']}");old.list_obstacles(r);print('Dynamic scene:',bool(r.get('dynamic_motion')))
  elif a.command=='preview':preview(r)
  elif a.command=='obstacles':old.list_obstacles(r)
  elif a.command in ('keep','next'):advance()
  elif a.command=='approve':approve()
  elif a.command=='skip':
   s=read(STATE);original=s['queue'][s['position']];overrides=read(OVERRIDE) if OVERRIDE.exists() else {};source=next((k for k,v in overrides.items() if read(Path(v['record_path']))['scenario_instance_id']==original),original)
   path=ROOT/'dataset/scenario_design/frontal_review_20261112/excluded_scenarios.json';data=read(path) if path.exists() else {'scenario_instance_ids':[]};data['scenario_instance_ids']=list(dict.fromkeys(data['scenario_instance_ids']+[source]));data['reason']='User-requested training-pool review exclusions'
   commit_change(path,data,original);print('Removed scene from active training pool. Existing training checkpoints may need a pool migration.');advance()
  elif a.command in ('move','yaw'):
   if r.get('dynamic_motion'):raise ValueError('Dynamic scenes can be inspected or kept, but edits require motion-specific materialization.')
   (old.move if a.command=='move' else old.yaw)(copy.deepcopy(r),list(a.args))
if __name__=='__main__':
 try:main()
 except (ValueError,RuntimeError,OSError,subprocess.CalledProcessError,IndexError) as e:print('Review stopped:',e,file=sys.stderr);sys.exit(1)
