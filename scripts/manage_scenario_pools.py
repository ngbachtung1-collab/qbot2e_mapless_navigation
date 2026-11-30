#!/usr/bin/env python3
"""Select validation scenes from a recoverable, hash-bound total scenario pool."""
import argparse,copy,fcntl,hashlib,json,os,shutil,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ACTIVE=ROOT/'dataset/scenario_design/reviewed_mixed_training_pool_staged'
SPLIT=ROOT/'dataset/scenario_design/four_obstacle_validation_test'
VAL=SPLIT/'validation_pool'; TOTAL=ROOT/'dataset/scenario_design/user_selected_scenario_pools/total_pool'; STATE=TOTAL.parent/'selection_state.json';PREVIEW=TOTAL.parent/'preview_state.json';GUIDED=TOTAL.parent/'guided_review_state.json'
sys.path.insert(0,str(ROOT/'scripts'))
from core.scenario_manager import load_s8_runtime_scenario,ApprovedPoolSampler

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.tmp.{os.getpid()}');t.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n');t.replace(p)
def digestbytes(b):return hashlib.sha256(b).hexdigest()
def create_index(path,catalog,entries,status):
 dump(path,{'schema_version':'scenario-materialization-index-1.0','source_catalog_path':str(catalog),'source_catalog_sha256':sha(catalog),'scenario_count':len(entries),'status_counts':{'GAZEBO_CERTIFIED':len(entries)},'entries':entries,'status':status})
def init():
 if STATE.exists():return
 split=json.loads((SPLIT/'split.json').read_text());train=rows(ACTIVE/'scenario_manifest.jsonl');validation=rows(VAL/'scenario_manifest.jsonl'); backup={r['scenario_instance_id']:r for r in rows(SPLIT/'before_split/scenario_manifest.jsonl')};recovered=[]
 for r in validation:
  old=backup.get(r['scenario_instance_id'])
  if old is None:raise ValueError('missing original record for validation scene')
  recovered.append(old)
 allrows=train+recovered; ids=[r['scenario_instance_id'] for r in allrows]
 if len(ids)!=len(set(ids)) or set(split['scenario_instance_ids'])!={r['scenario_instance_id'] for r in validation}:raise ValueError('existing pools are inconsistent')
 ai=json.loads((ACTIVE/'materialization_index.json').read_text());vi=json.loads((VAL/'materialization_index.json').read_text());entries={e['scenario_instance_id']:e for e in ai['entries']+vi['entries']}
 if set(entries)!=set(ids):raise ValueError('pool materializations are incomplete')
 TOTAL.mkdir(parents=True);catalog=TOTAL/'scenario_manifest.jsonl';catalog.write_text(''.join(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n' for r in allrows));create_index(TOTAL/'materialization_index.json',catalog,[entries[i] for i in ids],'RECOVERABLE_TOTAL_POOL')
 dump(STATE,{'total_manifest_sha256':sha(catalog),'total_index_sha256':sha(TOTAL/'materialization_index.json'),'initial_training_manifest_sha256':sha(ACTIVE/'scenario_manifest.jsonl'),'initial_validation_manifest_sha256':sha(VAL/'scenario_manifest.jsonl'),'note':'Snapshot of training plus existing validation; earlier exclusions are not included.'})
 print(f'Created recoverable total pool: {len(ids)} scenes.')
def validate():
 s=json.loads(STATE.read_text());cat=TOTAL/'scenario_manifest.jsonl';idx=TOTAL/'materialization_index.json'
 if sha(cat)!=s['total_manifest_sha256'] or sha(idx)!=s['total_index_sha256']:raise ValueError('total pool snapshot changed; refusing to continue')
 allrows=rows(cat);train=rows(ACTIVE/'scenario_manifest.jsonl');val=rows(VAL/'scenario_manifest.jsonl');split=json.loads((SPLIT/'split.json').read_text());a={x['scenario_instance_id'] for x in allrows};t={x['scenario_instance_id'] for x in train};v={x['scenario_instance_id'] for x in val}
 if len(a)!=len(allrows) or len(t)!=len(train) or len(v)!=len(val) or t&v or t|v!=a or v!=set(split['scenario_instance_ids']):raise ValueError('pool membership changed outside this manager; no action taken')
 if sha(ACTIVE/'scenario_manifest.jsonl')!=split.get('split_manifest_sha256') or sha(ACTIVE/'materialization_index.json')!=split.get('split_index_sha256'):raise ValueError('training assets changed outside this manager')
 return allrows,train,val,split

def resolve(tokens,allrows):
 selected=[]
 for token in tokens:
  if token.isdigit():
   n=int(token)
   if n<1 or n>len(allrows):raise ValueError(f'number out of range: {token}')
   match=allrows[n-1]
  else:
   hits=[r for r in allrows if token in (r['scenario_instance_id'],r['source_scenario_id'])]
   if len(hits)!=1:raise ValueError(f'expected exactly one matching scene: {token}')
   match=hits[0]
  selected.append(match['scenario_instance_id'])
 return set(selected)

def transfer(to_validation,tokens):
 allrows,train,val,split=validate();chosen=resolve(tokens,allrows);current={r['scenario_instance_id'] for r in val};target=current|chosen if to_validation else current-chosen
 if target==current:print('No membership changes needed.');return
 if len(target)==len(allrows):raise ValueError('at least one training scene must remain')
 # Preserve all current files for rollback if rebuilding fails.
 paths=[ACTIVE/'scenario_manifest.jsonl',ACTIVE/'materialization_index.json',VAL/'scenario_manifest.jsonl',VAL/'materialization_index.json',SPLIT/'split.json'];backup={p:p.read_bytes() for p in paths}
 try:
  original={r['scenario_instance_id']:r for r in allrows}; totalidx=json.loads((TOTAL/'materialization_index.json').read_text());entries={e['scenario_instance_id']:e for e in totalidx['entries']};valrows=[]
  for r in allrows:
   if r['scenario_instance_id'] in target:valrows.append({**copy.deepcopy(r),'partition':'VALIDATION_POOL','partition_reason':'USER_SELECTED_VALIDATION_POOL','original_partition':'TRAIN_POOL'})
  cat=VAL/'scenario_manifest.jsonl';cat.write_text(''.join(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n' for r in valrows));create_index(VAL/'materialization_index.json',cat,[entries[r['scenario_instance_id']] for r in valrows],'USER_SELECTED_VALIDATION_POOL')
  split['scenario_instance_ids']=[r['scenario_instance_id'] for r in allrows if r['scenario_instance_id'] in target];split['active']=True;split['pool_edited_since_split']=True;split['note']='User-selected validation scenes; total pool snapshot retains all scenes.';dump(SPLIT/'split.json',split)
  subprocess.run([sys.executable,str(ROOT/'tools/scenario_design.py'),'build-reviewed-pool'],check=True,env={**os.environ,'PYTHONPATH':str(ROOT/'scripts')})
  actual=rows(ACTIVE/'scenario_manifest.jsonl');ids={r['scenario_instance_id'] for r in actual}
  if ids!=set(original)-target:raise ValueError('rebuilt training pool does not match selected membership')
  for r in valrows:load_s8_runtime_scenario(manifest_path=cat,materialization_index_path=VAL/'materialization_index.json',scenario_instance_id=r['scenario_instance_id'],require_train_pool=False,require_contact_system=True)
  split['split_manifest_sha256']=sha(ACTIVE/'scenario_manifest.jsonl');split['split_index_sha256']=sha(ACTIVE/'materialization_index.json');dump(SPLIT/'split.json',split)
  print(f'Training: {len(ids)}; validation: {len(target)}; total: {len(allrows)}.')
  try:ApprovedPoolSampler(ACTIVE/'scenario_manifest.jsonl',ACTIVE/'materialization_index.json',20260809,obstacle_schedule_enabled=True)
  except Exception as e:print(f'Training schedule needs adjustment before launch: {e}')
  print('Existing checkpoints use previous pool identities and may require migration.')
 except BaseException:
  for p,b in backup.items():p.write_bytes(b)
  raise

def list_scenes(which,allrows,train,val):
 ti={r['scenario_instance_id'] for r in train};vi={r['scenario_instance_id'] for r in val}
 for i,r in enumerate(allrows,1):
  sid=r['scenario_instance_id'];group='training' if sid in ti else 'validation'
  if which!='all' and group!=which:continue
  motion=r.get('dynamic_motion');details=f"dynamic {motion['speed_mps']} m/s" if motion else 'static';print(f"{i:>3}  {group:<10} {r['source_scenario_id']:<35} {len(r.get('obstacles',[]))} obstacles  {details}  {sid}")

def stop_preview():
 if not PREVIEW.exists():return
 x=json.loads(PREVIEW.read_text());group=int(x['process_group']);partition=('GZ_PARTITION='+x['partition']).encode();groups=set()
 for proc in Path('/proc').iterdir():
  if not proc.name.isdigit():continue
  try:
   env=(proc/'environ').read_bytes().split(b'\0');cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ')
   if partition in env and (b'gz' in cmd or b'ruby' in cmd):groups.add(os.getpgid(int(proc.name)))
  except OSError:pass
 if group in groups:
  os.killpg(group,signal.SIGINT);deadline=time.monotonic()+8
  while time.monotonic()<deadline:
   try:os.killpg(group,0)
   except ProcessLookupError:break
   time.sleep(.2)
  else:
   try:os.killpg(group,signal.SIGTERM)
   except ProcessLookupError:pass
 PREVIEW.unlink(missing_ok=True)

def preview(token,allrows):
 selected=resolve([token],allrows);sid=next(iter(selected));index=json.loads((TOTAL/'materialization_index.json').read_text());entry=next(e for e in index['entries'] if e['scenario_instance_id']==sid);world=Path(entry['manifest_path']).parent/'world.sdf'
 stop_preview();partition=f'qbot_pool_selection_{os.getpid()}_{time.time_ns()}';env=os.environ.copy();env['GZ_PARTITION']=partition;env['GZ_GUI_PLUGIN_PATH']=str(ROOT/'install/qbot2e_sim/lib/qbot2e_sim');env['GZ_SIM_RESOURCE_PATH']=str(ROOT/'models')+':'+env.get('GZ_SIM_RESOURCE_PATH','');log=TOTAL.parent/'preview.log'
 with log.open('a') as f:process=subprocess.Popen(['gz','sim','-r','-v','2','--gui-config',str(ROOT/'install/qbot2e_sim/share/qbot2e_sim/gui/teleop.config'),str(world)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 dump(PREVIEW,{'scenario_instance_id':sid,'partition':partition,'process_group':process.pid});time.sleep(2)
 if process.poll() is not None:PREVIEW.unlink(missing_ok=True);raise ValueError(f'Gazebo exited; see {log}')
 print(f'Opened {sid}. Dynamic boxes are shown at their starting position.')

def guided_state(allrows):
 if GUIDED.exists():
  state=json.loads(GUIDED.read_text())
  if state.get('total_manifest_sha256')!=sha(TOTAL/'scenario_manifest.jsonl') or not isinstance(state.get('position'),int) or not 0<=state['position']<=len(allrows):raise ValueError('guided review state does not match total pool')
  return state
 state={'schema_version':'guided-validation-review-v1','total_manifest_sha256':sha(TOTAL/'scenario_manifest.jsonl'),'position':0,'decisions':[]}
 dump(GUIDED,state);return state

def guided_show(allrows,train,val,open_window):
 state=guided_state(allrows);pos=state['position']
 if pos>=len(allrows):
  stop_preview();print(f'Review complete: {len(train)} training, {len(val)} validation, {len(allrows)} total.');return
 r=allrows[pos];sid=r['scenario_instance_id'];group='validation' if sid in {x['scenario_instance_id'] for x in val} else 'training'
 print(f"Scene {pos+1}/{len(allrows)}: {r['source_scenario_id']} ({sid}); currently {group}; {len(r.get('obstacles',[]))} obstacles.",flush=True)
 if open_window:preview(sid,allrows)

def guided_decide(choice,allrows,train,val):
 state=guided_state(allrows);pos=state['position']
 if pos>=len(allrows):print('Review is already complete.');return
 r=allrows[pos];sid=r['scenario_instance_id'];stop_preview()
 transfer(choice=='select',[sid])
 state['decisions'].append({'scenario_instance_id':sid,'decision':choice});state['position']=pos+1;dump(GUIDED,state)
 allrows,train,val,_=validate();guided_show(allrows,train,val,True)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['status','list','validation','training','restore-all','preview','stop','review','review-status','select','skip']);p.add_argument('items',nargs='*');a=p.parse_args();TOTAL.parent.mkdir(parents=True,exist_ok=True)
 with (TOTAL.parent/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);init();allrows,train,val,split=validate()
  if a.command=='review':guided_show(allrows,train,val,True)
  elif a.command=='review-status':guided_show(allrows,train,val,False)
  elif a.command in ('select','skip'):guided_decide(a.command,allrows,train,val)
  elif a.command=='stop':stop_preview();print('Preview closed.')
  elif a.command=='preview':
   if len(a.items)!=1:raise ValueError('preview requires exactly one scene number or ID')
   preview(a.items[0],allrows)
  elif a.command=='status':print(f'Total: {len(allrows)}; training: {len(train)}; validation: {len(val)}.')
  elif a.command=='list':
   which=a.items[0] if a.items else 'all'
   if which not in ('all','training','validation'):raise ValueError('list accepts all, training, or validation')
   list_scenes(which,allrows,train,val)
  elif a.command=='restore-all':transfer(False,[r['scenario_instance_id'] for r in val])
  else:
   if not a.items:raise ValueError('provide scene number(s), source name(s), or scenario ID(s)')
   transfer(a.command=='validation',a.items)
if __name__=='__main__':
 try:main()
 except (ValueError,OSError,RuntimeError,subprocess.CalledProcessError) as e:print('Pool selection stopped:',e,file=sys.stderr);sys.exit(1)
