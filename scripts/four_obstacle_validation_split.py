#!/usr/bin/env python3
"""Reversible temporary split of four-obstacle scenes from the active pool."""
import argparse, hashlib, json, shutil, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
POOL=ROOT/'dataset/scenario_design/reviewed_mixed_training_pool_staged'
TEST=ROOT/'dataset/scenario_design/four_obstacle_validation_test'
BACKUP=TEST/'before_split'
VAL=TEST/'validation_pool'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=('split','restore'));a=ap.parse_args();record=TEST/'split.json'
 if a.action=='split':
  if record.exists():raise SystemExit('split record already exists; do not overwrite')
  rows=[json.loads(l) for l in (POOL/'scenario_manifest.jsonl').read_text().splitlines() if l.strip()];chosen=[r for r in rows if r.get('partition')=='TRAIN_POOL' and len(r.get('obstacles',[]))==4]
  if not chosen:raise SystemExit('no four-obstacle training scenes found')
  index=json.loads((POOL/'materialization_index.json').read_text()); entries={e['scenario_instance_id']:e for e in index['entries']}; ids=[r['scenario_instance_id'] for r in chosen]
  if any(i not in entries for i in ids):raise SystemExit('missing materializations')
  BACKUP.mkdir(parents=True); VAL.mkdir(parents=True)
  for name in ('scenario_manifest.jsonl','materialization_index.json'):shutil.copy2(POOL/name,BACKUP/name)
  serial=''.join(json.dumps({**r,'partition':'VALIDATION_POOL','partition_reason':'TEMPORARY_FOUR_OBSTACLE_VALIDATION_TEST','original_partition':'TRAIN_POOL'},sort_keys=True,separators=(',',':'))+'\n' for r in chosen)
  (VAL/'scenario_manifest.jsonl').write_text(serial)
  dump(VAL/'materialization_index.json',{'schema_version':'scenario-materialization-index-1.0','source_catalog_path':str(VAL/'scenario_manifest.jsonl'),'source_catalog_sha256':sha(VAL/'scenario_manifest.jsonl'),'scenario_count':len(ids),'status_counts':{'GAZEBO_CERTIFIED':len(ids)},'entries':[entries[i] for i in ids],'status':'TEMPORARY_VALIDATION_ASSETS'})
  dump(record,{'active':True,'scenario_instance_ids':ids,'backup_manifest_sha256':sha(BACKUP/'scenario_manifest.jsonl'),'backup_index_sha256':sha(BACKUP/'materialization_index.json'),'note':'Temporary user-requested split; validation membership is new and does not imply statistical independence from prior training.'})
  subprocess.run([sys.executable,str(ROOT/'scripts/build_reviewed_mixed_training_pool.py')],check=True)
  x=json.loads(record.read_text());x['split_manifest_sha256']=sha(POOL/'scenario_manifest.jsonl');x['split_index_sha256']=sha(POOL/'materialization_index.json');dump(record,x)
  print(f'Separated {len(ids)} scenes into {VAL}; backup: {BACKUP}')
 else:
  x=json.loads(record.read_text())
  if not x.get('active'):raise SystemExit('split already restored')
  if sha(POOL/'scenario_manifest.jsonl')!=x['split_manifest_sha256'] or sha(POOL/'materialization_index.json')!=x['split_index_sha256']:raise SystemExit('active pool changed since split; refusing to overwrite subsequent changes')
  if sha(BACKUP/'scenario_manifest.jsonl')!=x['backup_manifest_sha256'] or sha(BACKUP/'materialization_index.json')!=x['backup_index_sha256']:raise SystemExit('backup hash mismatch')
  if x.get('pool_edited_since_split'):
   x['active']=False;dump(record,x)
   try:
    subprocess.run([sys.executable,str(ROOT/'scripts/build_reviewed_mixed_training_pool.py')],check=True)
   except Exception:
    x['active']=True;dump(record,x);raise
   print('Returned the validation scenes to training while preserving reviewed pool edits')
  else:
   for name in ('scenario_manifest.jsonl','materialization_index.json'):shutil.copy2(BACKUP/name,POOL/name)
   x['active']=False;dump(record,x);print('Restored the exact pre-split training pool; validation artifacts retained')
if __name__=='__main__':main()
