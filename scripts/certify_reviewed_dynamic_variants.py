#!/usr/bin/env python3
"""Certify reviewed moving-box variants sequentially using existing Gazebo checks."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'dataset/scenario_design/dynamic_box_approach/reviewed_dynamic_additions_20261116'
sys.path.insert(0,str(ROOT/'dataset/scenario_design'));sys.path.insert(0,str(ROOT/'scripts'))
from certify_staged_catalog import certify_staged_catalog
for name in ('far1m_left','far1m_right','lateral_030','lateral_020','lateral_040_farther','diagonal_030','diagonal_020','diagonal_040'):
 stage=BASE/name;record=json.loads((stage/'candidate_catalog.jsonl').read_text().strip());print('CHECK',name,flush=True);result=certify_staged_catalog(stage/'generated',ROOT/'models',max_scenes=1,partition_prefix='qbot_dynamic_review_cert')
 if result['failures'] or result['remaining']:raise RuntimeError(f'Gazebo scene verification failed: {name}: {result}')
 evidence=stage/'generated'/record['scenario_instance_id']/'dynamic_motion_evidence.json'
 if evidence.exists():
  d=json.loads(evidence.read_text())
  if d.get('status')=='PASS_REAL' and d.get('scenario_instance_id')==record['scenario_instance_id']:print('REUSE',name,flush=True);continue
 code='from pathlib import Path; import sys,certify_collection_motion as c; c.STAGED=Path(sys.argv[1]); side=sys.argv[2];sys.argv=["certify_collection_motion","--side",side];c.main()'
 subprocess.run([sys.executable,'-c',code,str(stage),record['dynamic_motion']['preview_side']],check=True)
 print('VERIFIED',name,flush=True)
