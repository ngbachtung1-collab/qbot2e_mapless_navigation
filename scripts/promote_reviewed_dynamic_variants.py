#!/usr/bin/env python3
"""Bind eight reviewed dynamic variants to verified Gazebo evidence."""
import hashlib,json
from pathlib import Path
from dynamic_obstacle_evidence import validate_dynamic_scene
from core.scenario_manager import load_s8_runtime_scenario
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'dataset/scenario_design/dynamic_box_approach/reviewed_dynamic_additions_20261116';OUT=BASE/'handoff'; names=('far1m_left','far1m_right','lateral_030','lateral_020','lateral_040_farther','diagonal_030','diagonal_020','diagonal_040')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if OUT.exists():raise FileExistsError(f'refusing to overwrite {OUT}')
 records=[];entries=[]
 for name in names:
  stage=BASE/name;row=json.loads((stage/'candidate_catalog.jsonl').read_text().strip());idx=json.loads((stage/'generated/materialization_index.json').read_text());entry=idx['entries'][0];manifest=json.loads(Path(entry['manifest_path']).read_text());e=Path(entry['manifest_path']).parent/'dynamic_motion_evidence.json';gazebo=Path(manifest['gazebo_evidence_path']);row.update(live_feasibility_status='GAZEBO_CERTIFIED',live_feasibility_evidence_id='GZCERT_'+sha(gazebo)[:20],dynamic_motion_evidence_path=str(e),dynamic_motion_evidence_sha256=sha(e),candidate_status='REVIEWED_DYNAMIC_TRAINING_READY');validate_dynamic_scene(row,entry,Path(manifest['generated_world_path']));records.append(row);entries.append(entry)
 OUT.mkdir();cat=OUT/'scenario_manifest.jsonl';cat.write_text(''.join(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n' for r in records));index=OUT/'materialization_index.json';index.write_text(json.dumps({'schema_version':'scenario-materialization-index-1.0','source_catalog_path':str(cat),'source_catalog_sha256':sha(cat),'scenario_count':len(entries),'entries':entries,'status_counts':{'GAZEBO_CERTIFIED':len(entries)},'status':'REVIEWED_DYNAMIC_VERIFIED'},indent=2,sort_keys=True)+'\n')
 for r in records:load_s8_runtime_scenario(manifest_path=cat,materialization_index_path=index,scenario_instance_id=r['scenario_instance_id'],require_contact_system=True)
 print('Promoted',len(records),'verified dynamic scenes to',OUT)
if __name__=='__main__':main()
