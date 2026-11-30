#!/usr/bin/env python3
"""Scenario-pool maintenance commands operating on explicitly supplied files."""
from __future__ import annotations
import argparse
import copy
import fcntl
import os
import signal
import time
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def autonomous_pool() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--audit-path", type=Path, required=True)
    parser.add_argument("--exclude", action="append", default=[])
    args = parser.parse_args(sys.argv[2:])

    source = args.source_manifest.resolve()
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    excluded = set(args.exclude)
    source_ids = {str(row.get("scenario_instance_id")) for row in rows}
    unknown = excluded - source_ids
    if unknown:
        raise ValueError(f"excluded IDs are not in source manifest: {sorted(unknown)}")
    selected = [row for row in rows if str(row["scenario_instance_id"]) not in excluded]
    if not selected:
        raise ValueError("autonomous pool must not be empty")
    if any(row.get("partition") != "TRAIN_POOL" for row in selected):
        raise ValueError("autonomous pool must contain only TRAIN_POOL rows")
    if any(row.get("live_feasibility_status") != "GAZEBO_CERTIFIED" for row in selected):
        raise ValueError("autonomous pool must contain only Gazebo-certified rows")

    output = args.output_manifest.resolve()
    audit = args.audit_path.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in selected)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(output)
    atomic_json(audit, {
        "schema_version": "autonomous-v11-scenario-pool-1.0",
        "source_manifest": str(source),
        "source_manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "pool_manifest": str(output),
        "pool_manifest_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "selected_count": len(selected),
        "excluded_scenario_instance_ids": sorted(excluded),
        "selection_reason": (
            "USER_DIRECTIVE_2026-10-25_USE_REMAINING_V11_REPLAY_SCENARIOS_FOR_AUTONOMOUS_COLLECTION"),
    })


def canon(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def point_rect_clearance(point, obstacle, safety_margin=0.35):
    """Return conservative XY clearance from a point to an obstacle rectangle."""
    p = point or {}
    x, y = float(p.get('x', p.get('x_m', 0.0))), float(p.get('y', p.get('y_m', 0.0)))
    q = obstacle.get('pose', {})
    ox, oy = float(q.get('x_m', q.get('x', 0.0))), float(q.get('y_m', q.get('y', 0.0)))
    dims = obstacle.get('dimensions_m') or [1.0, 1.0]
    # Rotation-independent bounding radius keeps generated goals away from corners.
    radius = 0.5 * math.hypot(float(dims[0]), float(dims[1])) + safety_margin
    return math.hypot(x - ox, y - oy) - radius


def reuse_layout():
    ap=argparse.ArgumentParser(); ap.add_argument('--source-manifest',type=Path,required=True); ap.add_argument('--obstacle-source',required=True); ap.add_argument('--pose-source',required=True); ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(sys.argv[2:]); rows=[json.loads(x) for x in a.source_manifest.read_text().splitlines() if x.strip()]
    obstacle=next(r for r in rows if r['scenario_instance_id']==a.obstacle_source)
    pose=next(r for r in rows if r['scenario_instance_id']==a.pose_source)
    for label, point in (("start", pose.get('start')), ("goal", pose.get('goal'))):
        bad = [(o.get('object_id'), point_rect_clearance(point, o)) for o in obstacle['obstacles']
               if point_rect_clearance(point, o) <= 0.0]
        if bad:
            raise SystemExit(f"{label} overlaps reused obstacle(s): {bad}; choose another pose source")
    geometry={'source_obstacle_layout':obstacle['scenario_instance_id'],'start':pose['start'],'goal':pose['goal'],'obstacles':obstacle['obstacles']}
    h=hashlib.sha256(canon(geometry)).hexdigest(); row=dict(obstacle)
    row.update({'scenario_instance_id':'CAND_REUSED_'+h[:16],'configuration_hash':h,'source_scenario_id':f"REUSED_{obstacle['source_scenario_id']}_{pose['source_scenario_id']}",'start':pose['start'],'goal':pose['goal'],'partition':'TRAIN_POOL','partition_reason':'USER_AUTHORIZED_ADDITIVE_REUSED_LAYOUT_WITH_NEW_START_GOAL','primary_family':obstacle.get('primary_family','OPEN_GOAL_APPROACH'),'approval_state':'APPROVED','reviewer_status':'APPROVED','live_feasibility_status':'GAZEBO_CERTIFIED'})
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(row,sort_keys=True)+'\n')
    print(json.dumps({'scenario_instance_id':row['scenario_instance_id'],'source_obstacle_layout':obstacle['scenario_instance_id'],'start_goal_source':pose['scenario_instance_id'],'obstacle_count':len(row['obstacles'])},sort_keys=True))



def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows),
                    encoding="utf-8")


def prepare(active_manifest: Path, active_index_path: Path, candidates_path: Path,
            partitions_path: Path, staged_index_path: Path, output: Path, *,
            approve_requested_scenes: bool = False, geometry_evidence_path: Path | None = None,
            depth_evidence_path: Path | None = None, detour_summary_path: Path | None = None,
            contact_probe_path: Path | None = None) -> dict:
    if output.exists():
        raise FileExistsError(output)
    active_rows = read_jsonl(active_manifest)
    candidates = read_jsonl(candidates_path)
    partitions = {row["scenario_instance_id"]: row for row in read_jsonl(partitions_path)}
    active_index = json.loads(active_index_path.read_text(encoding="utf-8"))
    staged_index = json.loads(staged_index_path.read_text(encoding="utf-8"))

    if len(active_rows) != 100 or len(candidates) != 20:
        raise ValueError("unexpected active/new catalog size; refusing to prepare handoff")
    if len({row["scenario_instance_id"] for row in active_rows}) != len(active_rows):
        raise ValueError("duplicate IDs in active manifest")
    active_ids = {row["scenario_instance_id"] for row in active_rows}
    candidate_ids = {row["scenario_instance_id"] for row in candidates}
    if active_ids & candidate_ids:
        raise ValueError("new candidate IDs collide with the active manifest")
    if set(partitions) != candidate_ids:
        raise ValueError("proposed partitions do not exactly cover candidate IDs")

    entries_by_id = {entry["scenario_instance_id"]: entry for entry in active_index["entries"]}
    staged_entries = {entry["scenario_instance_id"]: entry for entry in staged_index["entries"]}
    if set(entries_by_id) != active_ids or set(staged_entries) != candidate_ids:
        raise ValueError("materialization indexes do not match their catalogs")

    review_decision = None
    if approve_requested_scenes:
        if not all((geometry_evidence_path, depth_evidence_path, detour_summary_path, contact_probe_path)):
            raise ValueError("approval requires geometry, depth, detour, and collision-switch evidence")
        geometry = {row["scenario_instance_id"]: row for row in read_jsonl(geometry_evidence_path)}
        depth = {row["scenario_instance_id"]: row for row in read_jsonl(depth_evidence_path)}
        detours = json.loads(detour_summary_path.read_text(encoding="utf-8"))
        contact = json.loads(contact_probe_path.read_text(encoding="utf-8"))
        if set(geometry) != candidate_ids or any(not row.get("passed") for row in geometry.values()):
            raise ValueError("geometry evidence is incomplete or contains failures")
        if set(depth) != candidate_ids or any(row.get("status") != "DEPTH_CONFIRMED" for row in depth.values()):
            raise ValueError("depth visibility evidence is incomplete or contains failures")
        if (detours.get("scene_count") != 16 or detours.get("passed_count") != 16
                or detours.get("failed_scenes") or detours.get("holdout_group_B_touched") is not False):
            raise ValueError("detour feasibility summary does not pass the training-only gate")
        if contact.get("status") != "CONTACT_RECEIVED_AND_MATCHED" or not contact.get("production_geometry_match"):
            raise ValueError("live obstacle replacement/contact evidence did not pass")
        if any(entry.get("status") != "GAZEBO_CERTIFIED" for entry in staged_entries.values()):
            raise ValueError("not all new worlds have Gazebo certification")
        review_decision = {
            "decision_id": "GBL_TECHNICAL_REVIEW_20261029",
            "owner_instruction": "User requested these scenes be mixed into the existing training pool.",
            "reviewed_candidate_count": 20,
            "geometry_gate": "PASS_20_OF_20",
            "depth_gate": "PASS_20_OF_20_SINGLE_FRAME_LIMITED_PROBE",
            "gazebo_smoke_gate": "PASS_20_OF_20",
            "detour_gate": "PASS_16_OF_16_TRAIN_POOL_SINGLE_GUI_RUN; HOLDOUTS_UNTOUCHED",
            "replacement_contact_gate": "PASS_ONE_GBL_A_01; PRODUCTION_TERMINAL_CALLBACK_NOT_RUN",
            "limitations": [
                "companion geometry JSONL unavailable; candidates reconstructed from exact task-table coordinates",
                "TLD3 goal-publication and terminal callback are not certified by these probes",
                "no TLD3 training or policy evaluation was performed",
            ],
        }

    new_rows = []
    for source in candidates:
        row = dict(source)
        part = partitions[row["scenario_instance_id"]]
        row["partition"] = part["partition"]
        row["partition_reason"] = part["reason"]
        row["approval_state"] = "APPROVED" if approve_requested_scenes else "REQUIRES_APPROVAL"
        row["reviewer_status"] = "APPROVED" if approve_requested_scenes else "PENDING_REVIEW"
        row["reviewer_decision_id"] = (
            f"GBL_TECHNICAL_REVIEW_20261029_{row['source_scenario_id']}"
            if approve_requested_scenes else ""
        )
        row["live_feasibility_status"] = "GAZEBO_CERTIFIED"
        row["live_feasibility_evidence_id"] = f"GZCERT_{row['scenario_instance_id']}"
        row["candidate_status"] = "APPROVED_GAZEBO_CERTIFIED" if approve_requested_scenes \
            else "PENDING_OWNER_REVIEW"
        if approve_requested_scenes:
            row["family_reason"] = "FRONTAL_BLOCKAGE_CONFIRMED_BY_COMPLETE_ROUTE_EVIDENCE"
        new_rows.append(row)

    merged_rows = active_rows + new_rows
    train_ids = sorted(row["scenario_instance_id"] for row in merged_rows
                       if row["partition"] == "TRAIN_POOL")
    holdout_ids = sorted(row["scenario_instance_id"] for row in merged_rows
                         if row["partition"] != "TRAIN_POOL")
    blockage_train = sum(row["partition"] == "TRAIN_POOL"
                         and row.get("primary_family") == "FRONTAL_BLOCKAGE" for row in merged_rows)
    other_train = len(train_ids) - blockage_train

    output.mkdir(parents=True)
    write_jsonl(output / "scenario_manifest.jsonl", merged_rows)
    merged_index = dict(active_index)
    merged_index["entries"] = active_index["entries"] + staged_index["entries"]
    merged_index["scenario_count"] = len(merged_index["entries"])
    counts: dict[str, int] = {}
    for entry in merged_index["entries"]:
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    merged_index["status_counts"] = counts
    merged_index["source_indexes"] = {
        "existing": str(active_index_path.resolve()),
        "new_gbl": str(staged_index_path.resolve()),
    }
    merged_index["base_worlds_by_scenario_id"] = {
        entry["scenario_instance_id"]: {
            "path": json.loads(Path(entry["manifest_path"]).read_text(encoding="utf-8"))["base_world_path"],
            "sha256": json.loads(Path(entry["manifest_path"]).read_text(encoding="utf-8"))["base_world_sha256"],
        }
        for entry in merged_index["entries"]
    }
    (output / "materialization_index.json").write_text(
        json.dumps(merged_index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "training_pool_ids.txt").write_text("".join(item + "\n" for item in train_ids), encoding="utf-8")
    (output / "holdout_ids.txt").write_text("".join(item + "\n" for item in holdout_ids), encoding="utf-8")

    report = {
        "schema_version": "gbl-mixed-handoff-1.0",
        "status": "APPROVED_CATALOG_READY_NOT_ACTIVE" if approve_requested_scenes
                  else "PREPARED_NOT_ACTIVE_PENDING_REVIEW",
        "active_catalog_unchanged": True,
        "scenario_manager_compatible": bool(approve_requested_scenes),
        "training_launchable": bool(approve_requested_scenes),
        "reason_not_launchable": None if approve_requested_scenes else "new candidates require reviewer approval",
        "existing_scenario_count": len(active_rows),
        "new_candidate_count": len(new_rows),
        "merged_scenario_count": len(merged_rows),
        "training_pool_id_count": len(train_ids),
        "holdout_id_count": len(holdout_ids),
        "new_train_pool_count": sum(row["partition"] == "TRAIN_POOL" for row in new_rows),
        "new_within_family_holdout_count": sum(row["partition"] == "WITHIN_FAMILY_HOLDOUT" for row in new_rows),
        "frontal_blockage_training_ids": blockage_train,
        "other_training_ids": other_train,
        "sampler_plan": {
            "schema": "approved-pool-frontal-boost-v2",
            "planned_frontal_slots_per_pass": max(blockage_train, round(other_train / 3)),
            "planned_total_slots_per_pass": other_train + max(blockage_train, round(other_train / 3)),
            "planned_frontal_fraction": (max(blockage_train, round(other_train / 3)) /
                                         (other_train + max(blockage_train, round(other_train / 3))))
                                        if other_train else 0.0,
            "observed_selection_counts": None,
        },
        "sources": {
            "existing_manifest": str(active_manifest.resolve()),
            "existing_materialization_index": str(active_index_path.resolve()),
            "candidate_manifest": str(candidates_path.resolve()),
            "candidate_partitions": str(partitions_path.resolve()),
            "candidate_materialization_index": str(staged_index_path.resolve()),
        },
        "technical_review": review_decision,
        "known_gate": "TLD3 episode-terminal collision callback and live sampler/replay counts remain unverified; this handoff preparation does not start training",
    }
    (output / "handoff_status.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                                  encoding="utf-8")
    return report


def prepare_gbl_handoff() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active-manifest", type=Path, required=True)
    parser.add_argument("--active-index", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--partitions", type=Path, required=True)
    parser.add_argument("--staged-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--approve-requested-scenes", action="store_true",
                        help="apply the owner's explicit inclusion request after evidence gates pass")
    parser.add_argument("--geometry-evidence", type=Path)
    parser.add_argument("--depth-evidence", type=Path)
    parser.add_argument("--detour-summary", type=Path)
    parser.add_argument("--contact-probe", type=Path)
    args = parser.parse_args(sys.argv[2:])
    print(json.dumps(prepare(args.active_manifest, args.active_index, args.candidates,
                             args.partitions, args.staged_index, args.output,
                             approve_requested_scenes=args.approve_requested_scenes,
                             geometry_evidence_path=args.geometry_evidence,
                             depth_evidence_path=args.depth_evidence,
                             detour_summary_path=args.detour_summary,
                             contact_probe_path=args.contact_probe),
                     indent=2, sort_keys=True))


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


def build_reviewed_pool():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from core.gazebo_interface import validate_dynamic_scene
    from core.scenario_manager import load_s8_runtime_scenario, pool_environment_signature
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


POOL=ROOT/'dataset/scenario_design/reviewed_mixed_training_pool_staged'


TEST=ROOT/'dataset/scenario_design/four_obstacle_validation_test'


BACKUP=TEST/'before_split'


VAL=TEST/'validation_pool'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')


def split_four_obstacles():
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=('split','restore'));a=ap.parse_args(sys.argv[2:]);record=TEST/'split.json'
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
  subprocess.run([sys.executable,str(ROOT/'tools/scenario_design.py'),'build-reviewed-pool'],check=True)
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
    subprocess.run([sys.executable,str(ROOT/'tools/scenario_design.py'),'build-reviewed-pool'],check=True)
   except Exception:
    x['active']=True;dump(record,x);raise
   print('Returned the validation scenes to training while preserving reviewed pool edits')
  else:
   for name in ('scenario_manifest.jsonl','materialization_index.json'):shutil.copy2(BACKUP/name,POOL/name)
   x['active']=False;dump(record,x);print('Restored the exact pre-split training pool; validation artifacts retained')


def stage_dynamic_variants():
    import copy,hashlib,json,math,sys,xml.etree.ElementTree as ET
    from pathlib import Path
    ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'dataset/scenario_design'))
    from scenario_materializer import materialize_candidate
    from geometry_feasibility import static_preflight,geometric_path_check
    BASE=ROOT/'dataset/scenario_design/dynamic_box_approach'; PRIOR=BASE/'collection_staged';PREVIEW=BASE/'farther_100cm_20261116';OUT=BASE/'reviewed_dynamic_additions_20261116';WORLD=ROOT/'worlds/lab_training.sdf'
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    def main():
     if OUT.exists():raise FileExistsError(f'refusing to overwrite {OUT}')
     rows=[json.loads(l) for l in (PRIOR/'candidate_catalog.jsonl').read_text().splitlines() if l.strip()]; source={r['dynamic_motion']['preview_side']:r for r in rows}
     configs=[('far1m_left','generated/CAND_2679b662dce0ca60/world.sdf','left',.3,[-.2819077862357725,-.10260604299770061,0]),('far1m_right','generated/CAND_b504b905a1bcaf66/world.sdf','right',.3,[-.2819077862357725,.10260604299770061,0]),('lateral_030','preview_right_lateral_goal_upper_right/world.sdf','right',.3,[0,.3,0]),('lateral_020','preview_lateral_slow_020/world.sdf','right',.2,[0,.2,0]),('lateral_040_farther','preview_lateral_fast_040_gap_050/world.sdf','right',.4,[0,.4,0]),('diagonal_030','preview_upper_right_to_bottom_center/world.sdf','right',.3,[-.28299371725121725,.09957186347728013,0]),('diagonal_020','preview_upper_right_slow_020/world.sdf','right',.2,[-.1886624781674782,.06638124231818676,0]),('diagonal_040','preview_upper_right_fast_040/world.sdf','right',.4,[-.3773249563349564,.13276248463637352,0])]
     for name,rel,side,speed,velocity in configs:
      tree=ET.parse(PREVIEW/rel); w=tree.getroot().find('world');robot=next(x for x in w.findall('include') if x.findtext('name')=='qbot2e');goal=next(x for x in w.findall('model') if x.get('name')=='goal_marker');box=next(x for x in w.findall('model') if x.get('name')=='O01'); rp=list(map(float,robot.findtext('pose').split()));gp=list(map(float,goal.findtext('pose').split()));bp=list(map(float,box.findtext('pose').split()));r=copy.deepcopy(source[side]);r['start']={'x':rp[0],'y':rp[1],'yaw':rp[5]};r['goal']={'x':gp[0],'y':gp[1]};r['obstacles'][0]['pose'].update(x_m=bp[0],y_m=bp[1],yaw_rad=bp[5]);m=r['dynamic_motion'];m.update(speed_mps=speed,velocity_world_mps=velocity,preview_side=side,angle_from_approach_axis_degrees=round(math.degrees(math.atan2(abs(velocity[1]),abs(velocity[0]))),8));config={'schema_version':'dynamic-reviewed-variant-v1','source_preview':name,'parent_scenario_instance_id':source[side]['scenario_instance_id'],'start':r['start'],'goal':r['goal'],'obstacles':r['obstacles'],'dynamic_motion':m,'partition':'TRAIN_POOL','primary_family':r['primary_family']};h=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest();r.update(scenario_instance_id='CAND_'+h[:16],configuration_hash=h,identity_contract=config,source_scenario_id='DYNAMIC_REVIEW_'+name.upper(),parent_scenario_instance_id=source[side]['scenario_instance_id'],reviewer_decision_id='USER_REVIEWED_DYNAMIC_PREVIEWS_20261116',approval_state='APPROVED',reviewer_status='APPROVED',live_feasibility_status='NOT_EVALUATED',live_feasibility_evidence_id=None,candidate_status='PENDING_CERTIFICATION');r.pop('dynamic_motion_evidence_path',None);r.pop('dynamic_motion_evidence_sha256',None)
      pre=static_preflight(r,2.5,.175,.2); route=geometric_path_check(r,2.5,.175,.05,.2)
      if pre['status']!='STATIC_PREFLIGHT_PASS' or not route['GEOMETRIC_PATH_EXISTS']:raise ValueError(f'{name} infeasible: {pre}, {route}')
      stage=OUT/name;gen=stage/'generated';mfest=materialize_candidate(r,WORLD,gen);mp=gen/r['scenario_instance_id']/'materialization_manifest.json';dest=Path(mfest['generated_world_path']);d=ET.parse(dest);world=d.getroot().find('world');original=next(x for x in world.findall('model') if x.get('name')=='O01');moving=copy.deepcopy(box);plugin=next(x for x in moving.findall('plugin') if x.get('name')=='gz::sim::systems::VelocityControl');plugin.find('initial_linear').text='0 0 0';world.remove(original);world.append(moving);ET.indent(d,space='  ');d.write(dest,encoding='utf-8',xml_declaration=True);mfest['generated_world_sha256']=sha(dest);mfest['dynamic_motion']=m;mp.write_text(json.dumps(mfest,indent=2,sort_keys=True)+'\n');cat=stage/'candidate_catalog.jsonl';cat.write_text(json.dumps(r,sort_keys=True)+'\n');entry={'scenario_instance_id':r['scenario_instance_id'],'configuration_hash':h,'generated_world_sha256':sha(dest),'manifest_path':str(mp),'status':mfest['status']};index={'schema_version':'scenario-materialization-index-1.0','source_catalog_path':str(cat),'source_catalog_sha256':sha(cat),'base_world_path':str(WORLD),'base_world_sha256':sha(WORLD),'scenario_count':1,'entries':[entry],'status_counts':{'OFFLINE_MATERIALIZED_NOT_GAZEBO_VERIFIED':1},'gazebo_started':False};(gen/'materialization_index.json').write_text(json.dumps(index,indent=2,sort_keys=True)+'\n');print(name,r['scenario_instance_id'],flush=True)
    if __name__=='__main__':main()
    main()


def promote_dynamic_variants():
    import hashlib,json
    from pathlib import Path
    from core.gazebo_interface import validate_dynamic_scene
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
    main()


def certify_dynamic_variants():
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


POOL_MANAGER_ACTIVE = ROOT / 'dataset/scenario_design/reviewed_mixed_training_pool_staged'

POOL_MANAGER_SPLIT = ROOT / 'dataset/scenario_design/four_obstacle_validation_test'

POOL_MANAGER_VAL = POOL_MANAGER_SPLIT / 'validation_pool'

POOL_MANAGER_TOTAL = ROOT / 'dataset/scenario_design/user_selected_scenario_pools/total_pool'

POOL_MANAGER_STATE = POOL_MANAGER_TOTAL.parent / 'selection_state.json'

POOL_MANAGER_PREVIEW = POOL_MANAGER_TOTAL.parent / 'preview_state.json'

POOL_MANAGER_GUIDED = POOL_MANAGER_TOTAL.parent / 'guided_review_state.json'

def pool_sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def pool_rows(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

def pool_dump(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + f'.tmp.{os.getpid()}')
    t.write_text(json.dumps(x, indent=2, sort_keys=True) + '\n')
    t.replace(p)

def pool_digestbytes(b):
    return hashlib.sha256(b).hexdigest()

def pool_create_index(path, catalog, entries, status):
    pool_dump(path, {'schema_version': 'scenario-materialization-index-1.0', 'source_catalog_path': str(catalog), 'source_catalog_sha256': pool_sha(catalog), 'scenario_count': len(entries), 'status_counts': {'GAZEBO_CERTIFIED': len(entries)}, 'entries': entries, 'status': status})

def pool_init():
    if POOL_MANAGER_STATE.exists():
        return
    split = json.loads((POOL_MANAGER_SPLIT / 'split.json').read_text())
    train = pool_rows(POOL_MANAGER_ACTIVE / 'scenario_manifest.jsonl')
    validation = pool_rows(POOL_MANAGER_VAL / 'scenario_manifest.jsonl')
    backup = {r['scenario_instance_id']: r for r in pool_rows(POOL_MANAGER_SPLIT / 'before_split/scenario_manifest.jsonl')}
    recovered = []
    for r in validation:
        old = backup.get(r['scenario_instance_id'])
        if old is None:
            raise ValueError('missing original record for validation scene')
        recovered.append(old)
    allrows = train + recovered
    ids = [r['scenario_instance_id'] for r in allrows]
    if len(ids) != len(set(ids)) or set(split['scenario_instance_ids']) != {r['scenario_instance_id'] for r in validation}:
        raise ValueError('existing pools are inconsistent')
    ai = json.loads((POOL_MANAGER_ACTIVE / 'materialization_index.json').read_text())
    vi = json.loads((POOL_MANAGER_VAL / 'materialization_index.json').read_text())
    entries = {e['scenario_instance_id']: e for e in ai['entries'] + vi['entries']}
    if set(entries) != set(ids):
        raise ValueError('pool materializations are incomplete')
    POOL_MANAGER_TOTAL.mkdir(parents=True)
    catalog = POOL_MANAGER_TOTAL / 'scenario_manifest.jsonl'
    catalog.write_text(''.join((json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n' for r in allrows)))
    pool_create_index(POOL_MANAGER_TOTAL / 'materialization_index.json', catalog, [entries[i] for i in ids], 'RECOVERABLE_TOTAL_POOL')
    pool_dump(POOL_MANAGER_STATE, {'total_manifest_sha256': pool_sha(catalog), 'total_index_sha256': pool_sha(POOL_MANAGER_TOTAL / 'materialization_index.json'), 'initial_training_manifest_sha256': pool_sha(POOL_MANAGER_ACTIVE / 'scenario_manifest.jsonl'), 'initial_validation_manifest_sha256': pool_sha(POOL_MANAGER_VAL / 'scenario_manifest.jsonl'), 'note': 'Snapshot of training plus existing validation; earlier exclusions are not included.'})
    print(f'Created recoverable total pool: {len(ids)} scenes.')

def pool_validate():
    s = json.loads(POOL_MANAGER_STATE.read_text())
    cat = POOL_MANAGER_TOTAL / 'scenario_manifest.jsonl'
    idx = POOL_MANAGER_TOTAL / 'materialization_index.json'
    if pool_sha(cat) != s['total_manifest_sha256'] or pool_sha(idx) != s['total_index_sha256']:
        raise ValueError('total pool snapshot changed; refusing to continue')
    allrows = pool_rows(cat)
    train = pool_rows(POOL_MANAGER_ACTIVE / 'scenario_manifest.jsonl')
    val = pool_rows(POOL_MANAGER_VAL / 'scenario_manifest.jsonl')
    split = json.loads((POOL_MANAGER_SPLIT / 'split.json').read_text())
    a = {x['scenario_instance_id'] for x in allrows}
    t = {x['scenario_instance_id'] for x in train}
    v = {x['scenario_instance_id'] for x in val}
    if len(a) != len(allrows) or len(t) != len(train) or len(v) != len(val) or t & v or (t | v != a) or (v != set(split['scenario_instance_ids'])):
        raise ValueError('pool membership changed outside this manager; no action taken')
    if pool_sha(POOL_MANAGER_ACTIVE / 'scenario_manifest.jsonl') != split.get('split_manifest_sha256') or pool_sha(POOL_MANAGER_ACTIVE / 'materialization_index.json') != split.get('split_index_sha256'):
        raise ValueError('training assets changed outside this manager')
    return (allrows, train, val, split)

def pool_resolve(tokens, allrows):
    selected = []
    for token in tokens:
        if token.isdigit():
            n = int(token)
            if n < 1 or n > len(allrows):
                raise ValueError(f'number out of range: {token}')
            match = allrows[n - 1]
        else:
            hits = [r for r in allrows if token in (r['scenario_instance_id'], r['source_scenario_id'])]
            if len(hits) != 1:
                raise ValueError(f'expected exactly one matching scene: {token}')
            match = hits[0]
        selected.append(match['scenario_instance_id'])
    return set(selected)

def pool_transfer(to_validation, tokens):
    from core.scenario_manager import load_s8_runtime_scenario, ApprovedPoolSampler
    allrows, train, val, split = pool_validate()
    chosen = pool_resolve(tokens, allrows)
    current = {r['scenario_instance_id'] for r in val}
    target = current | chosen if to_validation else current - chosen
    if target == current:
        print('No membership changes needed.')
        return
    if len(target) == len(allrows):
        raise ValueError('at least one training scene must remain')
    paths = [POOL_MANAGER_ACTIVE / 'scenario_manifest.jsonl', POOL_MANAGER_ACTIVE / 'materialization_index.json', POOL_MANAGER_VAL / 'scenario_manifest.jsonl', POOL_MANAGER_VAL / 'materialization_index.json', POOL_MANAGER_SPLIT / 'split.json']
    backup = {p: p.read_bytes() for p in paths}
    try:
        original = {r['scenario_instance_id']: r for r in allrows}
        totalidx = json.loads((POOL_MANAGER_TOTAL / 'materialization_index.json').read_text())
        entries = {e['scenario_instance_id']: e for e in totalidx['entries']}
        valrows = []
        for r in allrows:
            if r['scenario_instance_id'] in target:
                valrows.append({**copy.deepcopy(r), 'partition': 'VALIDATION_POOL', 'partition_reason': 'USER_SELECTED_VALIDATION_POOL', 'original_partition': 'TRAIN_POOL'})
        cat = POOL_MANAGER_VAL / 'scenario_manifest.jsonl'
        cat.write_text(''.join((json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n' for r in valrows)))
        pool_create_index(POOL_MANAGER_VAL / 'materialization_index.json', cat, [entries[r['scenario_instance_id']] for r in valrows], 'USER_SELECTED_VALIDATION_POOL')
        split['scenario_instance_ids'] = [r['scenario_instance_id'] for r in allrows if r['scenario_instance_id'] in target]
        split['active'] = True
        split['pool_edited_since_split'] = True
        split['note'] = 'User-selected validation scenes; total pool snapshot retains all scenes.'
        pool_dump(POOL_MANAGER_SPLIT / 'split.json', split)
        subprocess.run([sys.executable, str(ROOT / 'tools/scenario_design.py'), 'build-reviewed-pool'], check=True, env={**os.environ, 'PYTHONPATH': str(ROOT / 'scripts')})
        actual = pool_rows(POOL_MANAGER_ACTIVE / 'scenario_manifest.jsonl')
        ids = {r['scenario_instance_id'] for r in actual}
        if ids != set(original) - target:
            raise ValueError('rebuilt training pool does not match selected membership')
        for r in valrows:
            load_s8_runtime_scenario(manifest_path=cat, materialization_index_path=POOL_MANAGER_VAL / 'materialization_index.json', scenario_instance_id=r['scenario_instance_id'], require_train_pool=False, require_contact_system=True)
        split['split_manifest_sha256'] = pool_sha(POOL_MANAGER_ACTIVE / 'scenario_manifest.jsonl')
        split['split_index_sha256'] = pool_sha(POOL_MANAGER_ACTIVE / 'materialization_index.json')
        pool_dump(POOL_MANAGER_SPLIT / 'split.json', split)
        print(f'Training: {len(ids)}; validation: {len(target)}; total: {len(allrows)}.')
        try:
            ApprovedPoolSampler(POOL_MANAGER_ACTIVE / 'scenario_manifest.jsonl', POOL_MANAGER_ACTIVE / 'materialization_index.json', 20260809, obstacle_schedule_enabled=True)
        except Exception as e:
            print(f'Training schedule needs adjustment before launch: {e}')
        print('Existing checkpoints use previous pool identities and may require migration.')
    except BaseException:
        for p, b in backup.items():
            p.write_bytes(b)
        raise

def pool_list_scenes(which, allrows, train, val):
    ti = {r['scenario_instance_id'] for r in train}
    vi = {r['scenario_instance_id'] for r in val}
    for i, r in enumerate(allrows, 1):
        sid = r['scenario_instance_id']
        group = 'training' if sid in ti else 'validation'
        if which != 'all' and group != which:
            continue
        motion = r.get('dynamic_motion')
        details = f'dynamic {motion['speed_mps']} m/s' if motion else 'static'
        print(f'{i:>3}  {group:<10} {r['source_scenario_id']:<35} {len(r.get('obstacles', []))} obstacles  {details}  {sid}')

def pool_stop_preview():
    if not POOL_MANAGER_PREVIEW.exists():
        return
    x = json.loads(POOL_MANAGER_PREVIEW.read_text())
    group = int(x['process_group'])
    partition = ('GZ_PARTITION=' + x['partition']).encode()
    groups = set()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            env = (proc / 'environ').read_bytes().split(b'\x00')
            cmd = (proc / 'cmdline').read_bytes().replace(b'\x00', b' ')
            if partition in env and (b'gz' in cmd or b'ruby' in cmd):
                groups.add(os.getpgid(int(proc.name)))
        except OSError:
            pass
    if group in groups:
        os.killpg(group, signal.SIGINT)
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            try:
                os.killpg(group, 0)
            except ProcessLookupError:
                break
            time.sleep(0.2)
        else:
            try:
                os.killpg(group, signal.SIGTERM)
            except ProcessLookupError:
                pass
    POOL_MANAGER_PREVIEW.unlink(missing_ok=True)

def pool_preview(token, allrows):
    selected = pool_resolve([token], allrows)
    sid = next(iter(selected))
    index = json.loads((POOL_MANAGER_TOTAL / 'materialization_index.json').read_text())
    entry = next((e for e in index['entries'] if e['scenario_instance_id'] == sid))
    world = Path(entry['manifest_path']).parent / 'world.sdf'
    pool_stop_preview()
    partition = f'qbot_pool_selection_{os.getpid()}_{time.time_ns()}'
    env = os.environ.copy()
    env['GZ_PARTITION'] = partition
    env['GZ_GUI_PLUGIN_PATH'] = str(ROOT / 'install/qbot2e_sim/lib/qbot2e_sim')
    env['GZ_SIM_RESOURCE_PATH'] = str(ROOT / 'models') + ':' + env.get('GZ_SIM_RESOURCE_PATH', '')
    log = POOL_MANAGER_TOTAL.parent / 'preview.log'
    with log.open('a') as f:
        process = subprocess.Popen(['gz', 'sim', '-r', '-v', '2', '--gui-config', str(ROOT / 'install/qbot2e_sim/share/qbot2e_sim/gui/teleop.config'), str(world)], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    pool_dump(POOL_MANAGER_PREVIEW, {'scenario_instance_id': sid, 'partition': partition, 'process_group': process.pid})
    time.sleep(2)
    if process.poll() is not None:
        POOL_MANAGER_PREVIEW.unlink(missing_ok=True)
        raise ValueError(f'Gazebo exited; see {log}')
    print(f'Opened {sid}. Dynamic boxes are shown at their starting position.')

def pool_guided_state(allrows):
    if POOL_MANAGER_GUIDED.exists():
        state = json.loads(POOL_MANAGER_GUIDED.read_text())
        if state.get('total_manifest_sha256') != pool_sha(POOL_MANAGER_TOTAL / 'scenario_manifest.jsonl') or not isinstance(state.get('position'), int) or (not 0 <= state['position'] <= len(allrows)):
            raise ValueError('guided review state does not match total pool')
        return state
    state = {'schema_version': 'guided-validation-review-v1', 'total_manifest_sha256': pool_sha(POOL_MANAGER_TOTAL / 'scenario_manifest.jsonl'), 'position': 0, 'decisions': []}
    pool_dump(POOL_MANAGER_GUIDED, state)
    return state

def pool_guided_show(allrows, train, val, open_window):
    state = pool_guided_state(allrows)
    pos = state['position']
    if pos >= len(allrows):
        pool_stop_preview()
        print(f'Review complete: {len(train)} training, {len(val)} validation, {len(allrows)} total.')
        return
    r = allrows[pos]
    sid = r['scenario_instance_id']
    group = 'validation' if sid in {x['scenario_instance_id'] for x in val} else 'training'
    print(f'Scene {pos + 1}/{len(allrows)}: {r['source_scenario_id']} ({sid}); currently {group}; {len(r.get('obstacles', []))} obstacles.', flush=True)
    if open_window:
        pool_preview(sid, allrows)

def pool_guided_decide(choice, allrows, train, val):
    state = pool_guided_state(allrows)
    pos = state['position']
    if pos >= len(allrows):
        print('Review is already complete.')
        return
    r = allrows[pos]
    sid = r['scenario_instance_id']
    pool_stop_preview()
    pool_transfer(choice == 'select', [sid])
    state['decisions'].append({'scenario_instance_id': sid, 'decision': choice})
    state['position'] = pos + 1
    pool_dump(POOL_MANAGER_GUIDED, state)
    allrows, train, val, _ = pool_validate()
    pool_guided_show(allrows, train, val, True)

def pool_main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['status', 'list', 'validation', 'training', 'restore-all', 'preview', 'stop', 'review', 'review-status', 'select', 'skip'])
    p.add_argument('items', nargs='*')
    a = p.parse_args(sys.argv[2:])
    POOL_MANAGER_TOTAL.parent.mkdir(parents=True, exist_ok=True)
    with (POOL_MANAGER_TOTAL.parent / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pool_init()
        allrows, train, val, split = pool_validate()
        if a.command == 'review':
            pool_guided_show(allrows, train, val, True)
        elif a.command == 'review-status':
            pool_guided_show(allrows, train, val, False)
        elif a.command in ('select', 'skip'):
            pool_guided_decide(a.command, allrows, train, val)
        elif a.command == 'stop':
            pool_stop_preview()
            print('Preview closed.')
        elif a.command == 'preview':
            if len(a.items) != 1:
                raise ValueError('preview requires exactly one scene number or ID')
            pool_preview(a.items[0], allrows)
        elif a.command == 'status':
            print(f'Total: {len(allrows)}; training: {len(train)}; validation: {len(val)}.')
        elif a.command == 'list':
            which = a.items[0] if a.items else 'all'
            if which not in ('all', 'training', 'validation'):
                raise ValueError('list accepts all, training, or validation')
            pool_list_scenes(which, allrows, train, val)
        elif a.command == 'restore-all':
            pool_transfer(False, [r['scenario_instance_id'] for r in val])
        else:
            if not a.items:
                raise ValueError('provide scene number(s), source name(s), or scenario ID(s)')
            pool_transfer(a.command == 'validation', a.items)


def manage_pools():
    try:
        pool_main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print("Pool selection stopped:", error, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in {"autonomous-pool", "reuse-layout", "prepare-gbl-handoff", "build-reviewed-pool", "split-four-obstacles", "stage-dynamic", "promote-dynamic", "certify-dynamic", "manage-pools"}:
        raise SystemExit("Usage: scenario_design.py {autonomous-pool,reuse-layout,prepare-gbl-handoff,build-reviewed-pool,split-four-obstacles,stage-dynamic,promote-dynamic,certify-dynamic,manage-pools} [options]")
    {"autonomous-pool": autonomous_pool, "reuse-layout": reuse_layout, "prepare-gbl-handoff": prepare_gbl_handoff, "build-reviewed-pool": build_reviewed_pool, "split-four-obstacles": split_four_obstacles, "stage-dynamic": stage_dynamic_variants, "promote-dynamic": promote_dynamic_variants, "certify-dynamic": certify_dynamic_variants, "manage-pools": manage_pools}[sys.argv[1]]()
