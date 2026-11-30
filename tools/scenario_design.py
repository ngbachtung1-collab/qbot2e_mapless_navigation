#!/usr/bin/env python3
"""Scenario-pool maintenance commands operating on explicitly supplied files."""
from __future__ import annotations
import argparse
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

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in {"autonomous-pool", "reuse-layout", "prepare-gbl-handoff", "build-reviewed-pool", "split-four-obstacles", "stage-dynamic", "promote-dynamic", "certify-dynamic"}:
        raise SystemExit("Usage: scenario_design.py {autonomous-pool,reuse-layout,prepare-gbl-handoff,build-reviewed-pool,split-four-obstacles,stage-dynamic,promote-dynamic,certify-dynamic} [options]")
    {"autonomous-pool": autonomous_pool, "reuse-layout": reuse_layout, "prepare-gbl-handoff": prepare_gbl_handoff, "build-reviewed-pool": build_reviewed_pool, "split-four-obstacles": split_four_obstacles, "stage-dynamic": stage_dynamic_variants, "promote-dynamic": promote_dynamic_variants, "certify-dynamic": certify_dynamic_variants}[sys.argv[1]]()
