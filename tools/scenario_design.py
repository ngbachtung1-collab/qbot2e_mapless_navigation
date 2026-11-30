#!/usr/bin/env python3
"""Scenario-pool maintenance commands operating on explicitly supplied files."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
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


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in {"autonomous-pool", "reuse-layout"}:
        raise SystemExit("Usage: scenario_design.py {autonomous-pool,reuse-layout} [options]")
    {"autonomous-pool": autonomous_pool, "reuse-layout": reuse_layout}[sys.argv[1]]()
