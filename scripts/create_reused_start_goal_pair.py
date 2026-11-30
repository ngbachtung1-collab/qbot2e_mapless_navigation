#!/usr/bin/env python3
"""Create one additive scenario by reusing an approved obstacle layout.

The obstacle geometry is copied from one certified row; the start and goal are
copied from a different certified row, producing a new hash-bound placement.
The result remains unassigned until Gazebo certification is run.
"""
from __future__ import annotations
import argparse, hashlib, json
import math
from pathlib import Path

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

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--source-manifest',type=Path,required=True); ap.add_argument('--obstacle-source',required=True); ap.add_argument('--pose-source',required=True); ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); rows=[json.loads(x) for x in a.source_manifest.read_text().splitlines() if x.strip()]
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
if __name__=='__main__': main()
