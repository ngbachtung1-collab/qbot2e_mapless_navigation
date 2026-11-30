#!/usr/bin/env bash
set -eo pipefail
ROOT=/home/tung/qbot2e_path_planning/src/qbot2e_sim
HERE="$ROOT/dataset/scenario_design/frozen_actor_validation_episode1080"
OUT="$ROOT/training_runs/frozen_actor_validation_episode1080"
count=$(/home/tung/.venv/bin/python -c 'import json,sys;print(len(json.load(open(sys.argv[1]))["scenario_instance_ids"]))' "$HERE/protocol.json")
start=${1:-1}
if ! [[ "$start" =~ ^[0-9]+$ ]] || (( start < 1 || start > count )); then echo "Invalid starting scene: $start" >&2; exit 1; fi
for ((index=start; index<=count; index++)); do
 printf 'Starting frozen actor validation scene %s of %s\n' "$index" "$count"
 timeout --signal=INT --kill-after=15 240 "$HERE/run_trial.sh" "$index" tld3 > "$OUT/scene_${index}.log" 2>&1
 /home/tung/.venv/bin/python - "$HERE/protocol.json" "$OUT" "$index" <<'PY'
import csv,json,sys
from pathlib import Path
protocol=Path(sys.argv[1]);root=Path(sys.argv[2]);index=int(sys.argv[3]);ids=json.loads(protocol.read_text())['scenario_instance_ids'];scene=ids[index-1];path=root/f'{index:02d}_{scene}'/'tld3'/'evaluation_metrics.csv';rows=list(csv.DictReader(path.open())) if path.exists() else []
if len(rows)!=1 or rows[0].get('outcome') not in {'success','collision','timeout'}:raise SystemExit(f'No verified terminal result for scene {index}; inspect {path}')
print(f"Actor {index}/{len(ids)}: {rows[0]['outcome']}, {rows[0]['steps']} steps",flush=True)
PY
done
