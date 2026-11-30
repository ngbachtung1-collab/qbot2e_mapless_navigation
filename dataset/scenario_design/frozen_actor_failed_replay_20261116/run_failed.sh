#!/usr/bin/env bash
set -eo pipefail
ROOT=/home/tung/qbot2e_path_planning/src/qbot2e_sim
HERE="$ROOT/dataset/scenario_design/frozen_actor_failed_replay_20261116"
OUT="$ROOT/training_runs/frozen_actor_failed_replay_20261116"
for index in 5 7 8 10 11 12 20 21 22; do
 printf 'Replaying failed validation scene %s\n' "$index"
 timeout --signal=INT --kill-after=15 240 "$HERE/run_trial.sh" "$index" tld3 > "$OUT/scene_${index}.log" 2>&1
 /home/tung/.venv/bin/python - "$HERE/protocol.json" "$OUT" "$index" <<'PY'
import csv,json,sys
from pathlib import Path
ids=json.loads(Path(sys.argv[1]).read_text())['scenario_instance_ids'];root=Path(sys.argv[2]);i=int(sys.argv[3]);p=root/f'{i:02d}_{ids[i-1]}'/'tld3'/'evaluation_metrics.csv';rows=list(csv.DictReader(p.open())) if p.exists() else []
if len(rows)!=1 or rows[0]['outcome'] not in ('success','collision','timeout'):raise SystemExit(f'No verified result for scene {i}; see {p}')
print(f"Scene {i}: {rows[0]['outcome']} ({rows[0]['steps']} steps)",flush=True)
PY
done
