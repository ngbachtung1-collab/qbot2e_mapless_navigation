#!/usr/bin/env bash
set -eo pipefail
ROOT=/home/tung/qbot2e_path_planning/src/qbot2e_sim
HERE="$ROOT/dataset/scenario_design/train_pool_comparison_20261112"
OUT="$ROOT/training_runs/frozen_actor_comparison_20261112"
for index in {3..10}; do
  printf 'Starting APF scene %s of 10\n' "$index"
  "$HERE/run_trial.sh" "$index" apf > "$OUT/apf_scene_${index}.log" 2>&1
  /home/tung/.venv/bin/python - "$OUT" "$index" <<'PY'
import csv,json,sys
from pathlib import Path
root=Path(sys.argv[1]); index=int(sys.argv[2]); scene=json.loads((root/'scenarios.json').read_text())['scenario_instance_ids'][index-1]; path=root/f'{index:02d}_{scene}'/'apf'/'evaluation_metrics.csv'
rows=list(csv.DictReader(path.open())) if path.exists() else []
if len(rows)!=1 or rows[0].get('outcome') not in {'success','collision','timeout'}:
 raise SystemExit(f'No verified terminal result for scene {index}; inspect {path}')
print(f"APF scene {index}: {rows[0]['outcome']}, {rows[0]['steps']} steps",flush=True)
PY
done
