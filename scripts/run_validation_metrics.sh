#!/usr/bin/env bash
# Run one controller over the selected validation pool, preserving each trial.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
here="$root/dataset/scenario_design/apf_selected_validation_20261116"
controller="${1:-}"
checkpoint="${2:-}"
output="${3:-}"
start="${4:-1}"
if [[ ! "$controller" =~ ^(apf|tld3)$ || ! -f "$checkpoint" || -z "$output" ]]; then
  echo "Usage: $0 apf|tld3 CHECKPOINT NEW_OUTPUT_DIRECTORY [START_SCENE]" >&2
  exit 2
fi
if [[ -e "$output" ]]; then
  echo "Output already exists; choose a new directory: $output" >&2
  exit 1
fi
mkdir -p "$output"
output="$(cd -- "$output" && pwd)"
checkpoint="$(realpath -- "$checkpoint")"
export QBOT_VALIDATION_OUTPUT="$output" QBOT_VALIDATION_CHECKPOINT="$checkpoint"
source /home/tung/.venv/bin/activate
set +u
source /home/tung/qbot2e_path_planning/install/setup.bash
set -u
count="$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["scenario_instance_ids"]))' "$here/protocol.json")"
if [[ ! "$start" =~ ^[0-9]+$ ]] || (( start < 1 || start > count )); then
  echo "Start scene must be between 1 and $count" >&2
  exit 2
fi
for ((index=start; index<=count; index++)); do
  echo "Validating $controller: scene $index of $count"
  "$here/run_trial.sh" "$index" "$controller" > "$output/scene_${index}.log" 2>&1
  scene="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["scenario_instance_ids"][int(sys.argv[2])-1])' "$here/protocol.json" "$index")"
  printf -v prefix '%02d_%s' "$index" "$scene"
  metrics="$output/$prefix/$controller/shared_metrics"
  python3 "$root/scripts/metric_aggregator.py" "$metrics/trial_metrics.csv" "$metrics/planner_timing.csv" --output-json "$metrics/summary.json" > /dev/null
  python3 - "$metrics/trial_metrics.csv" <<'PY'
import csv, sys
with open(sys.argv[1], newline='') as stream:
    rows = list(csv.DictReader(stream))
if len(rows) != 1:
    raise SystemExit('Expected exactly one verified trial result; inspect the scene log.')
print('  Outcome:', rows[0]['outcome'], '| planner cycles:', rows[0]['planner_cycles'], flush=True)
PY
done
echo "Validation metrics saved in $output"
