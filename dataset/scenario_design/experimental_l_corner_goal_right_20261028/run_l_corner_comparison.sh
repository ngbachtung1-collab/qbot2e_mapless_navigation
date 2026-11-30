#!/usr/bin/env bash
set -eo pipefail

ROOT="/home/tung/qbot2e_path_planning/src/qbot2e_sim"
HERE="$ROOT/dataset/scenario_design/experimental_l_corner_20261028"
CHECKPOINT="$ROOT/training_runs/sim09_gui_training_8ge16fwl/checkpoint.pt"
RUNS="$ROOT/training_runs/l_corner_comparison_20261028"

if ps -eo args | rg -q '[g]z sim|[r]os2 launch .*l_corner_experiment'; then
  echo "A Gazebo or L-corner experiment launch is already running; refusing to start another." >&2
  exit 2
fi

source /home/tung/.venv/bin/activate
source /home/tung/qbot2e_path_planning/install/setup.bash
python3 "$HERE/finalize_experiment.py" --preflight-only
mkdir -p "$RUNS/apf" "$RUNS/tld3"

write_run_contract() {
  local mode="$1"
  local output="$RUNS/$mode/controller_run_contract.json"
  python3 - "$mode" "$output" <<'PY'
import hashlib, json, sys
from pathlib import Path
mode, output = sys.argv[1:]
root = Path('/home/tung/qbot2e_path_planning/src/qbot2e_sim')
here = root / 'dataset/scenario_design/experimental_l_corner_20261028'
spec = json.loads((here / 'experiment_spec.json').read_text())
candidate = json.loads((here / 'candidate.json').read_text())
world = here / 'generated_compound' / candidate['scenario_instance_id'] / 'world.sdf'
checkpoint = root / 'training_runs/sim09_gui_training_8ge16fwl/checkpoint.pt'
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
payload = {
  'schema_version': 'L_CORNER_CONTROLLER_TRIAL_V1',
  'controller': mode.upper(),
  'policy_source': 'scripts/apf_controller.py::compute_apf_command' if mode == 'apf' else 'native PyTorch frozen Sim09 actor',
  'actor_checkpoint_sha256': digest(checkpoint),
  'actor_checkpoint_inference_used': mode == 'tld3',
  'training_or_replay_admission': False,
  'scenario_instance_id': candidate['scenario_instance_id'],
  'configuration_hash': candidate['configuration_hash'],
  'world_sha256': digest(world),
  'start': spec['layout']['robot_start_world'],
  'goal': spec['layout']['goal_world'],
  'goal_threshold_m': 0.15,
  'maximum_steps': 600,
}
Path(output).write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
PY
}

verify_trial() {
  local mode="$1"
  python3 - "$RUNS/$mode/evaluation_metrics.csv" <<'PY'
import csv, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.is_file():
    raise SystemExit(f'missing trial result: {p}')
rows = list(csv.DictReader(p.open()))
if len(rows) != 1 or rows[0].get('outcome') not in {'success', 'collision', 'timeout'}:
    raise SystemExit(f'trial lacks one terminally verified result: {rows!r}')
print(f"verified terminal trial: outcome={rows[0]['outcome']}, steps={rows[0]['steps']}, progress={rows[0]['goal_progress_m']}m")
PY
  for _ in $(seq 1 40); do
    if ! ps -eo args | rg -q '[g]z sim'; then return 0; fi
    sleep 0.25
  done
  echo "Gazebo remained alive after $mode trial; refusing to start the next simulator." >&2
  return 1
}

write_run_contract apf
ros2 launch "$HERE/l_corner_experiment.launch.py" \
  controller:=apf \
  metrics_directory:="$RUNS/apf" \
  checkpoint_path:="$CHECKPOINT"
verify_trial apf

write_run_contract tld3
ros2 launch "$HERE/l_corner_experiment.launch.py" \
  controller:=tld3 \
  metrics_directory:="$RUNS/tld3" \
  checkpoint_path:="$CHECKPOINT"
verify_trial tld3

echo "Both single-trial GUI runs ended. Results are in $RUNS"
