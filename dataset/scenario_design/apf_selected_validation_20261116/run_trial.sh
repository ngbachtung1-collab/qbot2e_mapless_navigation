#!/usr/bin/env bash
set -eo pipefail
ROOT=/home/tung/qbot2e_path_planning/src/qbot2e_sim
HERE="$ROOT/dataset/scenario_design/apf_selected_validation_20261116"
source /home/tung/.venv/bin/activate
source /home/tung/qbot2e_path_planning/install/setup.bash
set -u
trial=$(python3 "$HERE/prepare_trial.py" "${1:?scenario index required}" "${2:?controller required}")
mapfile -t fields < <(python3 -c 'import json,sys; x=json.loads(sys.argv[1]); print("\n".join(str(x[k]) for k in ("controller","scenario_id","world","params_file","metrics_directory","checkpoint")))' "$trial")
partition="qbot_trial_${fields[1]}_${fields[0]}"
cleanup() {
  python3 - "$partition" <<'PYCODE'
import os, signal, sys, time
needle = ('GZ_PARTITION=' + sys.argv[1]).encode()
targets = []
for path in os.listdir('/proc'):
    if not path.isdigit() or int(path) == os.getpid():
        continue
    try:
        env = open('/proc/' + path + '/environ', 'rb').read().split(b'\0')
        cmd = open('/proc/' + path + '/cmdline', 'rb').read().replace(b'\0', b' ')
        if needle in env and (b'gz sim' in cmd or b'gz-sim' in cmd):
            os.kill(int(path), signal.SIGTERM)
            targets.append(int(path))
    except (OSError, ProcessLookupError):
        pass
time.sleep(2)
for pid in targets:
    try:
        env = open(f'/proc/{pid}/environ', 'rb').read().split(b'\0')
        if needle in env:
            os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
PYCODE
}
trap cleanup EXIT
if ps -eo args | grep -Eq '^[[:space:]]*gz sim (server|gui)'; then
  echo 'Another Gazebo session is running; close it before starting this trial.' >&2
  exit 1
fi
ros2 launch "$HERE/comparison.launch.py" "controller:=${fields[0]}" "scenario_id:=${fields[1]}" "world:=${fields[2]}" "params_file:=${fields[3]}" "metrics_directory:=${fields[4]}" "checkpoint_path:=${fields[5]}" "near_range_m:=${QBOT_VALIDATION_NEAR_RANGE:-0.50}"
