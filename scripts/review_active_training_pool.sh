#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
source "$ROOT/install/setup.bash"
OP="$ROOT/dataset/scenario_design/active_pool_review_operator.py"
if (( $# )); then exec /home/tung/.venv/bin/python "$OP" "$@"; fi
printf '%s\n' \
 'Active training-pool review (1 unit = 0.25 m):' \
 '  keep / next         Keep this scene and open the next.' \
 '  skip                Remove this scene from the training pool.' \
 '  move goal left 2    Move goal; directions are up/down/left/right.' \
 '  move robot right 1  Move robot start.' \
 '  obstacles           List obstacle IDs; move obstacle O01 left 1.' \
 '  yaw robot ccw 40    Rotate robot (or yaw obstacle O01 cw 40).' \
 '  approve             Certify and add the edited scene to the pool.' \
 '  status / preview    Show details / reopen the scene.' \
 '  quit                Close preview and exit.' \
 'Dynamic scenes can be viewed and kept; editing their motion is not supported.'
/home/tung/.venv/bin/python "$OP" status
/home/tung/.venv/bin/python "$OP" preview
printf 'layout> '
while read -r -a cmd; do
 ((${#cmd[@]})) || continue
 case "${cmd[0]}" in quit|exit) /home/tung/.venv/bin/python "$OP" stop; break;; esac
 /home/tung/.venv/bin/python "$OP" "${cmd[@]}" || true
 printf 'layout> '
done
