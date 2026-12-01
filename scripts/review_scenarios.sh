#!/usr/bin/env bash
# Scenario review: active training pool, training layouts, or validation selection.
set -eo pipefail
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  printf '%s\n' 'Usage: review_scenarios.sh {active|training|validation} [operator arguments]'
  exit 0
fi
mode="${1:-}"
case "$mode" in
  active|training|validation) shift ;;
  *) printf '%s\n' 'Usage: review_scenarios.sh {active|training|validation} [operator arguments]' >&2; exit 2 ;;
esac
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
source "$ROOT/install/setup.bash"

case "$mode" in
  active)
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
    ;;
  training)
project_dir="$ROOT"
operator="$project_dir/dataset/scenario_design/review_training_pool_operator.py"

if (( $# > 0 )); then
  exec python3 "$operator" "$@"
fi

if [[ ! -t 0 ]]; then
  python3 "$operator" ensure-preview
  exec python3 "$operator" help
fi

printf '%s\n' \
  'Layout review commands:' \
  '  approve / skip       Keep or exclude this layout, then open the next.' \
  '  move goal left 7 down 12    Move the goal (1 unit = 0.25 m).' \
  '  move robot right 3 down 2   Move the robot start.' \
  '  obstacles                   Show each obstacle ID and position.' \
  '  move obstacle O01 left 2    Move obstacle O01; use its listed ID.' \
  '  yaw robot cw 40             Turn clockwise; use ccw for counterclockwise.' \
  '  yaw obstacle O01 ccw 40     Turn obstacle O01.' \
  '  status / preview / stop     Show progress, open or close Gazebo.' \
  '  help / quit                 Show commands, or close Gazebo and exit.'
python3 "$operator" status
if ! python3 "$operator" ensure-preview; then
  printf '%s\n' 'The preview did not open. Check the message above or type preview to retry.'
fi
while true; do
  read -r -a review_command -p 'layout> ' || break
  (( ${#review_command[@]} > 0 )) || continue
  case "${review_command[0]}" in
    quit|exit)
      if python3 "$operator" stop; then
        break
      fi
      printf '%s\n' 'The preview could not be stopped. Check the message above.'
      continue
      ;;
  esac
  if ! python3 "$operator" "${review_command[@]}"; then
    printf '%s\n' 'No further action was taken. Check the message above.'
  fi
done
    ;;
  validation)
OP="$ROOT/tools/scenario_design.py"
if (( $# )); then exec /home/tung/.venv/bin/python "$OP" manage-pools "$@"; fi
printf '%s\n' \
 'Scene-by-scene validation review:' \
 '  select    Put this scene in validation, then open the next.' \
 '  skip      Keep this scene in training, then open the next.' \
 '  status    Show pool counts; review-status shows current scene.' \
 '  preview   Reopen the current scene (type review).' \
 '  list      List all scenes and their pool membership.' \
 '  quit      Close Gazebo; resume here next time.' \
 'Previously selected validation scenes are kept unless you skip them.'
/home/tung/.venv/bin/python "$OP" manage-pools review
printf 'scene> '
while read -r -a cmd; do
 ((${#cmd[@]})) || { printf 'scene> '; continue; }
 case "${cmd[0]}" in
  quit|exit) /home/tung/.venv/bin/python "$OP" manage-pools stop; break;;
  preview) /home/tung/.venv/bin/python "$OP" manage-pools review || true;;
  *) /home/tung/.venv/bin/python "$OP" manage-pools "${cmd[@]}" || true;;
 esac
 printf 'scene> '
done
    ;;
esac
