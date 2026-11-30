#!/usr/bin/env bash
# Review the separate training pool. Run with no arguments for the commands.
set -eo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
source "$project_dir/install/setup.bash"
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
