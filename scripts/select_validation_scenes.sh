#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
source "$ROOT/install/setup.bash"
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
