#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
ROS_WORKSPACE="$(cd -- "$PROJECT_DIR/../.." && pwd)"

source /opt/ros/jazzy/setup.bash
source "$ROS_WORKSPACE/install/setup.bash"
set -u
export ROS_LOG_DIR=/tmp/qbot_ext_ros_logs

QBOT_SHARE="$(ros2 pkg prefix --share qbot2e_sim)"
EXPERT_LAUNCH="$QBOT_SHARE/launch/lab_qbot2e_expert_session.launch.py"
if [[ ! -f "$EXPERT_LAUNCH" ]]; then
  echo "Missing installed expert-session launch: $EXPERT_LAUNCH" >&2
  echo "Rebuild with: cd $ROS_WORKSPACE && colcon build --packages-select qbot2e_sim --symlink-install" >&2
  exit 2
fi

exec python3 "$PROJECT_DIR/scripts/expert_collection_operator.py" "$@"
