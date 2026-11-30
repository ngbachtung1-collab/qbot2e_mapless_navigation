#!/usr/bin/env bash
# Run one GUI-visible autonomous episode from the next unattempted v11 scene.
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
ROS_WORKSPACE="$(cd -- "$PROJECT_DIR/../.." && pwd)"

source /opt/ros/jazzy/setup.bash
source "$ROS_WORKSPACE/install/setup.bash"
set -u
export ROS_LOG_DIR=/tmp/qbot_autonomous_ros_logs

if [[ "${1:-}" == "status" ]]; then
  shift
  exec python3 "$PROJECT_DIR/scripts/autonomous_collection_operator.py" --status "$@"
fi

exec python3 "$PROJECT_DIR/scripts/autonomous_collection_operator.py" "$@"
