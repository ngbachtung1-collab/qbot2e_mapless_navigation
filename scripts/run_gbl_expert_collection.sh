#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
RUNS_ROOT="$PROJECT_DIR/dataset/collection_runs/goal_behind_obstacle_expert_v1"
MANIFEST="$PROJECT_DIR/dataset/scenario_design/goal_behind_obstacle_v1/farther_start_040_handoff_20261029/scenario_manifest.jsonl"
MATERIALIZATIONS="$PROJECT_DIR/dataset/scenario_design/generated_gbl_farther_start_040_20261029/materialization_index.json"
PROGRESS="$RUNS_ROOT/operator_progress.json"
TARGET=887

if pgrep -x gz >/dev/null || pgrep -af '[g]z sim|[t]ld3_train_node_sim09|[r]un_sim09_training.py|[l]ab_qbot2e_sim09_train' >/dev/null; then
  echo "Another Gazebo or Sim09 training session is running. Stop it before starting expert collection." >&2
  exit 3
fi

if [[ ! -f "$MANIFEST" || ! -f "$MATERIALIZATIONS" ]]; then
  echo "The approved GBL scene manifest or materialization index is missing." >&2
  exit 2
fi

mkdir -p "$RUNS_ROOT"
if [[ ! -f "$PROGRESS" ]]; then
  cat > "$PROGRESS" <<'JSON'
{
  "accepted_total": 0,
  "counted_sessions": [],
  "historical_accepted_offset": 0,
  "note": "Separate additional expert replay bank for the 16 approved GBL TRAIN_POOL scenes.",
  "schema_version": "expert-operator-progress-1.0",
  "target": 1000
}
JSON
fi

source /opt/ros/jazzy/setup.bash
ROS_WORKSPACE="$(cd -- "$PROJECT_DIR/../.." && pwd)"
source "$ROS_WORKSPACE/install/setup.bash"
export ROS_LOG_DIR=/tmp/qbot_gbl_expert_ros_logs

exec "$SCRIPT_DIR/run_expert_collection.sh" \
  --scenario-manifest "$MANIFEST" \
  --materialization-index "$MATERIALIZATIONS" \
  --artifact-root "$RUNS_ROOT" \
  --progress "$PROGRESS" \
  --target "$TARGET" \
  --source-scenario-prefix GBL_ \
  --repeat-approved-scenarios \
  "$@"
