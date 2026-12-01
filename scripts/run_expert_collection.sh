#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
ROS_WORKSPACE="$(cd -- "$PROJECT_DIR/../.." && pwd)"

preset_args=()
if [[ "${1:-}" == "--preset" ]]; then
  preset_name="${2:-}"
  if [[ -z "$preset_name" ]]; then
    echo "Missing expert collection preset." >&2
    exit 2
  fi
  shift 2
  case "$preset_name" in
    dynamic)
      pool_dir="$PROJECT_DIR/dataset/scenario_design/extensions/v14_moving_box_expert_pool"
      progress_path="$PROJECT_DIR/dataset/collection_runs/expert_extension_v2/operator_progress.json"
      if [[ ! -f "$pool_dir/scenario_manifest.jsonl" || ! -f "$pool_dir/materialization_index.json" ]]; then
        echo "Moving-box expert pool is missing. Build it with:" >&2
        echo "  python3 $PROJECT_DIR/dataset/scenario_design/dynamic_box_approach/publish_expert_pool.py" >&2
        exit 2
      fi
      if [[ ! -f "$progress_path" ]]; then
        echo "Existing expert progress file is missing; refusing to create or reset a bank." >&2
        exit 2
      fi
      preset_target="$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["target"]))' "$progress_path")"
      preset_args=(--scenario-manifest "$pool_dir/scenario_manifest.jsonl"
        --materialization-index "$pool_dir/materialization_index.json"
        --artifact-root "$PROJECT_DIR/dataset/collection_runs/expert_extension_v2"
        --progress "$progress_path" --target "$preset_target")
      ;;
    reconciliation|five-layouts)
      preset_args=(--progress "$PROJECT_DIR/dataset/collection_runs/expert_extension_v2/reconciliation_recovery_progress.json" --target 5998)
      if [[ "$preset_name" == "five-layouts" ]]; then
        pool_dir="$PROJECT_DIR/dataset/scenario_design/extensions/v12_five_layouts_25_scrambles"
        preset_args+=(--scenario-manifest "$pool_dir/handoff_ready"
          --materialization-index "$pool_dir/generated_eligible/materialization_index.json")
      fi
      ;;
    gbl)
      runs_root="$PROJECT_DIR/dataset/collection_runs/goal_behind_obstacle_expert_v1"
      manifest="$PROJECT_DIR/dataset/scenario_design/goal_behind_obstacle_v1/farther_start_040_handoff_20261029/scenario_manifest.jsonl"
      materializations="$PROJECT_DIR/dataset/scenario_design/generated_gbl_farther_start_040_20261029/materialization_index.json"
      progress_path="$runs_root/operator_progress.json"
      if pgrep -x gz >/dev/null || pgrep -af '[g]z sim|[t]ld3_train_node_sim09|[r]un_sim09_training.py|[l]ab_qbot2e_sim09_train' >/dev/null; then
        echo "Another Gazebo or Sim09 training session is running. Stop it before starting expert collection." >&2
        exit 3
      fi
      if [[ ! -f "$manifest" || ! -f "$materializations" ]]; then
        echo "The approved GBL scene manifest or materialization index is missing." >&2
        exit 2
      fi
      mkdir -p "$runs_root"
      if [[ ! -f "$progress_path" ]]; then
        cat > "$progress_path" <<'JSON'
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
      source "$ROS_WORKSPACE/install/setup.bash"
      export ROS_LOG_DIR=/tmp/qbot_gbl_expert_ros_logs
      preset_args=(--scenario-manifest "$manifest" --materialization-index "$materializations"
        --artifact-root "$runs_root" --progress "$progress_path" --target 887
        --source-scenario-prefix GBL_ --repeat-approved-scenarios)
      ;;
    *)
      echo "Unknown expert collection preset: $preset_name" >&2
      exit 2
      ;;
  esac
fi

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

exec python3 "$PROJECT_DIR/scripts/expert_collection.py" "${preset_args[@]}" "$@"
