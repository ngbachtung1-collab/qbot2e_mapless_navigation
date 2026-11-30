#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
POOL_DIR="$PROJECT_DIR/dataset/scenario_design/extensions/v14_moving_box_expert_pool"
PROGRESS="$PROJECT_DIR/dataset/collection_runs/expert_extension_v2/operator_progress.json"

if [[ ! -f "$POOL_DIR/scenario_manifest.jsonl" || ! -f "$POOL_DIR/materialization_index.json" ]]; then
  echo "Moving-box expert pool is missing. Build it with:" >&2
  echo "  python3 $PROJECT_DIR/dataset/scenario_design/dynamic_box_approach/publish_expert_pool.py" >&2
  exit 2
fi
if [[ ! -f "$PROGRESS" ]]; then
  echo "Existing expert progress file is missing; refusing to create or reset a bank." >&2
  exit 2
fi

TARGET="$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["target"]))' "$PROGRESS")"
exec "$SCRIPT_DIR/run_expert_collection.sh" \
  --scenario-manifest "$POOL_DIR/scenario_manifest.jsonl" \
  --materialization-index "$POOL_DIR/materialization_index.json" \
  --artifact-root "$PROJECT_DIR/dataset/collection_runs/expert_extension_v2" \
  --progress "$PROGRESS" \
  --target "$TARGET" \
  "$@"
