#!/usr/bin/env bash
# One-bank expert recovery using the certified 25-scene / five-layout pool.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
POOL_DIR="$PROJECT_DIR/dataset/scenario_design/extensions/v12_five_layouts_25_scrambles"

exec "$SCRIPT_DIR/run_expert_reconciliation_collection.sh" \
  --scenario-manifest "$POOL_DIR/handoff_ready" \
  --materialization-index "$POOL_DIR/generated_eligible/materialization_index.json" \
  "$@"
