#!/usr/bin/env bash
# The user froze the one-bank expert cap at 5,998 after excluding an ambiguous
# final partial admission. The existing 5,493 exact rows remain the baseline;
# the old counter-only 518 rows are excluded, never merged as a second bank.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"

exec "$SCRIPT_DIR/run_expert_collection.sh" \
  --progress "$PROJECT_DIR/dataset/collection_runs/expert_extension_v2/reconciliation_recovery_progress.json" \
  --target 5998 \
  "$@"
