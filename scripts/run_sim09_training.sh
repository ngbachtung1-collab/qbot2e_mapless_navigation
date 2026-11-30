#!/usr/bin/env bash
# Start the approved GUI training session from a terminal.
set -e

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace_install="$(cd -- "$script_dir/../../.." && pwd)/install/setup.bash"
venv_activate="/home/tung/.venv/bin/activate"

if [[ ! -f "$venv_activate" || ! -f "$workspace_install" ]]; then
  echo "Missing the PyTorch environment or ROS workspace setup file." >&2
  exit 1
fi
source "$venv_activate"
source "$workspace_install"
exec python3 "$script_dir/run_sim09_training.py" "$@"
