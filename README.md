# QBot 2e mapless navigation

ROS 2 and Gazebo simulation for QBot 2e navigation with a recurrent TD3 actor, expert and autonomous data collection, and APF/DWA baselines.

## Source layout

- `core/observation.py` produces the 22-element observation; `core/gazebo_interface.py`, `core/scenario_manager.py`, and `core/episode_manager.py` own simulator interaction, scenario selection, and episode/terminal handling.
- `core/networks.py`, `core/td3.py`, `core/reward.py`, and `core/replay_buffer.py` contain the actor/critics, optimization, reward, and online/frozen replay. `core/training.py` contains training orchestration and preflight checks.
- `core/expert_collection.py`, `core/autonomous_collection.py`, and `core/dataset.py` own collection, transition evidence, storage, and dataset views. `core/controllers.py` contains the APF and DWA implementations; `core/metrics.py` owns shared metrics and timing.
- `scripts/` contains active ROS executables, workflow entry points, and compatibility imports. `tools/` contains offline maintenance and inspection commands. `scripts/test/` contains regression tests and standalone probes. `launch/`, `params/`, `models/`, and `worlds/` provide ROS/Gazebo configuration.
- `dataset/` contains scenario assets and recorded data. Training run artifacts are under `training_runs/`. These data are not all tracked by Git; a Git checkout alone is not a complete runtime backup.

## Build and test

From the ROS workspace root (`/home/tung/qbot2e_path_planning` in the current setup):

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select qbot2e_sim
source install/setup.bash
```

For the installed training, validation-replay filter, ONNX export, expert, and autonomous collection modules, set `QBOT_PROJECT_ROOT` to the source project directory containing `dataset/`, `params/`, and `scripts/` before starting Python. This selects the existing project assets; it does not bundle them in the ROS installation. Source-tree use without that variable retains the previous default.

The current virtual environment provides PyTorch, and system Python provides pytest. One tested combination for the checkpoint and TD3 tests is:

```bash
cd /home/tung/qbot2e_path_planning/src/qbot2e_sim
source /home/tung/.venv/bin/activate
source /home/tung/qbot2e_path_planning/install/setup.bash
export PYTHONPATH="/usr/lib/python3/dist-packages:${PYTHONPATH:-}"
python -m pytest -q scripts/test/test_sim09_checkpoint_compatibility.py scripts/test/test_tld3_td3.py
```

The full offline suite was last compared against the captured baseline: 486 passed and the same 18 baseline failures remained (including the transition-collection tests in this run). A synthetic CPU/GPU checkpoint comparison passed for actor and critic outputs but exceeded the provisional tolerance for six gradient tensors with cuDNN enabled. The original and consolidated network code produced exactly matching outputs and gradients on each device for that sample; the cross-device difference remains open. See `refactor_log.md` for failure identifiers, exact environments, and limits of the live checks.

## Workflows and scene selection

- `scripts/run_sim09_training.sh --resume RUN_DIRECTORY --dry-run` checks resume inputs and CUDA without starting training. Remove `--dry-run` only when a new training run is intended. The selected reference checkpoint and replay are in `training_runs/sim09_laser_training_1gmu3w75/`; they are examples, not a universal baseline. The separate synthetic training-manager evidence preflight uses `python scripts/run_sim09_training.py --preflight --output NEW_DIRECTORY`; the installed `training_manager_preflight.py` name remains available.
- `scripts/run_expert_collection.sh` and `scripts/run_autonomous_collection.sh` are collection entry points. The expert operator now runs through `scripts/expert_collection.py`; its bounded host mode is `python scripts/expert_collection.py --host`. The installed ROS host command remains `expert_collection_host.py`. Recorder, authority, and lifecycle nodes share `core/expert_collection.py`; the installed ROS executable names remain unchanged. The installed `teleop_evidence` and `expert_tick_contract` imports remain available; source code should import those symbols from `core.expert_collection`. The autonomous operator, host, and controller now share `scripts/autonomous_collection.py`; direct host and controller modes use `--host` and `--controller`, and the installed controller name remains unchanged. Expert recordings already exist; smoke tests must use disposable output locations and must not overwrite them.
- Expert presets now use `scripts/run_expert_collection.sh --preset NAME`, where `NAME` is `dynamic`, `reconciliation`, `five-layouts`, or `gbl`. These replace the four older preset shell filenames; additional operator arguments can follow the preset.
- The current user-selected validation split has 26 cases in `dataset/scenario_design/four_obstacle_validation_test/split.json`; the associated APF/TLD3 comparison protocol is in `dataset/scenario_design/apf_selected_validation_20261116/protocol.json`. `scripts/run_validation_metrics.sh apf|tld3 CHECKPOINT NEW_OUTPUT_DIRECTORY [START_SCENE]` runs that comparison and requires a new output directory. For the active TLD3 actor, prefix the command with `QBOT_VALIDATION_NEAR_RANGE=0.15`; the historical default is 0.50 m, which matches APF but not the active TLD3 observation preprocessing. Validation scenes must not be admitted to training or collection replay.
- `qbot2e_APF.launch.py` and `qbot2e_DWA.launch.py` start the older three-box demonstration world. They are useful for launch/command smoke checks, but they do not select the 26 validation scenes. The selected-scene comparison workflow currently supports APF and TLD3, not DWA.
- Scenario-review commands share `scripts/review_scenarios.sh`: use `active` for active-pool review, `training` for training-layout review, and `validation` for validation selection. These replace `review_active_training_pool.sh`, `review_training_layout.sh`, and `select_validation_scenes.sh`; append the same operator arguments after the mode.
- View the live depth camera with `python scripts/depth_diagnostic.py --view`; the diagnostic remains the default when `--view` is omitted. This replaces the former `scripts/live_depth_view.py` source command.
- Collision geometry and contact evidence helpers live in `core/gazebo_interface.py`; the scenario-dependent dynamic distance helper lives in `core/scenario_manager.py`.
- Legacy scenario sampling and spawn selection share `core/scenario_manager.py`; the installed `tld3_training_core` compatibility import still exposes them.
- Legacy episode replay storage and current online replay share `core/replay_buffer.py`; the installed `tld3_training_core` compatibility import continues to expose the legacy replay classes.
- The independent fixed-S8 transition pilot validator is `tools/fixed_s8_transition_pilot_validate.py`; the installed command retains its prior name.
- The historical reviewed-pool checkpoint migration remains an isolated maintenance command at `tools/migrate_reviewed_pool_checkpoint.py`; it writes a new run and must only be used for its specific reviewed inputs.
- Export an actor using `python tools/export_onnx.py`; the installed `export_actor_onnx.py` ROS command remains available.
- Sim09 checkpoint compatibility is implemented in `core/td3.py`; the installed `sim09_checkpoint_compatibility` import and its read-only CLI remain available.
- Sim09 reward and step evaluation share `core/reward.py`; the installed `sim09_step_evaluator` import remains available for legacy callers.
- Scenario binding and dynamic-obstacle evidence use `core/scenario_manager.py` and `core/gazebo_interface.py`; the installed legacy scenario and dynamic-evidence import names remain available. Source code should import the core owners.
- The shared metrics collector and offline aggregation live in `core/metrics.py`; the installed `metric_collector.py` ROS command remains separate, and offline imports do not require ROS.
- The read-only Matplotlib training observer is `tools/tld3_training_observer.py`; the training launch retains its installed command. It is separate from the interactive dashboard.
- The raw-depth capture node shares `scripts/depth_diagnostic.py`; its separate installed `raw_depth_capture.py` ROS command remains available, and the dataset storage module remains usable without ROS.
- The teleoperation preflight recorder is implemented in `core/expert_collection.py`; its installed `teleop_preflight_recorder.py` ROS executable retains system Python and its legacy imports.
- APF and DWA controllers share `core/controllers.py`; ROS retains separate `apf_controller.py` and `dwa_controller.py` executables and their legacy imports.
- The no-motion readiness gate used by collection sessions is implemented in `core/episode_manager.py`; the installed `handler_readiness_smoke.py` process remains available.
- Terminal authority runs as its own installed `terminal_authority_node.py` process, with implementation in `core/episode_manager.py`.
- Episode lifecycle and the legacy Sim07 manager are implemented in `core/episode_manager.py`; ROS retains the `tld3_episode_manager.py` executable and its public imports.
- Observation production is implemented in `core/observation.py`; ROS launches retain the installed `qbot_observation.py` executable and its public class and main imports.
- The Sim09 trainer is implemented in `scripts/train.py`; ROS launches retain the installed `tld3_train_node_sim09.py` executable and its public class and main imports.
- Actor deployment is implemented in `scripts/deploy.py`; ROS launches retain the installed `tld3_actor_node.py` executable and its public class and main imports.
- The Sim09 evaluation implementation is `scripts/evaluate.py`; ROS launches retain the installed `tld3_eval_node_sim09.py` executable name and legacy module import.
- The historical Sim09 evaluation preflight is `python scripts/sim09_validation_protocol.py [options]`; its installed `sim09_validation_preflight.py` command remains available. This preflight does not select or run the user-selected 26-scene comparison.
- Offline commands include `python tools/scenario_design.py` for scenario-maintenance subcommands and `python tools/dataset_inspection.py` for checklist, synthetic dry-run, readiness, replay-handoff, collection-handoff, finalize, traceability-links, and terminal-handshake commands. The latter four modes replace the corresponding former source scripts; their installed legacy names remain available. Run the command without a subcommand to see its available modes; maintenance commands may write to their specified outputs. Aggregate shared trial metrics with `python core/metrics.py TRIAL_CSV PLANNER_TIMING_CSV`; the installed `metric_aggregator.py` command remains available.

## Refactor status and recovery

The source consolidation is documented, but the live release gate is not fully verified. Phase F status and remaining limits are listed in `refactor_log.md` under “Phase F acceptance reconciliation”.

The source baseline at commit `175c5af` had 126 tracked top-level Python files in `scripts/` (29,826 lines); the current tree has 9 there and 15 top-level `core/` Python files (24,515 lines combined). The separate `tools/` directory has 10 Python files; `scripts/test/` has 119 Python files, up from 110 as probes moved there. Using the documented classification of CMake-listed runtime/shared scripts plus `core/` implementations, the count is 86 before and 23 now; offline tools and test probes are counted separately. The depth diagnostic now also owns the raw capture node and is counted as runtime. These counts measure files, not execution cost or complexity. `refactor_log.md` records the detailed moves, retained compatibility entry points, and verification evidence.

A local reference archive was created at `backups/refactor_baseline_20261130/reference_assets.tar`, containing the dataset and the selected reference run. It is on the same disk as the originals, is not tracked by Git, and is not an off-device backup; other training runs are not included. A temporary restore verified all 51,058 archived regular files against the archive. The archive contains one absolute `ros_logs/latest` symlink pointing back to the original run, so skip or recreate that link when restoring elsewhere. A dry-run resume using the restored checkpoint and replay passed after acknowledging the previously inspected unverified episode; it used the current installed environment and existing external dataset paths, so it does not establish a standalone restore. Preserve the recordings, checkpoints, replay files, and scenario assets separately from the Git source branch.

To inspect a recovery copy without overwriting the current workspace, run from the project directory:

```bash
restore_dir=$(mktemp -d /tmp/qbot-restore.XXXXXX)
git worktree add --detach "$restore_dir/source" 175c5af
mkdir "$restore_dir/assets"
tar --extract --file backups/refactor_baseline_20261130/reference_assets.tar \
  --directory "$restore_dir/assets" \
  --exclude='training_runs/sim09_laser_training_1gmu3w75/ros_logs/latest'
tar --extract --file backups/refactor_baseline_20261130/selected_validation_handoff_20261201.tar \
  --directory "$restore_dir/assets"
printf 'Source: %s/source\nAssets: %s/assets\n' "$restore_dir" "$restore_dir"
```

The second archive preserves the selected-validation handoff, which is outside the reference training run. The source and assets are restored separately for inspection. The selected-validation protocol and scenario records contain absolute paths to the original workspace, so this is not a ready-to-run relocation. A disposable path-remapping check bound 22 static scenes but failed for four dynamic scenes because their certified records still referred to the original paths; see `refactor_log.md` before attempting any migration. The temporary location is on the same machine; copy the archive and source history to another device for independent recovery.
