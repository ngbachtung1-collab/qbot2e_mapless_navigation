# Source Refactor Handout

## What changed

- The active top-level `scripts/` Python sources were reduced from 126 to 8. Shared implementation now lives in functional modules under `core/`; offline maintenance and inspection commands live under `tools/`.
- Learning, simulator, collection, data, controller, and metrics responsibilities were consolidated by owner. Tests remain under `scripts/test/`; test-only probes were moved there where appropriate.
- Required ROS executable names and independent ROS node/process boundaries were retained through the package install rules. Some old source wrapper paths were removed, so source imports should use the owning module below.
- No training behavior, reward settings, model weights, scenario eligibility, or original recordings were intentionally changed.

## Where to find functionality

| Function | Current owner / entry point |
| --- | --- |
| Observation generation | `core/observation.py` |
| Gazebo services, contact and pose evidence | `core/gazebo_interface.py` |
| Scenario selection and validation preflight | `core/scenario_manager.py` |
| Episode lifecycle, terminal authority and quarantine | `core/episode_manager.py` |
| Actor and critic definitions | `core/networks.py` |
| Reward and transition evaluation | `core/reward.py` |
| TD3 updates and checkpoint compatibility | `core/td3.py` |
| Online and frozen replay | `core/replay_buffer.py` |
| Training orchestration | `core/training.py`; ROS trainer entry point `scripts/train.py` |
| Expert and teleoperation collection | `core/expert_collection.py`; workflow entry point `scripts/expert_collection.py` |
| Autonomous collection | `core/autonomous_collection.py`; workflow entry point `scripts/autonomous_collection.py` |
| Dataset storage, provenance and transition records | `core/dataset.py` |
| APF and DWA controller implementations | `core/controllers.py`; separate ROS entry points remain installed |
| Shared metrics and timing | `core/metrics.py` |
| TLD3 evaluation and actor deployment | `scripts/evaluate.py` and `scripts/deploy.py` |
| Offline scenario and dataset operations | `tools/scenario_design.py` and `tools/dataset_inspection.py` |
| Regression tests | `scripts/test/` |

## Finding the workflow to run

- Training: start from `scripts/run_sim09_training.sh`; inspect `scripts/run_sim09_training.py`, `scripts/train.py`, and `core/training.py` for the launch-to-implementation path. `--dry-run` performs resume preflight without starting training. See `README.md` for the documented commands and environment setup.
- Expert or autonomous collection: start from `scripts/run_expert_collection.sh` or `scripts/run_autonomous_collection.sh`; behavior is in the corresponding `core/` owner and workflow entry point above.
- Selected-scene validation: start from `scripts/run_validation_metrics.sh`; the user-selected 26-scene protocol and split are under `dataset/scenario_design/`.
- ROS executable name or launch wiring: search `launch/` and `CMakeLists.txt`. Installed compatibility names may not have a same-named source file; use the implementation owner above for source changes.
- Historical move details, test evidence, and remaining verification gaps: see `refactor_log.md`, especially “Phase F acceptance reconciliation”.

## Verification status

The latest expanded offline suite recorded 488 passes and the same 18 pre-existing failures as baseline. Live workflow evidence is partial; see `refactor_log.md` before treating the refactor as a fully verified release. The Git source branch also does not contain all runtime datasets, checkpoints, and recordings; preserve those assets separately.
