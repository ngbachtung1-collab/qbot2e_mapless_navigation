# Refactor baseline and verification log

## Reference artifacts

The user identified `training_runs/sim09_laser_training_1gmu3w75/checkpoint.pt` and its matching `replay.npz` as a representative current pair. The user reports that the existing resume preflight passed, with episode 1,120 and 88,905 transitions, and that an incomplete later episode was inspected and excluded. This pair is a reference example, not a universal baseline. Preserve the originals.

## Comparison policy

Capture expected values before each refactor using fixed inputs, seeds, dtype, device, software versions and deterministic settings. Compare pre- and post-refactor on the same device first. Specify both absolute and relative tolerances explicitly; reject unexpected non-finite values, shape changes and dtype changes. Report maximum absolute and relative error and investigate failures individually; never loosen a tolerance merely to pass.

* Discrete contracts, IDs, source counts, sampled indices, labels, ordering, terminal decisions, schemas and checkpoint parameter keys: exact equality. Threshold boundaries must keep the same classification.
* Serialization and unchanged input artifacts: byte equality when checking integrity. Compare decoded values where a newly written format has nondeterministic metadata.
* Deterministic pure operations on the same environment: exact equality where feasible. Existing tests retain their own stricter tolerances; existing DWA absolute tolerance 1e-9 and APF checks at 1e-12 remain in force.
* Float32 actor/critic outputs, gradients, targets and update results on the same device: `atol=1e-7, rtol=1e-5`, matching the explicit absolute tolerance and PyTorch default relative tolerance in the existing checkpoint migration test. Check all parameters and optimizer state as appropriate, not only final actions.
* CPU versus GPU float32 tensors: provisional `atol=1e-5, rtol=1e-4`; separately check exact classifications, bounds and sequence decisions. This is an engineering starting point, not a measured guarantee: establish measured variation on the actual CPU/GPU and investigate outliers before treating this comparison as verified. Same-device regression is the primary gate.
* Observation, reward, geometry and controller values: use existing applicable test tolerances and exact comparisons where unchanged deterministic computations permit; for any component without an existing rule, establish and record a component-specific tolerance from baseline repeatability before changing its implementation. Never use numerical tolerance to excuse a changed event, reward component, action bound or threshold outcome.
* Live simulation: compare contract events, identities, constraints and outcomes exactly; compare sensor values and timing using pre-recorded, scenario-specific bounds established from repeated baseline runs. Do not assume deterministic wall-clock timing or invent bounds after a failure.

## Checks on 2026-11-30

* `source /home/tung/.venv/bin/activate && source /home/tung/qbot2e_path_planning/install/setup.bash && export PYTHONPATH="/usr/lib/python3/dist-packages:${PYTHONPATH:-}" && python -m pytest -q -p no:cacheprovider scripts/test/test_sim09_checkpoint_compatibility.py scripts/test/test_tld3_td3.py`: **PASS**, 6 tests. This does not independently verify the supplied artifact pair.
* CUDA: sandboxed PyTorch reports no devices. Outside the sandbox, `nvidia-smi -L` detects the RTX 4060; CUDA comparisons remain unrun.
* Isolated Gazebo server startup: sandboxed execution exited 255, reporting read-only log locations and `error in getifaddrs`. Outside the sandbox, `ROS_HOME=/tmp/qbot_refactor_probe GZ_PARTITION=qbot_refactor_probe timeout 15s gz sim -s -r -v 3 worlds/lab_empty.sdf` loaded the world and advertised services; timeout ended the probe (exit 124). This is a startup check, not a live workflow gate.
* All full live gates (scenario switches, expert and autonomous collection, training and resume, evaluation, controllers, and terminal cases): **NOT RUN**. They require isolated ROS/Gazebo execution and disposable workflow outputs; this startup probe is not a substitute for those gates.
* Git: the provided GitHub repository contained only its initial README and license. A local `refactor/consolidate-sources` branch was created from it to record the current source. Git metadata requires execution outside this session's filesystem sandbox. No refactoring performed.
* Baseline scope: source, tests, package files, launch files, parameters, worlds, models, and Python source under `dataset/` are tracked. Recordings, checkpoints, replay snapshots, scenario data and generated artifacts remain in place but are excluded from Git; therefore the source commit alone does not reproduce those external assets. Inventory their paths and integrity separately in A01/A02.
