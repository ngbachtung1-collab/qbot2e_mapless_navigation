> **AI executor:** Read `START_HERE.md` first. Use heading-targeted reading; do not load this entire file unless the active task requires it.

# REAL_TEST REVAMP — TEST SPECIFICATION

## GLOBAL EXECUTION RULE

Tests remain task-scoped even when the overall executor runs continuously.

For Task NN:

```text
run TEST-NN.*
→ run applicable REG tests
→ fix failures inside Task NN
→ reread Task NN in task.md
→ verify every Task NN acceptance criterion
→ end the Task NN worker
→ return PASS/FAIL + artifacts to the executor
```

If the task is fully accepted, the executor may create a **new worker** for the next dependency-ready task without waiting for another user command.

This does not allow one worker to execute multiple tasks, and passing later-task tests cannot excuse a failure in the active task.

Automatic continuation stops only when a continuation gate in `execution.md` is active.

---

# TEST-00 — Production interface bindings

- **TEST-00.1 [BLOCKING]** Every required path in `interface_bindings.yaml` exists.
- **TEST-00.2 [BLOCKING]** Every bound function/method/variable can be located in its recorded source.
- **TEST-00.3 [BLOCKING]** Exact goal-distance normalization source and `goal_distance_max_raw` are resolved.
- **TEST-00.4 [BLOCKING]** Exact history variable, history length, and observation dimension are resolved.
- **TEST-00.5 [BLOCKING]** Exact actor call and action-scaling path are resolved.
- **TEST-00.6 [BLOCKING]** SUCCESS, COLLISION, and TIMEOUT authoritative sources are resolved.
- **TEST-00.7 [BLOCKING]** No production file changed.

---

# TEST-01 — Clean thin folder

- **TEST-01.1 [BLOCKING]** Old `real_test` content is absent.
- **TEST-01.2 [BLOCKING]** New required directories/files exist.
- **TEST-01.3 [BLOCKING]** Search `real_test/` for copied actor/controller/observation/replay implementations; count must be zero.
- **TEST-01.4 [BLOCKING]** Production `scripts/` has no test-only files added by this task.

---

# TEST-02 — Two world instances

- **TEST-02.1 [BLOCKING]** Exactly baseline and large_1p5 world classes exist.
- **TEST-02.2 [BLOCKING]** Baseline world structure matches production source world.
- **TEST-02.3 [BLOCKING]** Large usable width = 1.5 × baseline.
- **TEST-02.4 [BLOCKING]** Large usable height = 1.5 × baseline.
- **TEST-02.5 [BLOCKING]** Robot model unchanged.
- **TEST-02.6 [BLOCKING]** Sensor model unchanged.
- **TEST-02.7 [BLOCKING]** Physics unchanged.
- **TEST-02.8 [BLOCKING]** Both worlds launch through production stack.

---

# TEST-03 — Input-domain contract

- **TEST-03.1 [BLOCKING]** `parameter.yaml.input_contract.goal_distance_max_raw` equals source.
- **TEST-03.2 [BLOCKING]** No real_test file defines another goal-distance normalization formula.
- **TEST-03.3 [BLOCKING]** Synthetic scenario just inside max distance passes.
- **TEST-03.4 [BLOCKING]** Synthetic scenario above max distance is rejected.
- **TEST-03.5 [BLOCKING]** Baseline and large produce identical raw start-goal distance for same ScenarioRecord.
- **TEST-03.6 [BLOCKING]** Baseline and large produce identical normalized initial goal distance.

---

# TEST-04 — parameter.yaml

- **TEST-04.1 [BLOCKING]** `default_count == 100`.
- **TEST-04.2 [BLOCKING]** `max_count == 140`.
- **TEST-04.3 [BLOCKING]** Stages cover 1–100 without gaps.
- **TEST-04.4 [BLOCKING]** Stages do not overlap.
- **TEST-04.5 [BLOCKING]** S001-S020 map to 1 obstacle.
- **TEST-04.6 [BLOCKING]** S021-S045 map to 2.
- **TEST-04.7 [BLOCKING]** S046-S075 map to 3.
- **TEST-04.8 [BLOCKING]** S076-S100 map to 4.
- **TEST-04.9 [BLOCKING]** Generator refuses count >140.

---

# TEST-05 — Obstacle library

- **TEST-05.1 [BLOCKING]** `small_box`, `medium_box`, `large_box`, `long_bar`, `l_shape`, `v_shape` all exist.
- **TEST-05.2 [BLOCKING]** Primitive dimensions are positive.
- **TEST-05.3 [BLOCKING]** L-shape members form a 90° composite.
- **TEST-05.4 [BLOCKING]** V-shape members use frozen ±35° or final configured arm orientations.
- **TEST-05.5 [BLOCKING]** Generator loads dimensions from `obstacle_library.yaml`.
- **TEST-05.6 [BLOCKING]** No obstacle-size magic constants duplicated in generator code.

---

# TEST-06 — Scenario generation

- **TEST-06.1 [BLOCKING]** Default generation creates exactly 100 records.
- **TEST-06.2 [BLOCKING]** IDs are S001-S100 exactly once.
- **TEST-06.3 [BLOCKING]** Every record stores exact start, goal, obstacle coordinates, and seed.
- **TEST-06.4 [BLOCKING]** Same base seed reproduces semantically identical scenarios.
- **TEST-06.5 [BLOCKING]** Obstacle count matches stage.
- **TEST-06.6 [BLOCKING]** No obstacle overlaps start/goal keepout.
- **TEST-06.7 [BLOCKING]** No illegal obstacle-overlap footprints.
- **TEST-06.8 [BLOCKING]** Coordinates lie in region valid for both worlds.
- **TEST-06.9 [BLOCKING]** Run/inspect does not regenerate with RNG.

---

# TEST-07 — Physical feasibility

- **TEST-07.1 [BLOCKING]** 100/100 default scenarios geometrically valid.
- **TEST-07.2 [BLOCKING]** 100/100 start-goal pairs connected in feasibility validator.
- **TEST-07.3 [BLOCKING]** Validator uses robot-inflated occupancy.
- **TEST-07.4 [BLOCKING]** Validator publishes no velocity commands.
- **TEST-07.5 [BLOCKING]** Scenario checksum written after freeze.

---

# TEST-08 — Launch orchestrator

- **TEST-08.1 [BLOCKING]** Exactly one `real_test.launch.py` entry point.
- **TEST-08.2 [BLOCKING]** Accepts `instance`, `scenario`, `mode`.
- **TEST-08.3 [BLOCKING]** Invalid instance rejected.
- **TEST-08.4 [BLOCKING]** Undefined scenario rejected.
- **TEST-08.5 [BLOCKING]** Invalid mode rejected.
- **TEST-08.6 [BLOCKING]** Production launch/inference stack is reused.
- **TEST-08.7 [BLOCKING]** No real_test node publishes competing cmd_vel.
- **TEST-08.8 [BLOCKING]** S037 resolves exact frozen S037.

---

# TEST-09 — Visual inspect mode

- **TEST-09.1 [BLOCKING]** Gazebo GUI starts.
- **TEST-09.2 [BLOCKING]** Robot is visible.
- **TEST-09.3 [BLOCKING]** Production actor inference runs.
- **TEST-09.4 [BLOCKING]** Robot visibly moves under production commands.
- **TEST-09.5 [BLOCKING]** Terminal event comes from production lifecycle.
- **TEST-09.6 [BLOCKING]** No automatic transition to another scenario.
- **TEST-09.7 [BLOCKING]** Gazebo remains open after terminal outcome.
- **TEST-09.8 [BLOCKING]** Relaunch reproduces exact geometry.

---

# TEST-10 — Run mode

- **TEST-10.1 [BLOCKING]** One invocation executes exactly one scenario-instance pair.
- **TEST-10.2 [BLOCKING]** No actor inference called directly by real_test code.
- **TEST-10.3 [BLOCKING]** Production metric/lifecycle nodes active.
- **TEST-10.4 [BLOCKING]** Exactly one result record emitted.
- **TEST-10.5 [BLOCKING]** Clean shutdown after result capture.

---

# TEST-11 — Batch orchestration

- **TEST-11.1 [BLOCKING]** Default batch covers S001-S100 only.
- **TEST-11.2 [BLOCKING]** Every trial launched through `real_test.launch.py`.
- **TEST-11.3 [BLOCKING]** Batch tool never imports actor/network modules for inference.
- **TEST-11.4 [BLOCKING]** Batch tool never publishes cmd_vel.
- **TEST-11.5 [BLOCKING]** Failed trial retained.
- **TEST-11.6 [BLOCKING]** Resume from chosen Sxxx does not mutate prior rows.

---

# TEST-12 — Result recording

- **TEST-12.1 [BLOCKING]** Every official run produces exactly one row.
- **TEST-12.2 [BLOCKING]** Exactly one terminal flag true.
- **TEST-12.3 [BLOCKING]** Instance and scenario_id nonempty.
- **TEST-12.4 [BLOCKING]** Terminal flags map directly from production lifecycle.
- **TEST-12.5 [BLOCKING]** Failed rows remain.
- **TEST-12.6 [BLOCKING]** Scenario-manifest checksum stored.

---

# TEST-13 — Summary

- **TEST-13.1 [BLOCKING]** `summary.csv` generated from `trial_results.csv`.
- **TEST-13.2 [BLOCKING]** `error_count = collision + timeout + deadlock`.
- **TEST-13.3 [BLOCKING]** `total_count = success + error`.
- **TEST-13.4 [BLOCKING]** Success rate = success/total.
- **TEST-13.5 [BLOCKING]** Every S001-S100 traces to baseline and large outcomes.

---

# TEST-14 — Plots

- **TEST-14.1 [BLOCKING]** `baseline_vs_large.png` exists.
- **TEST-14.2 [BLOCKING]** `success_error_count.png` exists.
- **TEST-14.3 [BLOCKING]** `error_breakdown.png` exists.
- **TEST-14.4 [BLOCKING]** Plotted counts equal CSV counts.
- **TEST-14.5 [BLOCKING]** No fabricated/interpolated outcome.
- **TEST-14.6 [BLOCKING]** Per-scenario labels preserve Sxxx IDs.

---

# TEST-15 — Cherry-pick reproduction

- **TEST-15.1 [BLOCKING]** Chosen failed instance+Sxxx launches exact official geometry.
- **TEST-15.2 [BLOCKING]** Same checkpoint loads.
- **TEST-15.3 [BLOCKING]** Robot visibly runs production inference.
- **TEST-15.4 [BLOCKING]** Official ScenarioRecord unchanged after inspection.

---

# FINAL REGRESSION CHECK — run after any task that touches launch/world orchestration

- **REG-1 [BLOCKING]** Normal production launch still works.
- **REG-2 [BLOCKING]** Production checkpoint unchanged.
- **REG-3 [BLOCKING]** Production training YAML unchanged.
- **REG-4 [BLOCKING]** Production observation/inference source unchanged.
- **REG-5 [BLOCKING]** No additional cmd_vel publisher appears.

# DOCUMENT-LEVEL REVAMP COVERAGE TEST

These checks validate `task.md`, `test.md`, and `execution.md` themselves against `Revamp.md`.

- **DOC-R1 [BLOCKING]** Visual test flow explicitly requires Gazebo GUI + production actor inference + production cmd_vel + visible robot motion + production SUCCESS/COLLISION/TIMEOUT lifecycle.
- **DOC-R2 [BLOCKING]** Exactly two test world classes are specified: BASELINE and LARGE_1P5, copied from the production world structure, with only boundary/world hyperparameters changed in LARGE_1P5.
- **DOC-R3 [BLOCKING]** Task 00 binds exact production input variables/functions; Task 03 forbids an independent real_test normalization path and requires all test-side checks to use those bindings.
- **DOC-R4 [BLOCKING]** `real_test/parameter.yaml` owns `default_count: 100` and `max_count: 140`.
- **DOC-R5 [BLOCKING]** Scenario stages explicitly progress 1 → 2 → 3 → 4 logical obstacles.
- **DOC-R6 [BLOCKING]** `real_test/obstacle_library.yaml` is authoritative for geometry and the generator loads dimensions from it.
- **DOC-R7 [BLOCKING]** Generation flow is parameter seed → deterministic RNG → exact coordinates → overlap rejection → feasibility validation → frozen `scenarios.yaml` → stable Sxxx ID.
- **DOC-R8 [BLOCKING]** `mode:=inspect` is visual, runs production inference, visibly moves the robot, does not auto-advance, and preserves the selected terminal scene for inspection.
- **DOC-R9 [BLOCKING]** Run/result/summary/plot/cherry-pick flows name concrete files and preserve the production runtime chain.
- **DOC-RN [BLOCKING]** Execution language is programming-oriented and binds steps to files/functions/variables/topics/state.
- **DOC-C1 [BLOCKING]** No ordinary successful task ending says the whole executor must wait for a new user command.
- **DOC-C2 [BLOCKING]** All three documents agree: one worker handles one task, then returns to the executor; sequential automatic progression is allowed if no gate is active.
- **DOC-C3 [BLOCKING]** Task 01's folder skeleton includes every later required tool, including `run_batch.py`.

The three documents may be called **DONE** only after all DOC-* checks pass.

