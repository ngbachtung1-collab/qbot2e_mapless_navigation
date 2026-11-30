> **AI executor:** Read `START_HERE.md` first. Use heading-targeted reading; do not load this entire file unless the active task requires it.

# REAL_TEST REVAMP — TASK SPECIFICATION

## REVAMP OBJECTIVE

`real_test/` is a thin test harness around the existing QBot2e/TLD3 runtime. The robot must still execute the original production chain:

```text
Gazebo world
→ production observation publisher
→ production history construction
→ production TLD3 actor inference
→ production action scaling
→ production cmd_vel publication
→ Gazebo robot motion
→ production SUCCESS / COLLISION / TIMEOUT(/DEADLOCK) lifecycle
→ existing metric outputs
```

`real_test/` must NOT contain a copied controller, copied inference node, copied observation pipeline, copied reward function, copied replay buffer, or second episode manager.

Allowed additions only:

```text
world copies / world hyperparameters
scenario parameters
obstacle library
scenario generation + validation tools
launch/orchestration
result aggregation
plotting
metadata
```

## EXECUTOR NOTE — READ BEFORE EVERY TASK

Work on exactly **one task at a time**, but the overall executor may continue automatically after a task is fully accepted.

For each task:

```text
START WORKER
→ reread REVAMP OBJECTIVE
→ reread EXECUTOR NOTE
→ read only the active task
→ inspect the exact source files named by the task
→ implement only that task
→ run the task-specific tests in test.md
→ reread the active task
→ compare implementation against every acceptance criterion
→ if a criterion fails: stay in this worker, fix it, retest, reaudit
→ if all criteria pass: END WORKER
→ executor checks continuation gates
→ if clear: CREATE A NEW WORKER FOR THE NEXT DEPENDENCY-READY TASK
```

The restriction is therefore **one active task per worker**, not **one user command per task**.

Automatic progression is allowed only after the current task has fully passed its tests and acceptance audit.

Pause and wait for the user only when one of these continuation gates occurs:

```text
A. an authoritative production value cannot be recovered;
B. the next task would require an unapproved change to protected production behavior;
C. a genuine design choice is not specified by task.md, parameter.yaml, or production source;
D. the task explicitly requires visual/manual user judgment;
E. a regression failure cannot be fixed inside the active task's permitted scope;
F. the user explicitly asks to stop, inspect, or change direction.
```

Tasks must never overlap, and a current worker must never pre-implement later-task functionality.


## REVAMP SOURCE COVERAGE GATE

Before these three specification documents may be declared complete, audit them against the original `Revamp.md`.

Required coverage:

```text
R1  Visual test chain:
    Gazebo GUI → production observation/history → production actor inference →
    production action scaling/cmd_vel → visible robot motion →
    production SUCCESS/COLLISION/TIMEOUT terminal lifecycle.

R2  Two worlds only:
    copy the production world structure into BASELINE and LARGE_1P5;
    change only world/boundary hyperparameters for LARGE_1P5.

R3  Input-domain protection:
    bind the exact production variable/function names first;
    every world/scenario/launch path must preserve those inputs and must never create
    an independent normalization implementation.

R4  Scenario count:
    `real_test/parameter.yaml` is authoritative;
    default_count = 100, max_count = 140.

R5  Scenario progression:
    early scenarios contain 1 logical obstacle, then 2, then 3, then 4.

R6  Obstacle library:
    obstacle definitions live in `real_test/obstacle_library.yaml`;
    generation follows load library → choose type → place → validate → serialize.

R7  Technical random/freeze flow:
    seed comes from `parameter.yaml` → deterministic local RNG →
    exact coordinates generated → overlap/keepout rejected →
    feasibility validated → layout frozen in `scenarios.yaml` →
    stable Sxxx ID assigned.

R8  Visual inspect mode:
    selecting one scenario launches Gazebo GUI, runs real production inference,
    visibly moves the robot, reaches the production terminal condition,
    never auto-advances, and leaves the selected scene available to inspect.

R9  Technical run/result pipeline:
    concrete launch/config/result/summary/plot files are named and every flow
    preserves the existing inference/lifecycle chain.

RN  Programming-oriented wording:
    workflow steps must name concrete files, variables, functions, callbacks,
    topics, or state transitions rather than generic prose-only stages.
```

If any R1–R9/RN requirement is missing, ambiguous, or contradicted elsewhere, the documentation is **NOT DONE**.

---

# TASK 00 — Bind the production runtime interfaces

## Goal
Resolve the exact production files, topics, variables, functions, normalization limits, and lifecycle signals that `real_test/` must reuse without modification.

## Files to inspect first

Start with these known candidate files if present:

```text
/home/tung/qbot2e_path_planning/src/qbot2e_sim/scripts/qbot_observation.py
/home/tung/qbot2e_path_planning/src/qbot2e_sim/scripts/tld3_train_node_sim09.py
/home/tung/qbot2e_path_planning/src/qbot2e_sim/scripts/tld3_episode_manager.py
/home/tung/qbot2e_path_planning/src/qbot2e_sim/core/networks.py
/home/tung/qbot2e_path_planning/src/qbot2e_sim/core/td3.py
/home/tung/qbot2e_path_planning/src/qbot2e_sim/core/replay_buffer.py
/home/tung/qbot2e_path_planning/src/qbot2e_sim/params/qbot2e_sim09_training.yaml
```

If a current file has a different name, record the current exact path instead of forcing these names.

## Output file

```text
real_test/interface_bindings.yaml
```

## Required bindings

```yaml
production:
  main_launch_file: <exact path>
  world_argument_name: <exact launch arg>

observation:
  topic: <exact topic>
  message_type: <exact type>
  callback_or_builder: <exact function/method>
  observation_vector_field: <exact variable/field>
  depth_sector_variable: <exact variable>
  depth_sector_count: <source value>
  goal_distance_variable: <exact variable>
  goal_angle_variable: <exact variable>
  linear_velocity_variable: <exact variable>
  angular_velocity_variable: <exact variable>

history:
  builder_function: <exact function/method>
  history_variable: <exact variable>
  history_length: <source value>
  observation_dim: <source value>
  reset_function: <exact function/method>

normalization:
  goal_distance_function: <exact function/expression location>
  goal_distance_max_raw: <source value>
  goal_distance_clip: <source behavior>
  goal_angle_function: <exact source>
  depth_function: <exact source>
  velocity_function: <exact source>

inference:
  actor_object: <exact variable>
  actor_call: <exact function/expression>
  normalized_action_variable: <exact variable>
  scaling_function: <exact function/expression>
  cmd_vel_topic: <exact topic>

episode:
  start_source: <exact callback/topic/state>
  success_source: <exact callback/topic/state>
  collision_source: <exact callback/topic/state>
  timeout_source: <exact callback/topic/state>
  deadlock_source: <exact source or null>
  reset_function: <exact function/method>

metrics:
  collector: <exact file/class>
  result_output: <exact current output path or topic>
```

## Programming flow

```text
open qbot_observation.py
→ bind exact observation variables/functions
→ trace caller into training/inference node
→ bind exact history tensor
→ trace history tensor into actor call
→ bind normalized actor output
→ trace action scaling into cmd_vel publication
→ trace episode manager terminal signals
→ trace metric collector output
→ write interface_bindings.yaml
```

## Acceptance criteria

```text
no <guess> placeholders remain for required runtime bindings
all exact paths exist
all exact functions/variables can be located in source
goal-distance normalization and upper bound are known
history shape is known
actor call is known
terminal SUCCESS/COLLISION/TIMEOUT sources are known
real_test has not modified production code
```

When accepted: END WORKER → return PASS + artifacts to the executor. If no continuation gate is active, the executor may create the next dependency-ready worker.

---

# TASK 01 — Delete old real_test and create the thin folder skeleton

## Goal
Replace the old `real_test/` with a minimal structure that contains no copied runtime implementation.

## Project-side action
Delete:

```text
/home/tung/qbot2e_path_planning/src/qbot2e_sim/real_test/
```

unless the user explicitly requests old results to be archived first.

Create:

```text
qbot2e_sim/
└── real_test/
    ├── task.md
    ├── test.md
    ├── execution.md
    ├── interface_bindings.yaml
    ├── parameter.yaml
    ├── obstacle_library.yaml
    ├── launch/
    │   └── real_test.launch.py
    ├── worlds/
    │   ├── baseline.world
    │   └── large_1p5.world
    ├── scenarios/
    │   └── scenarios.yaml
    ├── tools/
    │   ├── generate_scenarios.py
    │   ├── validate_scenarios.py
    │   ├── run_batch.py
    │   ├── summarize_results.py
    │   └── plot_results.py
    └── results/
        ├── trial_results.csv
        ├── summary.csv
        └── plots/
```

At this task, create only the folder/files required for structure. Do not implement later-task logic yet.

## Acceptance criteria

```text
old real_test content removed
new folder tree matches specification
no actor/controller/observation/replay source copied into real_test
production scripts folder unchanged
```

When accepted: END WORKER → return PASS + artifacts to the executor. If no continuation gate is active, the executor may create the next dependency-ready worker.

---

# TASK 02 — Create the two world instances by copying the existing world structure

## Goal
Create exactly two world instances: `baseline` and `large_1p5`. Do not redesign the Gazebo world from scratch.

## Source
From `interface_bindings.yaml`, use:

```text
production.main_launch_file
production.world_argument_name
```

Then locate the exact world file loaded by the production launch.

## Required implementation
Copy the existing production world structure into:

```text
real_test/worlds/baseline.world
```

Copy `baseline.world` into:

```text
real_test/worlds/large_1p5.world
```

For `baseline.world`, preserve production dimensions and all runtime-relevant models.

For `large_1p5.world`:

```text
world usable width  = 1.5 × baseline usable width
world usable height = 1.5 × baseline usable height
```

Change only world-boundary hyperparameters:

```text
ground-plane dimensions if finite
boundary-wall positions
boundary-wall lengths
other outer-boundary dimensions required by the copied world
```

Do NOT scale robot, camera, obstacles, goal, local start-goal geometry, physics parameters, controller parameters, or normalization constants.

## parameter.yaml fields

```yaml
instances:
  baseline:
    world_file: worlds/baseline.world
    scale: 1.0
    width_m: <source-derived>
    height_m: <source-derived>

  large_1p5:
    world_file: worlds/large_1p5.world
    scale: 1.5
    width_m: <1.5 * baseline>
    height_m: <1.5 * baseline>
```

## Programming flow

```text
read production.main_launch_file
→ resolve production world path
→ copy source world → baseline.world
→ identify boundary SDF elements
→ record baseline width/height
→ copy baseline.world → large_1p5.world
→ multiply boundary dimensions/poses only
→ write resolved dimensions to parameter.yaml
→ launch each world with production stack for a smoke check
```

## Acceptance criteria

```text
exactly two world classes exist
baseline visually matches original production world structure
large_1p5 is visibly 1.5× in usable boundary width/height
robot/sensor/physics unchanged
production inference can run in both
```

When accepted: END WORKER → return PASS + artifacts to the executor. If no continuation gate is active, the executor may create the next dependency-ready worker.

---

# TASK 03 — Lock the trained input-domain contract

## Goal
Make it impossible for scenario generation or world copying to silently violate the trained input range.

## Source identifiers
Use the exact bindings from `real_test/interface_bindings.yaml`, especially:

```text
normalization.goal_distance_function
normalization.goal_distance_max_raw
normalization.goal_distance_clip
observation.goal_distance_variable
observation.goal_angle_variable
observation.depth_sector_variable
observation.linear_velocity_variable
observation.angular_velocity_variable
history.history_variable
history.history_length
```

## parameter.yaml fields

```yaml
input_contract:
  goal_distance_max_raw: <exact source value>
  goal_distance_clip: <exact source behavior>
  history_length: <exact source value>
  observation_dim: <exact source value>
  enforce_initial_goal_distance: true
  enforce_start_goal_pair_equivalence: true
  alter_production_normalization: false
```

## Contract
For every generated `ScenarioRecord`:

```text
raw_goal_distance = sqrt((goal_x-start_x)^2 + (goal_y-start_y)^2)
```

Require:

```text
raw_goal_distance <= input_contract.goal_distance_max_raw
```

unless production source defines a stricter valid range.

The same `ScenarioRecord` is used in `baseline` and `large_1p5`, therefore initial raw goal distance and goal angle must match within floating-point tolerance.

No function in `real_test/` may rescale, renormalize, or clip actor inputs independently. Every test-side check must reference the exact variable/function bindings written by Task 00, including `observation.goal_distance_variable`, `observation.goal_angle_variable`, `observation.depth_sector_variable`, `observation.linear_velocity_variable`, `observation.angular_velocity_variable`, and the corresponding `normalization.*` bindings.

## Programming flow

```text
load interface_bindings.yaml
→ bind exact normalization constants/functions
→ write input_contract in parameter.yaml
→ add contract check callable to validate_scenarios.py
→ feed ScenarioRecord.start / ScenarioRecord.goal
→ compute raw goal distance
→ compare with source-derived max
→ reject invalid scenario before Gazebo
```

## Acceptance criteria

```text
all exact source variables/functions named
no independent real_test normalization function
scenario validator rejects out-of-contract goal distance
baseline and large instance use identical ScenarioRecord
```

When accepted: END WORKER → return PASS + artifacts to the executor. If no continuation gate is active, the executor may create the next dependency-ready worker.

---

# TASK 04 — Create parameter.yaml

## Goal
Centralize scenario count, seed, generation stages, placement margins, and run defaults.

## File

```text
real_test/parameter.yaml
```

## Required configuration

```yaml
scenario_generation:
  default_count: 100
  max_count: 140
  base_seed: 3407
  freeze_generated_layouts: true

  stages:
    - name: single_obstacle
      first_id: 1
      last_id: 20
      obstacle_count: 1

    - name: two_obstacles
      first_id: 21
      last_id: 45
      obstacle_count: 2

    - name: three_obstacles
      first_id: 46
      last_id: 75
      obstacle_count: 3

    - name: four_obstacles
      first_id: 76
      last_id: 100
      obstacle_count: 4

  optional_extension:
    first_id: 101
    last_id: 140
    obstacle_count_min: 2
    obstacle_count_max: 4

placement:
  obstacle_clearance_m: <resolve after robot footprint audit>
  start_keepout_m: <resolve>
  goal_keepout_m: <resolve>
  boundary_keepout_m: <resolve>
  max_sampling_attempts_per_obstacle: 500

run:
  instance: baseline
  scenario: S001
  mode: inspect
```

Rules:

```text
default_count = 100
max_count = 140
scenario IDs use S001 ... S140
```

## Acceptance criteria

```text
parameter.yaml is the single source for scenario count and seed
default exactly 100
hard maximum exactly 140
stage ranges cover S001-S100 exactly with no overlap
```

When accepted: END WORKER → return PASS + artifacts to the executor. If no continuation gate is active, the executor may create the next dependency-ready worker.

---

# TASK 05 — Create obstacle_library.yaml

## Goal
Define reusable obstacle primitives/composites in one file and remove geometry magic constants from the generator.

## File

```text
real_test/obstacle_library.yaml
```

## Required entries

```yaml
obstacles:
  small_box:
    primitive: box
    size_xyz: [0.50, 0.50, <existing_obstacle_height>]

  medium_box:
    primitive: box
    size_xyz: [0.80, 0.80, <existing_obstacle_height>]

  large_box:
    primitive: box
    size_xyz: [1.20, 1.20, <existing_obstacle_height>]

  long_bar:
    primitive: box
    size_xyz: [1.60, 0.35, <existing_obstacle_height>]

  l_shape:
    primitive: composite
    members:
      - type: box
        size_xyz: [1.20, 0.30, <existing_obstacle_height>]
        local_pose: <freeze>
      - type: box
        size_xyz: [1.20, 0.30, <existing_obstacle_height>]
        local_pose: <freeze 90-degree L>

  v_shape:
    primitive: composite
    members:
      - type: box
        size_xyz: [1.20, 0.30, <existing_obstacle_height>]
        local_yaw_deg: -35
      - type: box
        size_xyz: [1.20, 0.30, <existing_obstacle_height>]
        local_yaw_deg: 35
```

The numerical sizes are recommended defaults. Validate them against the actual baseline world and robot footprint before freezing.

## Implementation flow

```text
generate_scenarios.py
→ load obstacle_library.yaml
→ choose obstacle type
→ copy geometry record
→ assign world pose
→ emit ScenarioObstacle record
```

## Acceptance criteria

```text
small/medium/large/long/L/V all defined
generator imports dimensions from obstacle_library.yaml
Gazebo collision geometry matches library dimensions
no obstacle-size magic constants in generator
```

When accepted: END WORKER → return PASS + artifacts to the executor. If no continuation gate is active, the executor may create the next dependency-ready worker.

---

# TASK 06 — Implement deterministic scenario generation and frozen coordinates

## Goal
Generate the default 100 fixed scenarios from `parameter.yaml`, with deterministic random seeds and exact coordinates stored in `scenarios.yaml`.

## Files

```text
real_test/tools/generate_scenarios.py
real_test/scenarios/scenarios.yaml
```

## Required record

```yaml
scenario_id: S001
seed: <integer>
start:
  x: <float>
  y: <float>
  yaw: <float>
goal:
  x: <float>
  y: <float>
obstacles:
  - obstacle_id: O01
    library_key: small_box
    x: <float>
    y: <float>
    yaw: <float>
```

Composite geometry stays in `obstacle_library.yaml`.

## Seed logic

```python
scenario_seed = base_seed + scenario_index
rng = random.Random(scenario_seed)
```

or equivalent deterministic local RNG. Do not use unseeded global randomness.

## Stage logic

```text
S001-S020 → exactly 1 logical obstacle
S021-S045 → exactly 2
S046-S075 → exactly 3
S076-S100 → exactly 4
```

Obstacle types are sampled from:

```text
small_box
medium_box
large_box
long_bar
l_shape
v_shape
```

## Coordinate placement algorithm

```text
sample obstacle library key
→ sample x,y,yaw inside COMMON_SCENARIO_REGION
→ expand footprint by placement.obstacle_clearance_m
→ reject if overlap with any accepted obstacle
→ reject if overlap with start_keepout
→ reject if overlap with goal_keepout
→ reject if outside boundary_keepout
→ accept otherwise
```

Use oriented/composite geometry for L/V collision checks.

`COMMON_SCENARIO_REGION` must fit in both worlds.

Before any generated record is frozen:

```text
ScenarioRecord
→ pass to `real_test/tools/validate_scenarios.py`
→ validate input-domain contract
→ validate obstacle/start/goal/boundary separation
→ validate static route feasibility
→ if any check FAILS: reject and regenerate using the deterministic scenario seed
→ if every check PASSES: mark ScenarioRecord validator-PASS
→ only a validator-PASS ScenarioRecord may proceed to freeze
```

## Freeze rule
Once validator-PASS, write the exact coordinates and seed to `scenarios.yaml`. The frozen record is immutable during run/inspect. Runtime selection is YAML lookup, not RNG regeneration.

## Acceptance criteria

```text
S001-S100 generated by default
each stores exact coordinates and seed
same seed reproduces same layout
no obstacle/start/goal overlap
same ScenarioRecord valid in both worlds
stage obstacle counts exact
count <=140
```

When accepted: END WORKER → return PASS + artifacts to the executor. If no continuation gate is active, the executor may create the next dependency-ready worker.

---

# TASK 07 — Validate physical feasibility before freezing scenarios

## Goal
Reject collision-invalid layouts or layouts with no usable route.

## File

```text
real_test/tools/validate_scenarios.py
```

## Required checks

```text
validate ID/seed
validate start/goal inside COMMON_SCENARIO_REGION
validate start-goal input contract
validate obstacle-to-obstacle separation
validate obstacle-to-start separation
validate obstacle-to-goal separation
validate boundary keepout
validate geometry in baseline.world
validate geometry in large_1p5.world
```

Route feasibility must use test-only geometry or an existing project utility, not the TLD3 actor.

Recommended flow:

```text
ScenarioRecord
→ rasterize static collision footprints to occupancy grid
→ inflate by robot collision footprint
→ mark start and goal
→ run BFS/A* connectivity as feasibility validator only
→ PASS or reject/regenerate before freeze
```

The validator must never publish robot commands.

After all default scenarios pass, write the scenario checksum to `evaluation_manifest.yaml`.

## Acceptance criteria

```text
100/100 scenarios geometrically valid
100/100 have a route
checksum frozen
validator never publishes cmd_vel
```

When accepted: END WORKER → return PASS + artifacts to the executor. If no continuation gate is active, the executor may create the next dependency-ready worker.

---

# TASK 08 — Implement the single launch orchestrator

## Goal
Launch selected world + frozen scenario while reusing production inference.

## File

```text
real_test/launch/real_test.launch.py
```

## Required launch arguments

```text
instance := baseline | large_1p5
scenario := S001 ... S140
mode := inspect | run
gui := true | false   # optional convenience
```

## Programming flow

```text
LaunchConfiguration("instance")
→ parameter.yaml.instances[instance].world_file
→ select baseline.world or large_1p5.world

LaunchConfiguration("scenario")
→ load scenarios.yaml
→ get exact ScenarioRecord

LaunchConfiguration("mode")
→ configure orchestration behavior only

selected world + ScenarioRecord
→ include production.main_launch_file from interface_bindings.yaml
→ pass production world argument
→ pass fixed start/goal/obstacle data through existing scenario interface
→ start production observation/inference/episode/metrics unchanged
```

If production scenario manager cannot consume fixed obstacle records, Task 08 may generate a temporary selected world from the frozen `ScenarioRecord`, but production inference remains unmodified.

Forbidden:

```text
new actor class
new observation callback
new history buffer
new cmd_vel publisher
new success/collision/timeout implementation
```

## Acceptance criteria

```text
one launch entry point
required args work
production inference reused
no competing cmd_vel publisher
S037 resolves exact stored S037
```

When accepted: END WORKER → return PASS + artifacts to the executor. If no continuation gate is active, the executor may create the next dependency-ready worker.

---

# TASK 09 — Implement VISUAL inspect mode

## Goal
Let the user cherry-pick one scenario and visually watch the real Gazebo robot execute network inference.

Example:

```bash
ros2 launch qbot2e_sim real_test.launch.py \
  instance:=baseline \
  scenario:=S037 \
  mode:=inspect \
  gui:=true
```

## Required runtime flow

```text
real_test.launch.py
→ load selected world
→ load frozen S037
→ start Gazebo GUI
→ reset robot/start/goal/obstacles to S037
→ start production observation publisher
→ start production TLD3 inference
→ actor publishes normal velocity commands
→ robot visibly moves in Gazebo
→ production lifecycle detects SUCCESS / COLLISION / TIMEOUT
→ stop robot through production lifecycle
→ KEEP Gazebo GUI alive
→ DO NOT auto-advance to S038
→ allow user to inspect terminal scene visually
```

At scenario start print once:

```text
instance
scenario_id
seed
start
goal
obstacle IDs/types/poses
```

Logs are secondary; Gazebo motion is mandatory. The visible robot motion must come from the existing production actor inference → production action scaling → production cmd_vel path, not a test-side publisher.

## Acceptance criteria

```text
GUI visible
robot moves under actual network inference
scenario remains selected
terminal outcome from production lifecycle
no auto-advance
Gazebo stays open after terminal state
relaunch reproduces exact scene
```

When accepted: END WORKER → return PASS + artifacts to the executor. If no continuation gate is active, the executor may create the next dependency-ready worker.

---

# TASK 10 — Implement RUN mode without duplicating inference logic

## Goal
Execute one official scenario while preserving production behavior.

Example:

```bash
ros2 launch qbot2e_sim real_test.launch.py \
  instance:=large_1p5 \
  scenario:=S037 \
  mode:=run \
  gui:=false
```

## Runtime flow

```text
resolve instance
→ resolve frozen ScenarioRecord
→ launch production stack
→ reset to stored start/goal/obstacles
→ wait for production inference
→ wait for production terminal event
→ read production metric outcome
→ write one result record
→ clean shutdown
```

No run-mode function may call the actor directly.

## Acceptance criteria

```text
one run = one frozen scenario-instance pair
actor inference path identical to production
terminal event authoritative
one result row only
clean shutdown
```

When accepted: END WORKER → return PASS + artifacts to the executor. If no continuation gate is active, the executor may create the next dependency-ready worker.

---

# TASK 11 — Batch orchestration for the default 100 scenarios

## Goal
Run the frozen set without embedding robot logic in the batch tool.

## File

```text
real_test/tools/run_batch.py
```

Allowed responsibility: repeated `real_test.launch.py` invocations only.

Forbidden:

```text
import actor and call predict
publish cmd_vel
build observations
decide collision/success
```

Required batch options:

```text
--instance baseline
--instance large_1p5
--scenario-range S001:S100
```

Recommended paired loop:

```text
for S001...S100:
    run baseline/Sxxx
    run large_1p5/Sxxx
```

## Acceptance criteria

```text
default batch covers exactly S001-S100
never regenerates a scenario
uses launch orchestrator every time
failed trial retained
can resume from explicit Sxxx without mutating prior results
```

When accepted: END WORKER → return PASS + artifacts to the executor. If no continuation gate is active, the executor may create the next dependency-ready worker.

---

# TASK 12 — Record official results using the existing lifecycle

## Goal
Store authoritative terminal outcomes/metrics with scenario traceability.

## File

```text
real_test/results/trial_results.csv
```

## Required fields

```text
instance
scenario_id
seed
success
collision
timeout
deadlock
terminal_reason
path_length_m
time_to_goal_s
planner_compute_mean_ms
planner_compute_p95_ms
checkpoint_id
scenario_manifest_checksum
```

Use exact current metrics where available. If unavailable, leave blank rather than creating a parallel metric definition.

Terminal mapping:

```text
production SUCCESS   → success=1
production COLLISION → collision=1
production TIMEOUT   → timeout=1
production DEADLOCK  → deadlock=1
```

## Acceptance criteria

```text
every official run maps to one row
exactly one terminal condition true
scenario ID and instance always present
failed scenarios retained
row points to frozen scenario checksum
```

When accepted: END WORKER → return PASS + artifacts to the executor. If no continuation gate is active, the executor may create the next dependency-ready worker.

---

# TASK 13 — Summarize success/error counts

## File

```text
real_test/tools/summarize_results.py
```

## Output

```text
real_test/results/summary.csv
```

Per instance aggregate:

```text
total_count
success_count
collision_count
timeout_count
deadlock_count
error_count
success_rate
```

Per scenario pair:

```text
scenario_id
baseline_terminal_reason
large_1p5_terminal_reason
baseline_success
large_1p5_success
```

Required arithmetic:

```text
error_count = collision_count + timeout_count + deadlock_count
total_count = success_count + error_count
```

## Acceptance criteria

```text
summary generated only from trial_results.csv
arithmetic identities pass
S001-S100 individually traceable
```

When accepted: END WORKER → return PASS + artifacts to the executor. If no continuation gate is active, the executor may create the next dependency-ready worker.

---

# TASK 14 — Plot the official results

## File

```text
real_test/tools/plot_results.py
```

## Outputs

```text
real_test/results/plots/baseline_vs_large.png
real_test/results/plots/success_error_count.png
real_test/results/plots/error_breakdown.png
```

`baseline_vs_large.png`:

```text
x = baseline, large_1p5
bars = success_count, error_count
```

`success_error_count.png` must preserve Sxxx IDs so a failure can be cherry-picked.

`error_breakdown.png` shows collision/timeout/deadlock counts for both instances.

## Acceptance criteria

```text
plots use result data only
no interpolation/fabrication
labels retain scenario IDs
plotted totals equal CSV totals
```

When accepted: END WORKER → return PASS + artifacts to the executor. If no continuation gate is active, the executor may create the next dependency-ready worker.

---

# TASK 15 — Cherry-pick a failed scenario for diagnosis

## Goal
Use the same inspect path to reproduce any official failure.

Example input:

```text
instance = large_1p5
scenario = S083
```

Command:

```bash
ros2 launch qbot2e_sim real_test.launch.py \
  instance:=large_1p5 \
  scenario:=S083 \
  mode:=inspect \
  gui:=true
```

Do not change scenario coordinates, seed, obstacle geometry, start, goal, checkpoint, or normalization during diagnosis.

## Acceptance criteria

```text
scene matches official S083
robot visibly runs network inference
terminal behavior observable
official ScenarioRecord unchanged
```

When accepted: END WORKER → return PASS + artifacts to the executor. If no continuation gate is active, the executor may create the next dependency-ready worker.
