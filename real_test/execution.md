> **AI executor:** Read `START_HERE.md` first. Use heading-targeted reading; do not load this entire file unless the active task requires it.

# REAL_TEST REVAMP — EXECUTION WORKFLOW

## 0. WORKER MODEL

This document controls HOW work is executed.

The executor may process the revamp continuously, but only **one task worker may be active at a time**.

```text
EXECUTOR
    owns dependency order and continuation decisions

WORKER
    owns exactly one Task NN
```

A worker cannot silently absorb the next task.

---

# 1. MANDATORY PRE-TASK READ

Before every new worker starts:

```text
READ task.md:
    REVAMP OBJECTIVE
    EXECUTOR NOTE

READ active TASK NN only

READ test.md:
    TEST-NN only
    applicable REG tests
```

This read happens again for every new worker, including automatically spawned workers.

Do not start coding before the read completes.

---

# 2. TASK DISPATCH AND AUTOMATIC CONTINUATION

The executor selects the first requested/dependency-ready unfinished task.

Example:

```text
User: "Continue the real_test revamp."
```

Initial state:

```text
active_task = first dependency-ready unfinished task
worker_state = CREATED
```

After Task NN is accepted:

```text
END Task NN worker
→ executor evaluates continuation gates
→ select next dependency-ready unfinished task
→ CREATE NEW worker
```

No extra user command is required for ordinary progression.

The executor pauses only when one of these gates is active:

```text
GATE_A  required authoritative source value is unresolved
GATE_B  next task would require changing protected production behavior
GATE_C  a genuine design choice is underspecified
GATE_D  visual/manual user judgment is explicitly required
GATE_E  a regression failure cannot be corrected within active-task scope
GATE_F  user explicitly requests pause/inspection
GATE_G  a required dependency artifact failed acceptance
```

When a gate triggers:

```text
executor_state = PAUSED
→ report exact gate
→ report active/next task
→ report missing decision/evidence
→ wait for user
```

---

# 3. WORKER START AND SCOPE

For selected Task NN:

```text
worker_state = RUNNING
```

The worker performs:

```text
A. inspect source/files explicitly named by Task NN
B. resolve exact identifiers required by Task NN
C. implement only Task NN outputs
D. run TEST-NN and applicable REG tests
E. reread Task NN
F. audit every acceptance criterion
```

If Task NN depends on an earlier accepted artifact, reuse it.

If that artifact is missing or invalid:

```text
worker_state = BLOCKED
→ return dependency failure to executor
```

The executor may schedule an unmet dependency if it is already specified by the revamp. Otherwise it pauses.

Do not silently implement several tasks inside one worker.

A small corrective change to an already-accepted dependency is allowed only when:

```text
the change is necessary for the active task
AND
the dependency's regression tests are rerun
AND
the correction does not implement future-task scope
```

Document such corrections.

---

# 4. PROGRAMMING-ORIENTED EXECUTION

Every action binds to a concrete file/function/variable.

Bad:

```text
"get data from Gazebo"
```

Required:

```text
load observation.topic from interface_bindings.yaml
→ verify production node publishes that topic
→ reuse production subscriber path
```

Bad:

```text
"make random scenarios"
```

Required:

```text
open real_test/parameter.yaml
→ read scenario_generation.base_seed
→ compute scenario_seed = base_seed + scenario_index
→ create local RNG
→ load real_test/obstacle_library.yaml
→ sample library_key
→ sample pose
→ call overlap validator
→ serialize accepted ScenarioRecord
```

Bad:

```text
"inspect visually"
```

Required:

```text
real_test.launch.py(mode="inspect")
→ select world from parameter.yaml.instances
→ select ScenarioRecord from scenarios.yaml
→ include production.main_launch_file
→ start Gazebo GUI
→ start production inference
→ keep GUI alive after production terminal event
```

---

# 5. TASK TEST PHASE

After implementation:

```text
worker_state = TESTING
```

Run:

```text
TEST-NN.*
```

plus applicable:

```text
REG-*
```

Do not run future-task tests as a substitute for current acceptance.

For each failed test:

```text
record test ID
→ identify exact file/function causing failure
→ worker_state = RUNNING
→ fix only current-task implementation
→ rerun current-task tests
```

Repeat until all blocking tests pass or an external blocker is reached.

---

# 6. MANDATORY TASK RE-READ

Passing tests is not enough.

After all Task NN tests pass:

```text
worker_state = AUDIT
```

Re-read the full selected Task NN from `task.md`.

Create an internal checklist from every `Acceptance criteria` statement and compare against the actual implementation.

Required outcome:

```text
criterion 1 = PASS
criterion 2 = PASS
...
criterion N = PASS
```

If any criterion fails:

```text
worker_state = RUNNING
→ fix
→ rerun tests
→ reread task
→ audit again
```

---

# 7. TASK COMPLETION

A task may finish only when:

```text
all TEST-NN BLOCKING tests PASS
all applicable REG tests PASS
all Task NN acceptance criteria PASS
```

Then:

```text
worker_state = FINISHED
```

The worker reports to the executor:

```text
Task NN completed
files changed
tests passed
acceptance audit passed
artifact/result paths
continuation_gate = NONE | <gate>
```

Then:

```text
END WORKER
```

If:

```text
continuation_gate = NONE
```

the executor immediately selects the next dependency-ready unfinished task and creates a new worker.

If a continuation gate is present, the executor pauses and reports the exact blocker to the user.

---

# 8. BLOCKING CONDITION

A worker must stop rather than guess if it cannot recover an authoritative value required by the selected task.

Examples:

```text
production world file cannot be located
goal-distance normalization constant cannot be located
production actor call cannot be identified
production terminal lifecycle source is ambiguous
```

Required behavior:

```text
worker_state = BLOCKED
identify exact missing binding
identify source files already inspected
END WORKER
return blocker to executor
```

The executor then:

```text
if blocker is an already-specified unmet dependency:
    schedule that dependency worker
else:
    pause and ask the user only for the missing decision/evidence
```

Do not replace unknown production identifiers with invented names.

---

# 9. REVAMP TASK DEPENDENCY GRAPH

```text
Task 00  Production interface bindings
   ↓
Task 01  Clean folder skeleton
   ↓
Task 02  Two copied world instances
   ↓
Task 03  Input-domain contract
   ↓
Task 04  parameter.yaml
   ↓
Task 05  obstacle_library.yaml
   ↓
Task 06  deterministic scenario generation
   ↓
Task 07  scenario feasibility + freeze
   ↓
Task 08  launch orchestrator
   ├──────────────┐
   ↓              ↓
Task 09           Task 10
Inspect           Run
                   ↓
                 Task 11
                 Batch
                   ↓
                 Task 12
                 Results
                   ↓
                 Task 13
                 Summary
                   ↓
                 Task 14
                 Plots
                   ↓
                 Task 15
                 Cherry-pick diagnosis
```

This graph expresses dependencies and the default automatic progression order. Progression is allowed only after the active worker passes its task tests, regression tests, and acceptance audit, and only when no continuation gate is active.

---

# 10. EXAMPLE — TASK 06 WORKER

User command:

```text
Execute Task 06.
```

Worker flow:

```text
READ REVAMP OBJECTIVE
→ READ EXECUTOR NOTE
→ READ Task 06
→ READ TEST-06
→ open parameter.yaml
→ open obstacle_library.yaml
→ open interface_bindings.yaml
→ implement generate_scenarios.py
→ generate scenarios.yaml
→ run TEST-06.1 ... TEST-06.9
→ fix until all pass
→ reread Task 06
→ audit all Task 06 acceptance criteria
→ mark Task 06 FINISHED
→ report to executor
→ END Task 06 worker
→ executor checks continuation gates
→ if clear, CREATE Task 07 worker
```

The Task 06 worker itself must NOT execute Task 07.

---

# 11. EXAMPLE — TASK 09 VISUAL INSPECTION WORKER

User command:

```text
Execute Task 09.
```

Worker flow:

```text
READ REVAMP OBJECTIVE
→ READ EXECUTOR NOTE
→ READ Task 09
→ READ TEST-09
→ inspect existing real_test.launch.py
→ bind mode="inspect"
→ ensure Gazebo GUI starts
→ ensure production inference node starts
→ ensure robot visibly moves
→ ensure terminal event comes from production lifecycle
→ ensure GUI remains open
→ ensure no auto-advance
→ run TEST-09
→ reread Task 09
→ audit acceptance criteria
→ FINISH Task 09 worker
→ return to executor
→ continue only if no visual/manual gate remains
```

---

# 12. OFFICIAL RUN LOGIC

When Task 10/11 are eventually executed, the runtime chain remains:

```text
parameter.yaml instance selection
→ selected copied world
→ frozen ScenarioRecord
→ production launch
→ production observation
→ production history tensor
→ production actor inference
→ production action scaling
→ production cmd_vel
→ Gazebo motion
→ production terminal lifecycle
→ existing metrics
→ real_test result record
```

Any replacement actor/observation/controller layer is a revamp failure.

---

# 13. VISUAL INSPECTION LOGIC

`mode=inspect` means:

```text
selected frozen scene
→ Gazebo GUI visible
→ actor inference active
→ robot moving
→ user watches behavior
→ terminal event occurs
→ robot stops through production lifecycle
→ GUI remains open
→ no automatic scenario change
```

It must never mean “print metadata only”.

---

# 14. SCENARIO FREEZE LOGIC

Scenario generation occurs only in Task 06/07.

Official run/inspect:

```text
scenario_id
→ YAML lookup
→ exact stored coordinates
```

NOT:

```text
scenario_id
→ random.seed(...)
→ regenerate during launch
```

The seed is provenance, not runtime randomness.

---

# 15. RESULT TRACEABILITY

Every official result must permit this reverse lookup:

```text
trial result row
→ scenario_id
→ scenarios.yaml ScenarioRecord
→ seed
→ exact obstacle coordinates
→ exact start/goal
→ selected world instance
→ exact checkpoint
```

This is mandatory for cherry-pick diagnosis.

---

# 16. FINAL SYSTEM STATE

After all tasks have eventually been completed across sequential accepted workers:

```text
real_test/
├── interface_bindings.yaml
├── parameter.yaml
├── obstacle_library.yaml
├── launch/real_test.launch.py
├── worlds/
│   ├── baseline.world
│   └── large_1p5.world
├── scenarios/scenarios.yaml
├── tools/
│   ├── generate_scenarios.py
│   ├── validate_scenarios.py
│   ├── run_batch.py
│   ├── summarize_results.py
│   └── plot_results.py
└── results/
```

The actual robot-control chain remains in production package code.

---

# 17. CONTINUATION / STOP RULE

After a task is accepted:

```text
DO NOT:
keep the same worker alive for the next task
prebuild future-task functionality inside the current task
skip the next task's mandatory reread
skip the next task's test/audit cycle
```

Instead:

```text
FINISH CURRENT WORKER
→ REPORT TO EXECUTOR
→ CHECK CONTINUATION GATES
```

If no gate is active:

```text
CREATE NEXT WORKER
→ reread REVAMP OBJECTIVE
→ reread EXECUTOR NOTE
→ execute the next dependency-ready task
```

Pause only when:

```text
a continuation gate is active
or
the user explicitly requests a pause
or
all requested revamp tasks are complete
```

This preserves strict task isolation while allowing the overall revamp to progress without requiring a manual user command after every successful task.

# 18. SPECIFICATION-AUTHOR COMPLETION AUDIT

This section applies when authoring/revising `task.md`, `test.md`, and `execution.md`.

Do not declare the three documents finished just because files were generated.

Required authoring flow:

```text
READ original Revamp.md objective
→ READ original NOTE
→ map every Revamp request to a concrete task.md section
→ verify every task acceptance criterion has blocking tests in test.md
→ verify every task has a programming-oriented worker flow in execution.md
→ run the DOCUMENT-LEVEL REVAMP COVERAGE TEST
→ search all three files for contradictory continuation rules
→ fix missing/contradictory requirements
→ reread original Revamp.md
→ rerun the coverage audit
→ only when every DOC-* check passes:
      declare task.md + test.md + execution.md DONE
```

Mandatory contradiction search:

```text
ordinary-success text containing:
    an unconditional "END WORKER + wait" instruction after ordinary success
    an unconditional wait-for-user-command instruction after ordinary success
    a statement that automatic progression is forbidden
    a statement that no next task may start after ordinary success
```

Allowed behavior after ordinary success is:

```text
END CURRENT WORKER
→ return PASS/artifacts to executor
→ executor checks continuation gates
→ create next dependency-ready worker if clear
```

When the documentation is declared DONE, explicitly state that this final Revamp coverage audit passed.

