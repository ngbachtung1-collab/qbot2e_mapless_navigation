# Task 11 acceptance — PASS

`run_batch.py` reads only the frozen `scenarios.yaml` IDs and executes every
pair by invoking:

```text
ros2 launch qbot2e_sim real_test.launch.py instance:=… scenario:=… mode:=run gui:=false
```

The default dry-run plan contains exactly 200 invocations: baseline then
large_1p5 for each S001 through S100. It neither imports actor/network modules
nor publishes commands. It does not regenerate a scenario.

The append-only batch journal records every launch attempt. A launch that exits
without a production result is retained as `failed`; subsequent trials continue
unless `--stop-on-failure` is chosen. `--resume-from Sxxx` builds a new plan at
that ID and appends only those later rows, leaving prior rows byte-for-byte
unchanged. The journal is batch-operational evidence; Task 12 owns official
result recording.

Verification on 2026-10-04:

- TEST-11.1: default plan is 200 pairs and exactly S001–S100.
- TEST-11.2: each plan entry uses the installed `real_test.launch.py` in run
  mode.
- TEST-11.3/11.4: static scan finds no actor/network imports or velocity
  publication in the batch tool.
- TEST-11.5: mocked failed launch produces an append-only failed journal row.
- TEST-11.6: resume starts from the requested Sxxx and does not modify prior
  journal rows.
- A live baseline/S025 batch run captured one production `success` result and
  exited cleanly. Evidence: `/tmp/task11-live.log` and
  `/tmp/task11-live-journal.csv`.
- All 15 harness unit tests and package build passed.
