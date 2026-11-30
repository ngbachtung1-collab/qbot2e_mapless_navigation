# Task 12 acceptance — PASS

Each run-mode launch now records one row in `results/trial_results.csv` after
the existing production evaluator flushes its terminal metrics row. The recorder
does not decide an outcome. It maps production `success`, `collision`,
`timeout`, and `deadlock` directly to one terminal flag, retains every outcome,
and prevents a duplicate row for the same launch run ID.

The row includes frozen scenario seed/checksum and the SHA-256 ID of the loaded
checkpoint. Path length is calculated from the existing production trajectory
CSV. Time-to-goal is the production elapsed time for successes; it is blank for
other outcomes. Planner timing fields are blank because the production evaluator
publishes those samples as ROS telemetry and does not persist a timing CSV.

Verification on 2026-10-04:

- TEST-12.1–12.6 passed in unit tests and a live baseline/S025 evaluation.
- The live run produced exactly one `success` row with seed `3432`, path length
  `1.829878289 m`, production elapsed time `4.043556 s`, the frozen scenario
  checksum, and the accepted actor checkpoint ID.
- Collision, timeout, and deadlock mapping/retention are covered by unit tests.
- All 17 harness tests and package build passed. Production terminal behavior,
  actor inference, and command publication remain owned by the production
  evaluator.

Evidence: `/tmp/task12-live.log`; temporary session metrics and the matching
per-run result file are under `/tmp/qbot2e-real-test-S025-921ndqpd/`.
