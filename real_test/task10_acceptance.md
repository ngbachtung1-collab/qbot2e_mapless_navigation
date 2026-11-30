# Task 10 acceptance — PASS

Accepted 2026-10-04 after Task 09 visual confirmation. Run mode includes the
unchanged production evaluator with exactly one frozen case and one repetition.
It reads the evaluator's flushed terminal CSV row, validates its identity and
outcome, and atomically captures exactly one row to the session's `result.csv`.
Repeated capture is idempotent; mismatching/multiple rows fail. Missing results
fail after 300 wall-clock seconds without inventing an episode outcome.

After capture, the isolated Gazebo `/server_control` service receives `stop: true`
before ROS launch shutdown. A failed stop process raises an error. Inspect mode
retains its existing scene-holding behavior. The session YAML identifies result
and original production metric paths. Official aggregation/metadata remains for
the later result-recording task.

Tests and acceptance:

- TEST-10.1–10.5: baseline/S025 and large_1p5/S025 each completed exactly one
  production SUCCESS episode (60 steps), captured one matching result row, and
  exited launch with code 0. Gazebo and every ROS process finished cleanly,
  without SIGTERM escalation. No actor calls, new cmd_vel publishers, or terminal
  predicates were added. Production CSV outcome is authoritative.
- All 11 harness unit/clearance/isolation/spawn tests passed; stop callback
  success/failure handling passed. Simulation-09 and training-core regression
  scripts passed.
- REG-1: bounded normal production launch loaded its original cases/repetitions,
  completed the frontal collision episode and began the gate episode. Its
  outputs were redirected to temporary metrics, preserving existing results.
- REG-2–4: checkpoint, training YAML, observation, actor/evaluator/network and
  training source hashes match the accepted protected manifest. Previously
  authorized episode-manager safety changes were preserved.
- REG-5: orchestration only includes the original production stack and a Gazebo
  stop CLI process; no command publisher is introduced.
- Full Task 10 acceptance criteria reread and satisfied.

Evidence (temporary paths may be cleaned by the system):

- `/tmp/task10-final.log`: baseline clean run.
- `/tmp/qbot2e-real-test-S025-b0e9069e/result.csv`: baseline captured result.
- `/tmp/task10-stop.log`: large world clean run.
- `/tmp/qbot2e-real-test-S025-w6cahsba/result.csv`: large captured result.
- `/tmp/task10-reg.log`: normal production regression.

The initial sandbox launch could not access network interfaces and was rerun
outside the sandbox. An initial shutdown test exposed Gazebo's SIGINT-wrapper
hang; the server-control shutdown above resolved it before acceptance.
