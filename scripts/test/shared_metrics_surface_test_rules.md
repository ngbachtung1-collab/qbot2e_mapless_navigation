# Shared Metrics Software Surface Test Rules

This is the repository-local verification checklist derived from the supplied
shared-metrics specification. Production code lives in `scripts/`; all tests
and this checklist live in `scripts/test/`.

1. One collector and aggregator serve TLD3, APF, and DWA.
2. Trial identity is `(controller, scenario, trial_id)` with seed and start time.
3. Every trial has exactly one final primary outcome.
4. Success is represented only by a `SUCCESS` terminal event.
5. Collision is represented only by a `COLLISION` terminal event.
6. Deadlock may be reported only when an explicit project criterion exists; otherwise timeout is used.
7. Success rate is successful trials divided by total trials.
8. Collision rate is collision trials divided by total trials.
9. Deadlock/timeout rate combines those two terminal categories.
10. The three reported primary rates sum to one.
11. Path length starts at zero at the authoritative trial start.
12. Each path increment is `hypot(dx, dy)` from odometry.
13. Path length is the sum of all trial-local increments.
14. Failed paths are excluded from aggregate path statistics.
15. Successful paths are included in aggregate path statistics.
16. Time-to-goal starts after reset/setup completes.
17. Time-to-goal stops at the authoritative success event.
18. Time-to-goal statistics contain successful trials only.
19. Planner timing uses a high-resolution monotonic clock.
20. Timing starts after planner input is ready and immediately before computation.
21. Timing stops when the action is ready, before publication and logging.
22. TLD3, APF, and DWA use the same timing helper.
23. Computation time is recorded in milliseconds.
24. A deadline miss is strictly greater than `1000/30 ms`.
25. Trial CSV schema exactly matches the specified twelve fields.
26. Timing CSV schema exactly matches the specified six fields.
27. Final trial rows are unique by trial identity.
28. Timing cycles are unique by trial identity plus cycle id.
29. Every timing row links to a known trial.
30. Trial planner-cycle counts equal linked timing-row counts.
31. Aggregation groups by controller and scenario.
32. Controller groups never mix.
33. Scenario groups never mix.
34. Successful path statistics report mean, median, and population standard deviation.
35. Successful time-to-goal statistics report mean, median, and population standard deviation.
36. Computation statistics report mean, minimum, maximum, p95, and p99.
37. Deadline-miss rate is misses divided by timing cycles.
38. Comparative inputs must preserve identical trial metadata.
39. Metrics code is controller-independent.
40. No controller-specific duplicate metric implementation is introduced.
41. Repeated aggregation of identical inputs is deterministic.
42. Missing required data is rejected; unavailable optional failure-path data stays blank.
43. Non-finite numeric input is rejected.
44. Outcome labels and one-hot flags must agree.
45. Every rule must pass before comparative Gazebo runs.
