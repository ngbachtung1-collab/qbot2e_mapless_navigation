# Scenario selection and robot spawn validation

The reported repeated scene was investigated after the Task 09 visual check
failed. An older Gazebo server was still running. Harness launches previously
shared the default Gazebo partition, `/world/lab` services, and ROS topics such
as `/odom` and `/cmd_vel`. This allowed runs to interfere despite separate CSV
and log files; the user's exact earlier sequence could not be reconstructed.

Each new harness launch now creates a unique Gazebo partition and leases a
separate ROS domain. The allocator avoids the inherited domain, domains leased
by other harness launches, and DDS port ranges still occupied by local processes.
Old user processes are not killed. The startup `[real_test][session]` message
identifies the selected scenario and a `session.yaml` file under its `/tmp`
runtime directory. That file records the world, adapter, metrics path, and
transport environment. External ROS/Gazebo inspection tools must use the
`ROS_DOMAIN_ID` and `GZ_PARTITION` recorded there to observe that run.

Robot protection has three checks:

1. Frozen geometry is validated before world generation. Distances use the
   complete rotated obstacle footprints and a 0.175 m robot radius; the current
   free-space requirement is over 0.50 m around its start and goal.
2. The production fixed-spawn path rejects non-finite coordinates, boundary
   intersections, and robot/obstacle intersections. Previously it returned a
   spawn even when its calculated clearance was negative. Randomized spawns
   also reject nonpositive clearance regardless of clearance-class labels.
3. Production episode activation checks for collision again after the normal
   fresh-observation/reset checks. It refuses to start the actor in collision.

Verification:

- Nine unit/regression tests passed with
  `python3 -m unittest discover -s real_test/tests -v` in the sourced ROS workspace.
- All 100 frozen records pass both geometric validation and the actual production
  scenario parser/spawn sampler, including every scenario S020–S035.
- All 200 scenario/world SDF combinations match the validated geometry.
- S021 and S035 ran concurrently with automatic isolation while the old default
  server remained running. Both Gazebo scenes matched their selected obstacles
  initially and after reset; each evaluator selected only its requested case.
  Live initial robot-edge gaps were 0.5657 m and 0.5880 m respectively.
- Existing training-core and simulation-09 regression scripts passed.
- The original production launch loaded its original three cases and five
  repetitions, completed the frontal case with collision and the gate case
  with success, then selected the crossing case during a bounded regression.
  Evidence: `/tmp/qbot2e-default-spawn-regression.log`.
- The frozen scenario checksum, checkpoint, training parameters, observation
  publisher and actor inference source were unchanged by this repair.

Concurrent live-run evidence is in
`/tmp/qbot2e-isolation-evidence-8fsa9cxu/`; temporary evidence can be removed by
system cleanup. These are diagnostic runs, not official evaluation results.
Task 09 visual acceptance was confirmed by the user on 2026-10-04 after these
repairs ("It looks okay, proceed"). These checks prevent an
invalid starting placement; they do not imply that the learned policy can never
drive into an obstacle during an episode.
