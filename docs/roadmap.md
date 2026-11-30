# AI Reinforcement Learning Framework — Roadmap

Status labels: `[ ]` Not Started · `[~]` In Progress

Open and in-progress work only. Completed work, with its measured results, is in [CHANGELOG.md](../CHANGELOG.md):
an item that is done moves there, condensed, in the hand-off commit that completes it.

## Robotics ladder (the direction)

The repo is the foundation for robotics work. Each rung below is a view over the items in this file; where it stands
is in the item itself and on the [README](../README.md). A rung marked "proposed" is an item sketch below, to be
turned into a full item when the maintainer picks it. The ladder uses no numbers, so it does not collide with Phase
7's tiers.

| Rung | Item |
| :--- | :--- |
| Classic control and Box2D | Phase 7 (MountainCar-v0's -110 hold is a documented limit; CHANGELOG.md, 2026-11-12) |
| Inverted pendulums, locomotion, robot arms in MuJoCo | Phase 7 "MuJoCo Tasks": InvertedPendulum and InvertedDoublePendulum first, then Hopper and HalfCheetah, then Reacher and Pusher; one `mujoco` dependency decision for all |
| Further arms | Phase 7 "Gymnasium-Robotics arms" (proposed): Fetch and Franka Kitchen; a new dependency |
| GPU-parallel simulation | Phase 8 "GPU-parallel navigation simulation" (proposed): the simulator as PyTorch tensors on the Orin's GPU; builds on `training.num_envs` (CHANGELOG.md, 2026-11-10) |
| Isaac Lab, deployed to the Jetson | Phase 8 "Isaac Lab on cloud or x86" (proposed, blocked on hardware): training needs an x86-64 RTX machine or cloud, deployment goes through the ONNX export |
| Robot components | "Robot Components": GPIO pins and LED lights, the HC-SR04 sonar library, motor driving, voice commands, each with a fake backend for tests |
| Isaac ROS on the robot | Phase 8 "Hardware and ROS 2" (Isaac ROS 4.6 supports Jetson Orin on JetPack 7.2; Isaac ROS documentation, read 2026-11-09) |
| Autonomous navigation | Phase 8 "Occupancy-grid mapping and SLAM" and "Planning follow-ups" (planning and control: CHANGELOG.md, 2026-11-19) |
| Sim-to-real | "Sonar sensor library" (fitting the sensor noise model to real readings), then Phase 8 "Hardware and ROS 2" |
| Multi-agent coordination | Phase 8 "Multi-agent navigation" (proposed): several robots in the navigation simulator, or PettingZoo (a new dependency) |
| Learning from pixels | Phase 7 "Learning from Pixels (Tier 4)" |

---

## Upcoming Milestones

Order (the maintainer's decision, 2026-11-04): the repo is the foundation for robotics work, so Phase 8 (Robot
Navigation) leads. Its first item, the range-sensor navigation environment (done; CHANGELOG.md, 2026-11-07), ran in
parallel with Phase 7's SAC and BipedalWalker item (done; CHANGELOG.md, 2026-11-05), and Phase 8 continues in order. The
Training and Code Health items are picked as they become useful. Phase 9 (game AI) runs alongside, each item as it
unblocks (the maintainer's decision, 2026-11-19). Robot Components (added 2026-11-29) runs alongside Phase 8's
simulation work, in its own order, and feeds its "Hardware and ROS 2" item.

### Workflow Tooling

- [ ] **Library follow-ups** (deferred from the importable-libraries item, 2026-11-11; not picked). Each waits for a
  consumer that needs it:
  - **The CLIs as `rl-core` console scripts** (`rl-train`, `rl-record`, `rl-benchmark`, ...): a game project then
    trains without this checkout. Deferred because `train.py` and the benchmark are tested as root modules and
    nothing outside the repository runs them yet; the guide (`docs/external-challenges.md`) runs this checkout's
    scripts instead.
  - **The committed configs as package data** of `rl-challenges`: an installed wheel could then benchmark without
    a checkout. Deferred because `config_dir` defaults to `configs` under the current directory and every run so far
    starts from a checkout.
  - **Native ROS 2 packaging** (`ament_python`, rosdep keys) for `rl-navigation`: the Jetson's ROS 2 node then builds
    it with colcon. Deferred until the hardware step (Phase 8) has a ROS 2 node; until then a `--system-site-packages`
    venv installs the wheel (`docs/navigation.md`, Installing on the robot).

### Training

No open items.

### Code Health

The last code-health passes (2026-11-12) scored brooks-health 89/100, brooks-test 70 and brooks-audit 61, with 0
Critical findings; the cleanup they led to is in CHANGELOG.md, 2026-11-12. The five ideas the maintainer picked on
2026-10-28 are done (CHANGELOG.md, 2026-10-28 and 2026-10-29), and the ideas picked on 2026-11-03 are measured
(CHANGELOG.md, 2026-11-04). A learning change is committed only if, on seeds 1 to 5 against the committed config,
more seeds hold the threshold or the mean final average is better on at least 4 of 5 paired seeds with no seed
clearly worse; otherwise it stays opt-in and is recorded as tried.

Parked ideas, not scheduled. Each needs the maintainer's pick, and some a decision on the win rule, before it becomes
an item.

- [ ] **The continuous Actor-Critic's training average**: its greedy policy matches rl-zoo's A2C, but its 100-episode
  training average stays near -300 on Pendulum (CHANGELOG.md, 2026-10-18), -283 with observation normalisation
  (CHANGELOG.md, 2026-11-04). Tried without closing it: true A2C (`update_every: 8`; CHANGELOG.md, 2026-10-30) and
  50-step chunks (50 transitions per update from one environment, against rl-zoo's 64 from eight; CHANGELOG.md,
  2026-11-04). rl-zoo's 8 parallel environments, measured 2026-11-10 (`num_envs: 8`, `update_every: 8`, one A2C step
  over 64 transitions; seeds 1 to 5 paired): final training averages -244.1 against -282.7, better on all 5 seeds,
  but none holds -200 (CHANGELOG.md, 2026-11-10); adopted in `configs/pendulum_actor_critic.yaml`
  (2 of 5 reach -200, none holds it; CHANGELOG.md, 2026-11-12). Untried: gSDE exploration (its PPO version is in
  `~/rl-experiments/item5/` on the development machine). Asynchronous training environments (deferred from the
  parallel-environments item until a measured speedup on navigation or BipedalWalker) also remain open. Not verified:
  Pendulum with `n_steps: 0` under `bootstrap_truncation` (the committed config's `n_steps: 8` already bootstraps;
  CHANGELOG.md, 2026-11-12).
- [ ] **SAC's BipedalWalker training average does not hold** (parked by the maintainer, 2026-11-12: greedy
  evaluation is 321 to 327 on every seed and the training average includes exploration noise; revisit only with
  gSDE): `configs/bipedalwalker_sac.yaml` solved 300 on 4
  of seeds 1 to 5 within 500,000 steps but held on 1 (final 100-episode averages 251 to 307), while every seed's
  greedy evaluation was 321 to 327 (CHANGELOG.md, 2026-11-05). The training average includes exploration noise.
  Untried: rl-zoo's gSDE exploration (`use_sde`, `log_std_init: -3`), which its recipe uses on this environment and
  this framework lacks (dropped from the item by the maintainer, 2026-11-05); TD3 at rl-zoo's 1,000,000 steps.
- [ ] **A curriculum on a target the committed config can learn flat**: the CartPole PPO curriculum trial's target
  (`obs_noise_std: 0.05` with length randomization) was one neither arm learned (final averages 93 to 117), and the
  curriculum did not help (CHANGELOG.md, 2026-11-03). Untried: a target the committed config can learn flat (length
  randomization alone, or less noise), where a curriculum could change how fast or how robustly it learns rather
  than whether.

### Phase 6 — Advanced RL & Robotics Extensions

No open items.

### Phase 7 — Challenge Ladder

New environments in order of difficulty, each tier adding one new hardship so that a failure points at one cause.
Every challenge is its own `rl_<name>` package that `rl_core.challenges` discovers; solve thresholds are
Gymnasium's `reward_threshold` unless the maintainer sets another, judged by the 100-episode training average.
Tier 1 began with Acrobot-v1 (CHANGELOG.md, 2026-10-22). The items below are sketches to turn into full items
when picked.

- [ ] **MuJoCo Tasks (Tier 3)**
  - **Description**: Inverted pendulums, locomotion and robot arms, with the SAC and TD3 agents (BipedalWalker:
    CHANGELOG.md, 2026-11-05), in this order: InvertedPendulum and InvertedDoublePendulum first, then Hopper and
    HalfCheetah, then Reacher and Pusher. Needs the `mujoco` package: one new dependency, one decision of the
    maintainer's for all three steps.

- [ ] **Gymnasium-Robotics arms (proposed)**
  - **Description**: Fetch (reach, push, pick and place) and Franka Kitchen from the `gymnasium-robotics` package, as
    the next arms after Reacher and Pusher. (The Panda arm is not in Gymnasium-Robotics.)
  - **Feasibility**: plausible after the MuJoCo item, which brings the same `mujoco` dependency. The Fetch
    observations are dictionaries and their rewards sparse by default, which the agents here have not been tried on;
    expect a flattening wrapper and a look at the reward before any learning claim. Not examined further.
  - **Needs**: the maintainer's decision on the `gymnasium-robotics` dependency, taken with the `mujoco` one.

- [ ] **Learning from Pixels (Tier 4)**
  - **Description**: CarRacing or Atari. Needs convolutional networks and a GPU; not practical in pure NumPy.

### Phase 8 — Robot Navigation

This repo prepares for robotics work (the maintainer, 2026-11-04). Phase 8 builds a navigation stack on the RL
foundation, one robotics skill per step: sensing, state estimation, mapping and SLAM, planning and control, then real
hardware. The maintainer has an HC-SR04 ultrasonic sensor, a wheeled robot base and a lidar or depth camera. The core
stays plain Python with no ROS dependency; ROS 2 comes as thin nodes at the hardware step, after the drivers of "Robot
Components". Each simulated piece is tested against the simulator's ground truth, so the real robot later meets code
that is known to be right in simulation. The goal is a navigation library other projects import (the maintainer,
2026-11-04: a Jetson robot built on it): `rl_navigation.sim` and the later estimation, mapping and planning modules
import neither Gymnasium nor `rl_core`, and a trained policy reaches the robot through the ONNX or C export, so the
robot needs neither the trainer nor the agents. Step 1, the navigation environment, is done (CHANGELOG.md, 2026-11-04 to
2026-11-07), and so is step 2, state estimation (2026-11-06 to 2026-11-09); steps 3 to 5 are sketches to turn into full
items when picked.

- [ ] **State estimation follow-ups** (left open when the State estimation item closed, 2026-11-09; CHANGELOG.md,
  2026-11-06 to 2026-11-09)
  - **Symmetric arenas** (deferred until occupancy-grid mapping has landed, the maintainer's decision, 2026-11-09).
    Both filters can settle on a mirror pose with nothing to flag it: MCL's resampling keeps one mirror hypothesis
    within 1 to 3 scans, so `cluster_weight` ends near 1, and after a 1.5 rad bump the lidar EKF settled on the
    square room's 90° alias once its resets stopped. Options: keep several MCL clusters alive and report the
    ambiguity, prefer symmetry-breaking moves, or rely on distinctive features from the map.
  - **Accepted limit: the 0.3 rad HC-SR04 heading bump** (the maintainer's decision, 2026-11-09). No reset fires:
    three of the four candidate sonars happen to agree with the wrong heading (one turns nonlinear, one is gated),
    so the scan looks consistent. Documented in `EkfLocalizer` and pinned by
    `test_a_heading_bump_the_sonars_barely_see_fires_no_reset`; the earlier explanation, "the beams turn nonlinear
    rather than gated", was wrong.
  - **Accepted limit: MCL's covariance scale for the HC-SR04 with its own dropout** fails the ANEES-band gate on
    seeds 101 to 150 (82.5 % against 85 %) while passing the per-axis gate (0.92 to 1.06); the default scale stays
    (1, 1, 1). Kept as a documented limit (the maintainer's decision, 2026-11-09); refit when MCL's settings change.
  - **Out of scope**: SLAM and unknown maps (step 3), odometry calibration (step 5).

- [~] **Occupancy-grid mapping and SLAM** (picked 2026-11-09; PR 1 mapping with known poses; PR 2 landmark EKF-SLAM;
  PR 3 split into 3-0 the evaluation seam and 3a lidar scan matching (the maintainer's approval, 2026-11-20; 3b, the
  grid as a `RangeMap`, dropped 2026-11-29); PR 4 grid FastSLAM; possibly PR 5 a report and CLI)
  - **Progress (PR 1, 2026-11-09)**: `rl_navigation.mapping` builds a log-odds occupancy grid from range scans at
    known poses (5 cm cells, an exact vectorised beam traversal, presets for both sensors), as a peer of
    `estimation`. On fresh seeds 101 to 150 the lidar maps pass every gate (accuracy 0.9996, precision 1.0000, recall
    of seen surfaces 0.94 to 0.95, free-space coverage 0.98, at most 2 false-free cells per run, at the gate); the
    HC-SR04 rows are reported; maps built from dead reckoning instead fall to precision 0.34 (CHANGELOG.md,
    2026-11-09). Left for later PRs: SLAM, and a `deep` false-free metric whose neighbours lie in one obstacle (one
    seed's 2 cells straddle a real 2 cm gap between two boxes).
  - **Progress (PR 2a, 2026-11-10)**: PR 2 is split into 2a, circle features, and 2b, the landmark EKF-SLAM filter,
    for the robot's 360° lidar at about 1° per beam (the maintainer's choice, 2026-11-09; the HC-SR04 cannot see
    landmarks). `rl_navigation.slam.features` fits circles to scan segments with a covariance; on fresh seeds 101 to
    150 it passes every `CIRC-1` gate (fit NEES 3.22, false fits 0.0005, detection 0.76, centre error 5.7 mm median,
    6.4 ms a scan; CHANGELOG.md, 2026-11-10).
  - **Progress (PR 2b, 2026-11-10)**: `rl_navigation.slam.EkfSlam`, landmark EKF-SLAM with first-estimate Jacobians,
    judged once on seeds 101 to 150 against gates registered beforehand: 7 of 9 pass (error after alignment 0.064 m
    mean, 11 mm median); it fails the ratio to dead reckoning (0.443 against ≤ 0.40) and the count of runs above 0.10 m
    after alignment (9 against ≤ 8). Shipped with the failure recorded (the maintainer's decision; CHANGELOG.md,
    2026-11-10).
  - **Progress (PR 3-0, 2026-11-20)**: ARCHITECTURE.md's two move triggers are done before a fifth filter arrives.
    Every localizer factory takes one frozen `FactoryContext`, `record_run` moved to the neutral desk tool
    `rl_navigation.estimation.runs`, and `EkfLocalizer` and `EkfSlam` share `predict_pose`. No behaviour change: 59
    seeded outputs are bit-identical before and after (CHANGELOG.md, 2026-11-20). The plan for 3a and 3b, with its
    gates to register after tuning on seeds 1 to 50 and to judge once on seeds 251 to 300, is approved; the
    `pose_nees` follow-up below goes with 3a.
  - **Progress (PR 3a, 2026-11-22)**: `rl_navigation.slam.scan_matching` matches a lidar scan against the log-odds
    grid's distance field (`rl_navigation.mapping.fields`) by Gauss-Newton from the odometry prediction, and
    `ScanMatchingSlam` keeps one pose and the grid by it. Judged once on fresh seeds 251 to 300 against gates the
    maintainer registered beforehand, every gate passes: the matcher on true-pose maps has mean NEES 3.01 and 8.4 mm
    median error (`SCAN-1`); the front end on the 360-beam lidar has an aligned trajectory error of 10.0 mm mean, no
    run above 10 cm, 0.028 of dead reckoning's, and maps of precision 0.9997, also at 30 % dropout (`SLAM-4`); an
    update takes 9.5 to 9.7 ms (`SLAM-5`) (CHANGELOG.md, 2026-11-22). `pose_nees` is shared (the follow-up is done).
  - **3b dropped (2026-11-29)**: the grid as a `RangeMap` for the existing EKF was planned and probed on tuning seeds
    1 to 50, then dropped for PR 4 (the maintainer's decision, on the architect review's advice). An exact caster
    (jump by the distance field's bound, walk cell by cell near surfaces) matched `traverse_cells` on every ray and
    took 10.5 to 14.5 ms for an EKF batch of 13 × 360 rays, but the EKF on a map from a run's first 300 scans,
    scored on steps 300 to 599, had a position RMSE of 0.39 to 0.50 m against 0.9 mm on the true map, lost 4 of 50
    runs, and claimed 2 mm while erring 1 to 4 cm; the 3a matcher on the same frozen half-map lost 9 to 14 of 50 to
    its inlier-share lockout. The review found that this shows "this caster with this EKF fails", not that a grid
    cannot localize: the grid's ranges read about 5 cm short, mostly an alignment artefact (the unpadded grid puts the
    outer walls on cell borders; shifted half a cell the walls' bias falls from 5.6 to 2.8 cm while obstacles stay
    at 3.7 cm, so one offset leaves error shared by every beam on a surface); the staircase of axis-aligned faces
    gives Jacobians that flip within the ±3 cm linearity window, and the window's tolerance defaults to the noise
    the probe raised, which confounded the noise sweep; and the prototype treated unknown cells as transparent. Its
    successor is the open item "Localise on a frozen SLAM-built map" below (CHANGELOG.md, 2026-11-29).
  - **Follow-ups**:
    - **`warmup_scans` for the 64-beam lidar**: with 64 beams, in some runs the front end's first map, one sparse
      scan, explains no later scan: every later match is rejected and the map never grows (`SLAM-4` row c on seeds
      251 to 300: 4 aligned failures and at least one locked-out run, a run's accepted share as low as 0.0; on tuning
      seeds 1 to 50, 5 locked-out runs and 8 failures, 3 of them not lockouts). Candidate: map the first few scans at
      the odometry pose before matching starts; tune on seeds 1 to 100, rerun rows a and b, judge on fresh seeds
      (CHANGELOG.md, 2026-11-22).
    - **One gauge projection for the second-order term**: project the frame out once over the pose and all landmark
      centres per scan and slice that covariance for both association and the update, so the two gate on the same
      term (today association projects per pose-and-landmark block and the update over the scan's block: trace ratio
      median 1.06, max 35 on random covariances; the per-feature fallback reuses the stacked term from the prior). It
      would also cut the 1.3 ms the term costs against `SLAM-2`'s 0.23 ms margin (CHANGELOG.md, 2026-11-12).
    - Left for later PRs: grid FastSLAM (PR 4), which inherits the scan matcher's covariance as its proposal's.
  - **Description**: Occupancy-grid mapping from range readings with known poses (log-odds, an inverse sensor
    model for both presets), then SLAM without them: landmark EKF-SLAM, then a particle-filter grid SLAM
    (FastSLAM-style) with scan matching for the lidar preset. Judged by map and pose error against ground truth,
    and loop closure on layouts that revisit a place.

- [ ] **Localise on a frozen SLAM-built map with a likelihood-field measurement model** (added 2026-11-29, when 3b
  of "Occupancy-grid mapping and SLAM" was dropped; after its PR 4; not picked)
  - **Description**: let the robot map once (the 3a front end or PR 4's FastSLAM) and then localize on that frozen
    grid. MCL first, weighting each particle by the likelihood field of the grid (`rl_navigation.mapping.fields
    .DistanceField`, the weighting PR 4 builds for its particles) rather than by ray casting; an EKF variant on the
    same measurement is optional. It replaces 3b's ray-cast `GridMap`, whose probe evidence is in that item's "3b
    dropped" note (CHANGELOG.md, 2026-11-29).
  - **Acceptance criteria**: judged on fresh seeds against gates registered after tuning, on a map the SLAM front
    end built from estimated poses, on a padded grid (not a true-pose half map): position error and NEES against the
    same filter on the true map, the share of runs lost, and an update time on one Jetson core. The map and the
    localization run must use different scans (the map from one pass, the scores from another).
  - **Edge cases** (from the 3b probes and review, 2026-11-23): surfaces on cell borders (the walls of an unpadded
    grid at the origin) read half a cell differently from surfaces inside cells, so the end of a ray, if a ray is
    cast, is the cell centre's depth, as `fields` already measures; unknown space stops a ray (or counts as
    unexplained), never passes it; a pose is free only if the field minus res·√2 exceeds the margin; a walk across
    cells must not leave a gap between its nudge past a border and `TRAVERSE_TOLERANCE`; correlated errors along one
    surface must not make the filter overconfident; a partly mapped arena must not lock the filter out, as the 3a
    matcher's inlier share did.
  - **Out of scope**: building the map (PR 1, 3a, PR 4), a ray-cast `RangeMap` for the existing EKF, the HC-SR04,
    and changing the robot's arena.

- [ ] **Planning follow-ups** (left open when Planning and control closed, 2026-11-19; CHANGELOG.md, 2026-11-19;
  `docs/benchmarks/planning_results.md`). Not picked.
  - **Cell-inflation gaps on the online map**: `from_occupied` inflates each occupied cell's whole square, so a gap
    the exact arena leaves open can close on any cell map. Tuning layout 10042 is closed at the smallest
    inflation even on a perfect cell map (the true occupancy cells), while `from_arena` is open, and the online
    planner times out there with either action kind; 1 of 200 tuning layouts and 0 of the judged 500 (CHANGELOG.md,
    2026-11-22). Candidates: inflate by the distance to the obstacle surface the hits measured rather than the cell
    square, or a finer grid near narrow gaps.
  - **The stall left at the map-range edge**: tuning layout 10116 still times out with either action kind after the
    false-wall fix, because a far reading leaves untouched the cell that holds its `hit_range`, so a false wall in
    that cell is never cleared (a choice made in the fix; CHANGELOG.md, 2026-11-22). Candidate: free that edge
    cell when the reading is well beyond it, after checking that this does not erase real walls under noise.
  - **The EKF pose in the loop**: every planner row uses the true pose, as the policies do; the robot will not have
    one.
  - **Lidar rows**: the comparison plays the HC-SR04 sensor only.
  - **A faster search for bigger arenas**: a pathological serpentine makes the fill 106 ms, and a 400 × 400 grid is
    about 16 times slower; a vectorised wavefront if bigger arenas come.

- [ ] **Hardware and ROS 2**
  - **Description**: The modules of "Robot Components" (below) put together on the robot: the sonar readings into
    the step 2 filters and the online map, the motors and odometry under the planner's follower, then the lidar, and
    ROS 2 nodes (sensor publisher, estimator, mapper, planner, policy) over the plain-Python core. Ends with the
    simulated policy and planner run on the robot, and a report of what transferred and what did not. New
    dependencies (ROS 2, a lidar driver) are the maintainer's decision when the item is planned.

- [ ] **GPU-parallel navigation simulation (proposed)**
  - **Description**: The navigation simulator's ray casting and motion as PyTorch tensors on the Orin's GPU, stepping
    thousands of robots at once, so an agent trains on far more experience than the NumPy simulator allows.
  - **Feasibility**: plausible, since the backend, `.venv-gpu` and CUDA graphs already run on the Jetson
    (`docs/pytorch_jetson_timing.md`), and the sim is plain array code. The agents would need batched collection
    first, which `training.num_envs` now provides on the CPU (CHANGELOG.md, 2026-11-10). Not prototyped.
  - **Needs**: the maintainer's decision to allow PyTorch outside `rl_core/agents/torch_*.py` (a new module that
    leaves `rl_navigation.sim` NumPy only, so the robot keeps importing the NumPy simulator).

- [ ] **Multi-agent navigation (proposed)**
  - **Description**: Several robots in one navigation arena that must reach their goals without colliding with each
    other, trained as independent learners first and with shared information later.
  - **Feasibility**: plausible as a simulator extension (`World` models one robot today); or through PettingZoo's
    interface, which is a new dependency. Not prototyped.
  - **Needs**: the maintainer's decision between an own multi-robot API and PettingZoo (a new dependency).

- [ ] **Isaac Lab on cloud or x86 (proposed, blocked on hardware)**
  - **Description**: Train a robot policy in NVIDIA Isaac Lab and deploy it to the Jetson through the ONNX export
    (`export.py`).
  - **Feasibility**: not on the current hardware. Isaac Sim's only supported aarch64 host is DGX Spark, and Isaac Lab
    asks for 32 GB of RAM (Isaac Sim and Isaac Lab documentation, read 2026-11-09), more than an Orin Nano has. Training
    needs an x86-64 machine with an RTX GPU, or a cloud instance. Isaac ROS 4.6, on the robot, does support Jetson
    Orin on JetPack 7.2 (Isaac ROS documentation, read 2026-11-09).
  - **Needs**: the maintainer's hardware decision (an x86 RTX machine or cloud) and the new dependencies, which do
    not belong in this repository's NumPy-only core.

### Robot Components (added 2026-11-29; not picked)

The parts of the maintainer's droid, built one module at a time, each one a robotics skill worth having for a robotics
job (the maintainer, 2026-11-29). In build order: the pins come first, since the sonar, the lights and the motors all
run through them, and voice comes last, since it commands the others. Shared by all four:

- **Placement** is the architect's question at the first item's plan: a new hardware distribution beside
  `rl-navigation`, or a `hardware` package inside it. Like `rl_navigation.sim`, the modules import neither Gymnasium
  nor `rl_core`, so the robot can import them without the trainer.
- **Every driver sits behind a small interface with a fake backend**, so the tests and CI run without the board,
  and code written against the fake runs unchanged on the Jetson. Tests that need the real board are marked and
  skip elsewhere, as the `needs_*` marks do (`tests/helpers.py`), with a `TESTING.md` row each for the maintainer.
- **New dependencies are the maintainer's decision** when each item is planned (CLAUDE.md), and so is any wiring or
  part to buy.

- [ ] **GPIO pins and LED lights**
  - **Description**: a module that drives the Jetson's 40-pin header: name a pin, set it as an input or an output,
    read and write it, wait for an edge with a timestamp, and release every pin on exit. On top of it, LEDs: on,
    off, blink patterns and, on the header's PWM pins, brightness. This board has `/dev/gpiochip0` and
    `/dev/gpiochip1` but no `Jetson.GPIO` (checked 2026-11-29); the candidates are libgpiod's Python binding
    (`gpiod`) and `Jetson.GPIO`.
  - **Acceptance criteria**: the fake backend records every write and edge, so the tests check the pin logic and the
    blink timing without hardware; on the robot, an LED blinks at the set rate (a `TESTING.md` row); no pin is left
    driven after an exception or Ctrl-C.
  - **Edge cases**: the header's pins are 3.3 V, and a 5 V signal into one can damage the board; header pin numbers,
    the chip's line offsets and the board's pin names are three different numberings; PWM on the header needs the
    pinmux configured (`jetson-io`); a pin another process already holds; a timing loop in Python jitters by
    milliseconds, so blinking uses timers or the PWM hardware.
  - **Robotics skills**: embedded Linux GPIO (the character device that replaced sysfs), pin multiplexing, current
    limits and resistors for LEDs, cleaning up hardware state safely.
  - **Out of scope**: addressable RGB strips (NeoPixels need their own timing or SPI; a follow-up if wanted).

- [ ] **Sonar sensor library (HC-SR04)**
  - **Description**: a driver for the maintainer's HC-SR04 on the GPIO module: a 10 µs trigger pulse, the echo's
    width timed from edge timestamps, converted to a range at the speed of sound (corrected for temperature),
    with a timeout for a missing echo and an optional median filter. A calibration script records readings at
    known distances and fits the simulator's `noise_std` and `dropout_prob`, which are placeholders in
    `rl_navigation.sim.sensors.hc_sr04` until then. Later, the readings feed the existing estimation, mapping and
    SLAM code in place of the simulated `RangeSensor` (in "Hardware and ROS 2").
  - **Acceptance criteria**: on the fake backend, an echo of a given width gives the expected range, and a missing
    or too-long echo gives the dropout value the simulator uses (`max_range`); on the robot, readings at measured
    distances from 0.1 to 3 m are within the datasheet's accuracy, and the fitted noise and dropout are reported
    with the number of readings behind them.
  - **Edge cases**: the echo pin is 5 V and needs a level shifter or divider for the 3.3 V header; Linux scheduling
    jitter of tens of microseconds is several millimetres of range, so timing uses kernel edge timestamps, not a
    Python busy loop; several sonars fired together hear each other's echoes, so they fire in turn with a gap;
    soft or angled surfaces give no echo; the simulator models five sonars and the maintainer has one.
  - **Robotics skills**: sensor drivers and timing, calibration against ground truth, fitting a noise model, the
    sim-to-real gap for a range sensor.
  - **Out of scope**: the lidar driver, and running the filters on real readings (both in "Hardware and ROS 2").

- [ ] **Motor driving**
  - **Description**: a module for the wheeled base: each motor's speed and direction through a motor driver board
    (PWM plus direction pins, or a PWM board over I2C), differential-drive kinematics that turn a forward speed
    and turn rate into wheel speeds (the unicycle model the simulator already uses), and wheel odometry from
    encoders if the motors have them. Safety first: a watchdog stops the motors if commands stop arriving, and a
    stop always wins over a drive command.
  - **Acceptance criteria**: on the fake backend, the kinematics match the simulator's motion model, a command
    beyond the limits is clamped, and the watchdog stops the motors within its timeout; on the robot, with the
    wheels lifted first, then on the floor, the base drives a set distance and turns a set angle, and the error is
    reported (a `TESTING.md` row); the same runs fit `WheelOdometry`'s `wheel_base` and its placeholder
    `noise_per_metre` (`rl_navigation.sim.odometry`), as the sonar item fits the sensor's.
  - **Edge cases**: the motors need their own supply, never the Jetson's, with a common ground; a direction change at
    full speed draws a current spike, so speed ramps through zero; a dead zone below which a wheel does not turn;
    left and right motors are mirrored and never quite match; the process can crash with the motors running.
  - **Robotics skills**: PWM motor control, H-bridges, differential-drive kinematics, odometry, watchdogs and
    fail-safe design.
  - **Needs**: the maintainer's motor driver board and whether the motors have encoders.
  - **Out of scope**: closed-loop path following on the real robot (the planner's follower, in "Hardware and ROS 2").

- [ ] **Voice commands**
  - **Description**: a module that listens on a microphone and turns a spoken command ("forward", "turn left",
    "stop", "lights on") into an intent that drives the motors and LED modules through their interfaces. Speech
    recognition runs offline on the Jetson, behind a wake word; the candidates are Vosk (small, on the CPU) and a
    Whisper model on the GPU (`whisper.cpp` first; `faster-whisper`'s CUDA build on aarch64 is to be checked).
  - **Acceptance criteria**: on recorded audio clips (no microphone needed in CI), each command maps to its intent and
    unknown speech to none; the intent parsing is tested on text alone; on the robot, the share of commands
    recognised and the time from the end of speech to the action are reported (a `TESTING.md` row).
  - **Edge cases**: "stop" must work at once and must never depend on the network or on recognition confidence
    alone, so a physical stop stays; motor noise reaches the microphone; a command misheard as a drive command;
    the model's memory beside the rest of the stack on the Orin.
  - **Robotics skills**: audio capture, on-device speech models, intent parsing, human-robot interaction, keeping a
    safety path independent of a model.
  - **Needs**: a USB microphone, and the maintainer's choice of speech model (a new dependency).
  - **Out of scope**: speaking back; droid sounds through a speaker would be a small follow-up.

### Phase 9 — Game AI: learned enemies for a game

Trained enemies for a real-time 3D game built in Godot and C#, whose own roadmap has the game-side half of this work.
The design (the maintainer's decisions, 2026-11-19):

- **Hybrid.** Godot's navigation mesh (`NavigationAgent3D`, already in the game) moves every enemy. A policy makes only
  the tactical choice, about 10 times a second: approach, strafe, back off, start a windup, shove or hold. The game's
  own telegraphed behaviours carry each choice out, so a learned enemy cannot do anything a scripted one could not.
- **Only some enemies learn.** A flanking enemy first (to prove the pipeline), then an assassin and the boss (adapting
  to the player's habits through what it observes). Fodder enemies stay scripted, since
  readable patterns are part of the game. Each learned enemy keeps its state machine as a fallback behind a flag.
- **No new runtime dependency in the game.** The policy ships as exported weights run by a pure C# helper in the
  game's own core library, not ONNX Runtime.
- **Each policy is a build artifact with a gate**: a parity test between the C# and NumPy forward passes, and a
  win-rate band against the game's scripted player bot, rerun when the game's balance changes.

The game-side work (navigation fixes, the policy seam, seeded combat dice, the headless training arena, the step
protocol and the C# helper) is tracked in the game's roadmap and runs in its own sessions. The items here start
as each one unblocks, alongside the other phases.

- [ ] **Headless Godot on the Jetson (probe)**: does Godot 4.7 with .NET run headless on this aarch64 machine, and
  how many game ticks a second does one training arena reach? Settles whether the game trains here or on the
  maintainer's Windows machine with the bridge across the network. Unblocked; about 30 minutes; installs nothing
  into `.venv`.
- [ ] **C# weights export** in `rl_core.export`, beside the C header: a small MLP's weights and normalisation in a
  format the game's C# helper reads, with a golden file the game's tests check against. Unblocked once the format is
  agreed with the game's helper.
  - **Acceptance**: a NumPy policy and its export give the same actions on a fixed set of observations.
- [ ] **`rl_<game>` challenge**: a Gymnasium environment that runs one headless encounter as a child process
  and talks to it over the game's stdin and stdout step protocol, following `docs/external-challenges.md`. Blocked on
  the game's training arena, scripted player bot and step protocol.
  - **Edge cases**: the child process dies or hangs (a timeout, a clear error); several environments at once (one
    process each); CI has no Godot, so the tests run against a fake process that speaks the protocol.
  - **Needs**: the maintainer's decision on where the Godot binary comes from (a path in the config, nothing installed
    by this repository).
- [ ] **A learned flanking enemy**: PPO on the discrete tactical actions against the game's scripted player bot, one
  room. The claim, the reward and the win-rate band are written down before the run. Blocked on the two items above.
- [ ] **A learned boss**: the player's habits (parry rate, kiting, dodge timing) as observations,
  trained against bots with different play styles. Blocked on the flanking-enemy item and the game's boss arena.
- [ ] **An RL playtest bot (proposed)**: a player agent trained against the scripted enemies to find what humans miss
  (unblockable combos, cheese spots, enemies that get stuck); it never ships in the game (the game's planned
  playtest bot). Blocked on the `rl_<game>` challenge.
