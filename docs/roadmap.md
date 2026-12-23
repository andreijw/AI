# AI Reinforcement Learning Framework — Roadmap

Status labels: `[ ]` Not Started · `[~]` In Progress

Open and in-progress work only. Completed work, with its measured results, is in [CHANGELOG.md](../CHANGELOG.md):
an item that is done moves there, condensed, in the hand-off commit that completes it.

## Robotics ladder (the direction)

The framework is built out toward robotics. Each rung below is a view over the items in this file; where it stands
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
| Robot platform | "Robot Platform" (proposed): the runtime between the virtual robot and a real one, audio out, maps across sessions, step times on the Orin |
| Isaac ROS on the robot | Phase 8 "Hardware and ROS 2" (Isaac ROS 4.6 supports Jetson Orin on JetPack 7.2; Isaac ROS documentation, read 2026-11-09) |
| Autonomous navigation | Phase 8 "Navigation without ground truth" (done; CHANGELOG.md, 2026-12-03), then "Frontier exploration" (done; CHANGELOG.md, 2026-12-09) with its follow-ups, and the "Behaviour layer" (in progress); "Loop closure and SLAM follow-ups" and "Planning follow-ups" (planning and control: CHANGELOG.md, 2026-11-19) |
| Camera perception | Phase 8 "Camera perception" (proposed): person tracking on the GPU and fiducial markers |
| Sim-to-real | "Sonar sensor library" (fitting the sensor noise model to real readings), then Phase 8 "Hardware and ROS 2" |
| Multi-agent coordination | Phase 8 "Multi-agent navigation" (proposed): several robots in the navigation simulator, or PettingZoo (a new dependency) |
| Learning from pixels | Phase 7 "Learning from Pixels (Tier 4)" |

---

## Upcoming Milestones

Order (the maintainer's decision, 2026-11-04): robotics comes first, so Phase 8 (Robot
Navigation) leads. Its first item, the range-sensor navigation environment (done; CHANGELOG.md, 2026-11-07), ran in
parallel with Phase 7's SAC and BipedalWalker item (done; CHANGELOG.md, 2026-11-05), and Phase 8 continues in order. The
Training and Code Health items are picked as they become useful. Phase 9 (game AI) runs alongside, each item as it
unblocks (the maintainer's decision, 2026-11-19). Robot Components (added 2026-11-29) runs alongside Phase 8's
simulation work, in its own order, and feeds its "Hardware and ROS 2" item. Robot Platform (added 2026-12-21) is
proposed, and its items wait for the maintainer to order and pick them.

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
    it with colcon. Ready to decide: the hardware step has its first ROS 2 nodes (`rl_ros.nodes`, CHANGELOG.md,
    2026-12-10), which run from a `--system-site-packages` venv with the wheels (`docs/navigation.md`, Installing on
    the robot) and a thin `ament_python` package for the launch files only.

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

- [~] **MuJoCo Tasks (Tier 3)** (picked 2026-12-14)
  - **Description**: Inverted pendulums, locomotion and robot arms, with the SAC and TD3 agents (BipedalWalker:
    CHANGELOG.md, 2026-11-05), in this order: InvertedPendulum and InvertedDoublePendulum first, then Hopper and
    HalfCheetah, then Reacher and Pusher. Needs the `mujoco` package: one new dependency, one decision of the
    maintainer's for all three steps (taken 2026-12-14: `rl-challenges`' optional `mujoco` extra).
  - **Progress**: the first step is done: InvertedPendulum-v5 (`feature/mujoco-inverted-pendulum`; CHANGELOG.md,
    2026-12-14) and InvertedDoublePendulum-v5 (`feature/mujoco-inverted-double-pendulum`; CHANGELOG.md, 2026-12-15).
    Hopper-v5 is done (`feature/mujoco-hopper`; CHANGELOG.md, 2026-12-18): neither SAC nor TD3 reaches its 3800 within
    rl-zoo's 1,000,000 steps. HalfCheetah-v5 is done (`feature/mujoco-halfcheetah`; CHANGELOG.md, 2026-12-18): both
    solve and hold 4800 on 5 of 5 seeds. Reacher-v5 is done (`feature/mujoco-reacher`; CHANGELOG.md, 2026-12-20): SAC
    and TD3 learn it (greedy -4.96 to -3.79 on seeds 3 to 7) but neither solves -5. Pusher is next. TD3 held
    InvertedDoublePendulum's 9100 on 4 of 5 seeds only, with seed 2 solving at 285,684 of 300,000 steps: its budget is
    tight, worth a look if TD3 is tuned again.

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

Phase 8 builds a navigation stack on the RL foundation, one robotics skill per step: sensing, state estimation, mapping
and SLAM, planning and control, then real hardware. The target hardware is a wheeled base with an HC-SR04 ultrasonic
sensor and a lidar or depth camera. The core stays plain Python with no ROS dependency; ROS 2 comes as thin nodes at the
hardware step, after the drivers of "Robot Components". Each simulated piece is tested against the simulator's ground
truth, so the real robot later meets code that is known to be right in simulation. The goal is a navigation library
other projects import (the maintainer, 2026-11-04), for example on a robot built around a Jetson: `rl_navigation.sim`
and the later estimation, mapping and planning modules import neither Gymnasium nor `rl_core`, and a trained policy
reaches the robot through the ONNX or C export, so the robot needs neither the trainer nor the agents. Step 1, the
navigation environment, is done (CHANGELOG.md, 2026-11-04 to 2026-11-07), and so are step 2, state estimation
(2026-11-06 to 2026-11-09), step 3, mapping and SLAM (2026-11-09 to 2026-11-29), and step 4, planning and control
(2026-11-19); step 5, real hardware, is open below.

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

- [ ] **Loop closure and SLAM follow-ups** (left open when "Occupancy-grid mapping and SLAM" closed, 2026-11-29;
  CHANGELOG.md, 2026-11-09 to 2026-11-29; in that item's place in the order, the maintainer's decision, 2026-11-29). Not
  picked.
  - **Loop closure on a designed loop layout**: the scan-matching front end keeps one pose, so it corrects about 0 mm at
    a revisit on the 10 m arena (PR 4 probes). A layout where a single hypothesis is known to fail at a revisit (a
    corridor loop longer than the drift scale), scored by the revisit correction: the online position error just before
    a revisit minus that k steps after (the PR 4 probes' definitions: within 0.5 m of a position more than 200 steps
    earlier, k = 20), frozen on tuning seeds first. Candidate filters: graph SLAM (a pose graph with scan-match loop
    constraints) or a particle filter on that layout; grid FastSLAM was dropped on the open arenas, where it tied the
    fix at about 11 times the cost (CHANGELOG.md, 2026-11-29).
  - **One gauge projection for the second-order term** (landmark EKF-SLAM): project the frame out once over the pose and
    all landmark centres per scan and slice that covariance for both association and the update, so the two gate on the
    same term (today association projects per pose-and-landmark block and the update over the scan's block: trace ratio
    median 1.06, max 35 on random covariances; the per-feature fallback reuses the stacked term from the prior). It
    would also cut the 1.3 ms the term costs against `SLAM-2`'s 0.23 ms margin (CHANGELOG.md, 2026-11-12).
  - **A `deep` false-free metric** for the mapping gates, whose neighbours lie in one obstacle: one seed's 2 false-free
    cells straddle a real 2 cm gap between two boxes (CHANGELOG.md, 2026-11-09).
  - **A SLAM report and CLI**, if wanted: the old item's possible PR 5.
  - **Relocalisation after a lost SLAM run** (from "Navigation without ground truth", CHANGELOG.md, 2026-12-03):
    `LostDetector` halts the robot for good. A recovery (stop, turn and match against the map built so far, or MCL on
    the SLAM grid with the frozen-map tooling; the localize mode of "Maps and named places across sessions" builds
    the same pieces), judged on layouts where SLAM is made to lose track: no judged episode
    of `PLAN-7` ever halted, so that run does not exercise it.
  - **Slow heading drift on 10 m layouts** (from the match gate fix, CHANGELOG.md, 2026-12-20): a few `E-big` runs
    end with a pose RMSE over 0.1 m (10 of 500 on layouts 84000 to 84499; in 2 of them the new gate accepted a match
    worse than odometry, in the rest no gate decision differs from the old gate's) and one collided (84347, about 6 cm
    off when it hit, its position covariance about 2 mm). The front end's covariance stays at millimetres while the
    drift grows, so a return to an early part of the map cannot correct it (81153 was lost that way). Loop closure,
    above, is the candidate fix.
  - **Grid alignment and the pose error**: the noisy-start row `S-slam-c-noisy`, whose map frame is rotated against the
    arena, scores about half the true-start rows' position error (11 against 22 mm, in tuning and judged; TESTING.md
    `PLAN-7`). Hypothesis, not tested: walls aligned with the 5 cm grid's axes quantise worse. Test it by rotating the
    map frame with no start error; if it holds, part of the true-start rows' error is a grid artefact.
  - **Map coverage for localising on a frozen map** (from "Localise on a frozen SLAM-built map", CHANGELOG.md,
    2026-12-03): on the 10 m arena the second pass leaves the area the map pass observed (coverage share about 0.9) and
    MCL comes back lost (big360 lost 11 and 15 of 50 on two judged seed blocks; the true-map filter none). A map pass
    that covers the arena (an exploration path, or a map merged over passes), or a filter that recovers on re-entry,
    scored by `FMAP-1`'s 10 m rows.
  - **The 64-beam map on the 10 m arena** (same source): `FMAP-1` row `big64` failed its error and NEES gates (+20.6 mm
    against +11.4, ratio 9.98 against 3.68) with a mean map ATE of 65 mm, three times big360's; the 5 m 64-beam row's
    NEES ratio (1.86, then 2.22) sits at its 2.0 gate. A better 64-beam map, or a measurement model that inflates its
    noise with the map's own uncertainty, judged on fresh `FMAP-1` seeds.

- [ ] **The explorer leaves small pockets never seen** (added 2026-12-17; found by "SLAM accuracy on the virtual
  robot", CHANGELOG.md, 2026-12-17).
  - **Description**: with the true pose, the frontier explorer still ends 9 of the 2D tuning layouts 12000 to 12099
    below coverage 0.99, and 85 % of the cells it leaves uncovered on them were never seen: small pockets behind
    obstacles or in corners that no frontier it chose looked into. On SLAM, 85 of those 100 layouts reach 0.99 against
    91 on the true pose; this is most of the rest of the gap to the registered share of 95 (`VR-6`, `EXPL-2`). Find why
    those pockets yield no frontier the explorer takes (frontier size and gain thresholds, the stop rule, the
    last-resort area) and fix it.
  - **Acceptance criteria**: on the tuning layouts, more layouts reach 0.99 on the true pose and on SLAM, with no lost
    run, collision or timeout added and the distance and time ratios to `E-oracle` within `EXPL-2`'s gates; judged on
    layouts never read before, registered before the run. The two misses accepted when the SLAM item closed
    (CHANGELOG.md, 2026-12-19) are the ones to beat: `VR-6`'s coverage (94 of 100 against 95) and `EXPL-2`'s time ratio
    (1.4847 against 1.472; 1.4906 in the rerun with the 0.999999 gate on layouts 85000 to 85499, CHANGELOG.md,
    2026-12-21). `VR-6`'s was measured on the virtual robot's old `Explorer`; `--explore` runs on the robot runtime
    since (CHANGELOG.md, 2026-12-22), so a rerun is on the runtime. Rooms 90000 to 90099 and 91000 to 91099 and
    layouts 83000 to 83499 and 85000 to 85499 are not run again.
  - **Edge cases**: a pocket smaller than the robot or out of the lidar's reach from every free pose cannot be seen and
    should not hold the explorer. On the virtual robot, tuning layout 10008 misses with the true pose too (65 cells
    never seen).
  - **Out of scope**: changing how coverage is measured; SLAM itself.

- [ ] **Sonar SLAM: the HC-SR04 model in the filters and in SLAM** (added 2026-11-30; builds on the opt-in physical
  preset `hc_sr04_physical()`, CHANGELOG.md, 2026-12-01; not picked)
  - **Description**: a sonar measurement model built from the physical HC-SR04 model (directivity, silence past the
    specular angle, echoes off a farther surface) in place of the cone model, so that the filters (`EkfLocalizer`, MCL)
    and the mapper weigh a sonar reading as the sensor makes it. On top of it, grid SLAM with sonars: a particle filter
    (FastSLAM-style) over the occupancy grid, against a cheap baseline that stacks about a second of sonar readings into
    one pseudo-scan by odometry and matches it with the scan-matching front end. `ScanMatchingSlam` refuses sensors with
    cones today, and `EkfSlam` needs lidar circle features. A single-pose front end is expected to fail on sonar: under
    the physical model the cone-model EKF lost 9 or 10 of 10 probe runs (at assumed noise of 1 to 5 cm) (HC-SR04 plan
    probes, 2026-11-30). So this is where keeping several pose hypotheses should pay, unlike on the lidar, where grid
    FastSLAM tied the single-pose fix at about 11 times the cost (CHANGELOG.md, 2026-11-29).
  - **Acceptance criteria**: judged on fresh seeds against gates registered after tuning, under the physical preset:
    the trajectory error after alignment against dead reckoning's, the map's occupied precision and cell accuracy,
    the share of runs lost, and an update time on one Jetson core. The measurement model is judged first, on
    localization with a known map, against the cone model on the same runs. Results under the placeholder constants
    are reported as such, and the gates are re-judged once a real sensor's calibration has replaced them.
  - **Edge cases**: five readings a step against the lidar's 360; long runs of missing echoes along smooth walls; an
    echo off a farther surface that reads as free space in between; particle depletion when every reading is lost
    for many steps; the 300 ms it takes to fire five sonars in turn against the simulator's 0.1 s step.
  - **Techniques**: sensor-specific measurement models, particle-filter SLAM, data association under sparse and
    ambiguous readings.
  - **Out of scope, follow-ups**: fusing sonar with the lidar (a sonar layer for glass and dark surfaces the lidar
    misses); loop closure (the "Loop closure and SLAM follow-ups" item); real hardware.

- [ ] **Planning follow-ups** (left open when Planning and control closed, 2026-11-19; CHANGELOG.md, 2026-11-19;
  `docs/benchmarks/planning_results.md`). Not picked.
  - **Discrete online misses at nominal sensors**: `P-online-d` fails 6 of the judged 500 layouts (50081, 50173, 50212,
    50299, 50384, 50437) with or without the edge-cell fix, 98.8 % against the 99 % gate (TESTING.md `PLAN-5`;
    CHANGELOG.md, 2026-11-29); cause not investigated. The cell-inflation gap of tuning layout 10042 stays a known limit
    (docs/learn/navigation/planning.md); if it is taken up, inflate by the distance to the surface the hits measured
    rather than the cell square, or use a finer grid near narrow gaps.
  - **The lidar online map under range noise**: on the 360-beam lidar the online rows stall as range noise grows, the
    discrete planner most (at noise 0.2: 78.8 % continuous, 17.4 % discrete; at 0.4: 43.4 % and 1.2 %; every failure a
    timeout), against the sonar rows' about 95 % at heavy noise (TESTING.md `PLAN-6`; CHANGELOG.md, 2026-12-02). Likely
    cause, not investigated: each of the 360 rays marks its own end cell, and one hit makes a cell occupied, so a noisy
    scan writes many false hits. To look into: the hit count or log-odds a lidar cell needs, or a range-dependent hit
    model; judged on the sweep's lidar rows against the published ones.
  - **A faster search for bigger arenas**: a pathological serpentine makes the fill 106 ms, and a 400 × 400 grid is
    about 16 times slower; a vectorised wavefront if bigger arenas come.
  - **SLAM's time cost** (from "Navigation without ground truth", TESTING.md `PLAN-7`, CHANGELOG.md, 2026-12-03): gate
    S3c failed, the continuous navigator's median time to goal on SLAM's pose 1.031 times the true pose's (6.7 against
    6.5 s; bound 1.016). Layout by layout the median ratio is 1.000, but SLAM is slower on 34 % of layouts, by about
    0.16 s on average. Find where the time goes (replans after pose jumps, reduced-margin plans, a slower approach to
    the goal); the 0.1 s time steps make a median-ratio gate coarse, so a mean or per-layout statistic may suit the
    next registration better. The rerun with the 2.5 cm grid and the 0.999999 gate on the same layouts (CHANGELOG.md,
    2026-12-21) is at 1.031 too.
  - **SLAM's step time with the 2.5 cm grid** (same rerun): gate S4 fails, the loop step's 10-step sliding p99 on one
    core 35.36 ms (`S-slam-c`) and 36.33 ms (`S-slam-d`) against 22 ms, from 18.85 and 20.22 ms with the 5 cm grid; the
    worst step, 72.8 ms, is within 100 ms. The likely cause is the finer grid, `match_subdivision` 2 (CHANGELOG.md,
    2026-12-17), since the gate adds no work per step; no run has changed the grid alone, so time that first. Find
    where the matcher spends the time (the subdivided grid's lookups, more iterations to converge) and make it cheaper,
    or have the maintainer re-register S4 for the finer grid.
  - **Layouts 70087, 70240 and 70487**: with the 5 cm grid both SLAM rows timed out on 70087 while both true-pose rows
    reached the goal; in the rerun `S-slam-c` times out on 70240 and `S-slam-c-noisy` on all three. Cause not
    investigated.

- [ ] **Frontier exploration follow-ups (proposed)**
  - **Grazing rays clear surface cells** (the ghost fix's root cause, CHANGELOG.md, 2026-12-11): a lidar ray that
    passes the edge of a cell holding part of a surface marks it free, and at +0.85 per hit and -0.20 per miss about 18
    grazing scans turn a saturated surface cell free; on tuning layout 12120 the two touching circles' surface cells
    reopened up to 50 times on SLAM. The explorer now works around it; a mapping fix (no free update where a ray only
    clips a cell, or none near another ray's end point) would also sharpen walls, but the grid is the scan matcher's
    map, so it moves every `SLAM-*`, `PLAN-*`, `FMAP-*` and `EXPL-*` number.
  - **Walls a cell thick close narrow passages** (the maintainer, 2026-12-09): on tuning layouts 12025 and 12057
    coverage is 0.91 to 0.95 on both `E-slam` and `E-truepose`: the map draws walls about a cell thicker than the
    arena, which closes passages 0.35 to 0.45 m wide that the coverage region counts as open. The explorer's last
    resort now squeezes through some of them (12025 to 0.983 and 12057 to 0.998 on `E-slam`; CHANGELOG.md, 2026-12-13),
    not all. The judged gates keep the current region; report the cells behind such passages separately, or grow the
    region's flood by a cell.
  - **Rooms and doors**: a seeded rooms-and-doors layout generator, so doors and corridors are judged on fresh layouts
    rather than the hand-built `E-edge` arenas (the maintainer's decision, 2026-12-08).
  - **Ratio gates from a widely spread tuning sample** (the judged run, 2026-12-09): `E-slam`'s distance and time ratios
    to `E-oracle` failed at 1.493 and 1.533 against bounds of 1.461 and 1.472; `E-truepose` was at 1.458 and 1.506, and
    `E-slam` at 1.008 against it (CHANGELOG.md, 2026-12-09; the 47caffb report in the history of
    `docs/benchmarks/exploration_results.md`). The tuning median's own 95 % bootstrap
    interval, 1.309 to 1.491, held the bound: `FMAP-1`'s rule resamples the tuning layouts, so it covers a judged run's
    spread around the tuning median but not that median's error. Set the next ratio gate from a two-sample bound (or
    more tuning layouts), and find why the explorer's tour is about 1.5 times the true map's: choosing on a map still
    being built, or `E-oracle` ordering its targets with the whole arena known. The rerun after the ghost fix
    (2026-12-12, layouts 81000 to 81499) passed both at 1.429 and 1.471, but `E-truepose` was at 1.433 and 1.486, over
    the time bound: the gap and the question stand.
  - **The last resort's leftovers** (CHANGELOG.md, 2026-12-13): `E-big` still stops early on layout 12158 (coverage
    0.897; the last resort runs and finds nothing to try; not investigated). The area rule counts unknown space inside
    solid obstacles, so 4 of 500 runs drive to a gap that shows nothing new, which takes `E-slam`'s time ratio on
    layouts 81000 to 81499 to 1.478, over the 1.472 bound: tell an obstacle's inside from a room, and choose the rule on
    layouts not read yet. A judged run on fresh layouts (82000 to 82499) is the maintainer's decision.
  - **An exploration policy learned with RL**, compared against this explorer as the baseline.

- [~] **Behaviour layer** (picked 2026-12-22)
  - **Progress**: PRs 1, 2 and 3a of 6 (PR 3, voice behind the arbiter, comes as 3a, 3b-1, 3b-2 and later 3c). PR 1, the
    command arbiter (`feature/command-arbiter`; CHANGELOG.md, 2026-12-22): `ArbiterStep` and the keys as a user source
    in `--explore`; PR 2, the plain viewer on the runtime (`feature/plain-viewer-runtime`; CHANGELOG.md, 2026-12-23):
    `cli.run_arbitrated`, and `Teleop` retired; PR 3a, the runtime's fixes (`feature/arbiter-runtime-fixes`;
    CHANGELOG.md, 2026-12-23): the latch read before the inbox, a halt on a stop's tick that stop's, and the forfeit
    rule at equal priority. Next: 3b-1, voice through the arbiter beside the old dispatcher (`VoiceListener` posting
    typed voice events from a listener thread, `VoiceSource` a runtime step owning the lease, resume and light); 3b-2,
    the `listen` tool on `run_robot` and `VoiceDispatcher` removed (breaking, rl-hardware 0.3.0, with migration notes);
    3c, `--voice` in the virtual command line; then the executive state machine (the safe state after a failed task is a
    decision for its plan); go to a pose and return to the start; named places (once "Maps and named places across
    sessions" has them). The plan is in the PR 3a description. Deferred: the arbiter giving the drive back to the source
    that held it before a reflex, with the sonar reflex item, since nothing yet pre-empts a user source; an e-stop gets
    a hold of its own in its item.
  - **Decisions** (the maintainer's, 2026-12-22): holds are per source, so a stop is lifted by its own source or a
    higher one (Home lifts the explorer's stop and a halt nobody ordered, not voice's); in `--explore` the keys take the
    drive and hand it back at zero. On 2026-12-23, for the plain viewer on the runtime: the runtime's 100 ms tick; a
    drive watchdog under 200 ms (two ticks) refused in every mode; the arbiter's decisions printed in the plain viewer
    too; End no longer stops the robot, sonar lines every 300 ms, keys read per tick and a timed run ending halted up to
    100 ms before `--seconds`; one rule running the world on to `--seconds`, for `--explore` too; one PR with the
    characterisation first; and `Teleop`, `cli.run` and `SONAR_PERIOD_NS` removed in a breaking commit. Also on
    2026-12-23, for voice behind the arbiter: a source that lost the drive to a peer's new command at equal priority
    needs a new command to take it back (the drive's return after a reflex waits for the sonar reflex); no generation
    count on the drive's latch (the runner reads it before the inbox, a direct halt posts its stop first, and a halt
    first seen on a stop's tick is that stop's); the `listen` tool ticks every 50 ms, keeping 100 to 300 ms watchdogs;
    `VoiceDispatcher` is renamed `VoiceListener`, in an additive PR then a breaking one.
  - **Description**: a small task executive above the navigator: a behaviour tree or state machine with tasks such as
    explore, go to a named place, return to the start, follow a target (a simulated target until "Camera perception"),
    and stop. Named places are saved poses on the map (the "Maps and named places across sessions" item). Commands come
    from a plain interface, so the voice module, a keyboard or ROS 2 can drive it.
  - **Command arbitration** (added 2026-12-21): typed commands from several sources (keys, voice, behaviours, later a
    language model) go through one arbiter, with the priority stop > safety reflex > user or voice > autonomy, and
    only the arbiter commands the drive. Since PR 1, `--explore`'s explorer and keys go through `ArbiterStep`
    (`rl_hardware.runtime.arbiter`); since PR 2 the plain viewer's keys too; one source still commands the drive
    directly: `VoiceDispatcher` on a move intent and its lease (`rl_hardware.voice.dispatcher`, `_move` and the
    lease check). The arbiter runs in a runtime step (`rl_hardware.runtime`; CHANGELOG.md, 2026-12-22),
    on its clock; the `Inbox` may need a bound once events have priorities.
  - **Acceptance criteria**: in simulation, a scripted list of commands runs to the end with each task's result
    reported; a stop takes effect on the next step from any state; a failed task (unreachable place, lost
    localization) ends in a defined safe state, not a crash; each task has a timeout; a command refused for its
    priority is recorded with the reason.
  - **Edge cases**: a new command while a task runs (it replaces the task when of equal or higher priority, so a
    stop always wins); a named
    place outside the current map; a task that never ends (a timeout); a voice move during exploring; two commands
    of the same priority in one step.
  - **Techniques**: behaviour trees, task-level control, safety priorities.
  - **Out of scope**: speech (the "Voice commands" item), learning behaviours, and a robot's own routines (what it
    does when idle, its light and sound moods): they belong to the robot's repository, built on this layer.

- [ ] **Camera perception (proposed)**
  - **Description**: perception beyond range sensors with a camera on the robot: detect and track a person to follow
    (a pretrained detector on the GPU), and fiducial markers (AprilTag or ArUco) as known landmarks for docking and for
    relocalizing. The output is plain data (a bearing, a range, a pose) for the behaviour layer and the filters.
  - **Feasibility**: plausible on the Orin's GPU through ONNX Runtime or TensorRT; not prototyped.
  - **Needs**: the maintainer's choice of camera and of the new dependencies (a detector model, OpenCV or a marker
    library).
  - **Techniques**: object detection and tracking, camera calibration, fiducial pose estimation, running models on
    an embedded GPU.

- [~] **Hardware and ROS 2** (picked 2026-12-09)
  - **Progress**: first a ROS 2 node over the navigation library, in two stacked PRs (the maintainer's decisions,
    2026-12-09: Python nodes first; a new `rl-ros` distribution and a thin `ament_python` package; `nav_msgs/Odometry`
    in, `Twist` out; a real-time sim bridge without `/clock`). PR 1, the nodes' logic without ROS (`rl_ros`), is done
    (CHANGELOG.md, 2026-12-09), and so is PR 2, the rclpy navigator and sim bridge nodes with `ros2/rl_ros_bringup`
    (launch, parameters, RViz; `TESTING.md` `ROS-1` to `ROS-3`, run headless; CHANGELOG.md, 2026-12-10). Then a sonar
    or drive node over `rl_hardware`, then a C++ policy node over the C export (its observation moved out of
    `gym_env.py` first, with a parity test). Open: RViz on a display (`ROS-2`); a ROS-only CI job in a `ros:jazzy`
    container; whether `Twist` or `TwistStamped` suits Jazzy's controllers; MuJoCo beside apt NumPy 1.26 for a
    virtual-robot bridge.
  - **First step, acceptance criteria**: in CI with no ROS, the `rl_ros` cores in closed loop with the simulator give
    `E-slam`'s commands on a seeded layout and explore it to `complete`, and navigate mode reaches a goal given in
    `map` (both met by PR 1); the command is zero within `scan_timeout` of the last scan stepped and stays zero until a
    fresh one, and lost or finished is zero for good; on the Jetson with Jazzy (`ROS-1` to `ROS-3`, PR 2) the launch
    explores a layout in RViz with the map building, and killing the bridge stops `/cmd_vel` within the timeout.
  - **First step, edge cases**: scans that stop, arrive late or out of order, or before their odometry; a scan whose
    beam count or angles change; NaN, ±inf and out-of-range readings (REP 117); non-finite commands or odometry; a goal
    in another frame, outside the arena, in explore mode or before the map is ready; odometry wrapping ±pi or jumping
    (a restarted base); a step longer than the scan period; commands beyond `v_max` or `omega_max`.
  - **First step, out of scope**: lidar and motor drivers, a laser not at `base_link`'s centre and yaw (needs a TF
    lookup), an unknown arena size, relocalisation, `/clock` and lockstep simulation, rosdep keys or `ament_python`
    packaging for `rl-navigation` itself, and ROS tests in CI.
  - **Description**: The modules of "Robot Components" (below) put together on the robot: the sonar readings into
    the step 2 filters and the online map, the motors and odometry under the planner's follower, then the lidar, and
    ROS 2 nodes (sensor publisher, estimator, mapper, planner, policy) over the plain-Python core. Ends with the
    simulated policy and planner run on the robot, and a report of what transferred and what did not. New
    dependencies (ROS 2, a lidar driver) are the maintainer's decision when the item is planned.
  - **Follow-ups for a real base (proposed, 2026-12-21)**:
    - Wheel encoders: the MOTORplate's tachometer inputs ("Motor driving", Needs) or GPIO quadrature. There is no
      real encoder driver yet; the virtual robot's `VirtualEncoders` is the only one.
    - A 2D lidar driver. SLAM and localization need one: `FrozenGridMap` refuses a sensor with cones, and sonar-only
      SLAM is the open "Sonar SLAM" item. The lidar is a part to buy and likely a new dependency (the maintainer's).
    - SLAM without a known arena size (out of scope of the first step, above): today `SlamNavigator.build` sizes
      its grid from the arena.
    - A sonar proximity reflex (the arbiter's "safety reflex" priority, so after the "Behaviour layer"'s
      arbitration) and a GPIO e-stop input that halts the drive as a stop command does.
    - Camera work stays the "Camera perception" item.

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

### Robot Components (added 2026-11-29)

Drivers for a small robot's parts, built one module at a time (the maintainer, 2026-11-29). In build order: the pins
come first, since the sonar, the lights and the motors all run through them, and voice comes last, since it commands the
others; the HC-SR04's model, driver and calibration are built in simulation before the sonar is wired. Shared by all of
them:

- **Placement**: the `rl-hardware` distribution (package `rl_hardware`; moved out of `rl_navigation.hardware` on
  2026-12-03, when ARCHITECTURE.md's move trigger fired with the GPIO item). It depends on `rl-navigation` for the
  sonar's simulated module and calibration, never the reverse. Its GPIO interface and fake backend import the standard
  library only, and no module imports Gymnasium or `rl_core`, so the robot can import them without the trainer.
- **Every driver sits behind a small interface with a fake backend**, so the tests and CI run without the board,
  and code written against the fake runs unchanged on the Jetson. Tests that need the real board are marked and
  skip elsewhere, as the `needs_*` marks do (`tests/helpers.py`), with a `TESTING.md` row each for the maintainer.
- **New dependencies are the maintainer's decision** when each item is planned (CLAUDE.md), and so is any wiring or
  part to buy.

- [ ] **LED brightness (PWM)** (split from "GPIO pins and LED lights", the maintainer's decision, 2026-12-03; that
  item is done, CHANGELOG.md, 2026-12-03)
  done, CHANGELOG.md, 2026-12-03)
  - **Description**: an LED's brightness through the header's PWM pins (15, 32 and 33 on this board, `3280000.pwm`,
    `32e0000.pwm` and `32c0000.pwm` under `/sys/class/pwm`): a `PwmChannel` interface with a fake, a sysfs backend
    that finds the chip by device name, and `PwmLed` with brightness 0 to 1.
  - **Blocked on** the pinmux: the pins are probably still in their GPIO function, and switching them (`jetson-io`,
    then a reboot) is the maintainer's step.
  - **Acceptance criteria**: the fake records every configure, enable and release; on the robot, brightness rises
    visibly from 0.1 to 1.0 (a `TESTING.md` row); the channel is disabled and unexported on exit.

- [ ] **Sonar sensor library (HC-SR04)**
  - **Description**: the on-hardware half of the HC-SR04 work. The physical model, the GPIO interface, the fake backend,
    the `RangeFinder` interface, the driver, the calibration and `hc_sr04_physical()` are built and tested in simulation
    (CHANGELOG.md, 2026-11-30 and 2026-12-01), and the libgpiod backend (`rl_hardware.linux_gpio`) with the header's pin
    map is built (CHANGELOG.md, 2026-12-03). Here: the first wiring session, which also runs the GPIO item's wired rows
    (TESTING.md `GPIO-2` to `GPIO-5`: an LED with a series resistor on pin 29 blinking at the set rate, a jumper from
    pin 29 to pin 31 for kernel edge timestamps and jitter, the release and busy checks; written, not yet run; they
    replace `TimestampModel`'s placeholder spreads), the wiring with a level shifter or divider on the 5 V echo line,
    and one calibration run at measured distances that replaces the placeholders in `rl_navigation.sim.sensors.hc_sr04`
    and in the physical model. Later, the readings feed the existing estimation, mapping and SLAM code in place of the
    simulated `RangeSensor` (in "Hardware and ROS 2").
  - **Acceptance criteria**: on the robot, readings at measured distances from 0.1 to 3 m are within the datasheet's
    accuracy, and the fitted noise and dropout are reported with the number of readings behind them.
  - **Edge cases**: the echo pin is 5 V and needs a level shifter or divider for the 3.3 V header; Linux scheduling
    jitter of tens of microseconds is several millimetres of range, so timing uses kernel edge timestamps, not a
    Python busy loop; several sonars fired together hear each other's echoes, so they fire in turn with a gap;
    soft or angled surfaces give no echo; the simulator models five sonars, and a robot may carry fewer.
  - **Techniques**: sensor drivers and timing, calibration against ground truth, fitting a noise model, the
    sim-to-real gap for a range sensor.
  - **Follow-ups from the simulation work**: several sonars fired in turn (order, gap, the scan's timing), crosstalk,
    ghost echoes and bistatic paths; fitting the physical model's placeholders (R0, amplitude jitter, piston radius,
    Q) from logs at known angles; a test of the calibration's interval coverage over repeated simulated logs (the
    review's 200-seed check found 92.5 to 96 %); a later experiment PR, the maintainer's to pick, adding rows for
    `EST-1`, `EST-2` and `MAP-1` under `hc_sr04_physical()` on fresh seeds beside the published ones, never replacing
    them (the plan recommended waiting until a real calibration has replaced the placeholders). The simulator is 2D,
    so the floor's echo and obstacle height stay out of the model.
  - **Out of scope**: the lidar driver, and running the filters on real readings (both in "Hardware and ROS 2").

- [~] **Motor driving** (picked 2026-12-07)
  - **Progress**: three PRs, the maintainer's choice of 2026-12-07. PR 1, the motor interface, differential-drive
    kinematics, ramping, the watchdog and a fake board (no new dependency), is done (CHANGELOG.md, 2026-12-07). PR 2, a
    virtual robot in MuJoCo (`rl_hardware.virtual`, the `virtual` extra), whose motor board, LEDs and HC-SR04 sonars
    are emulated so the drivers run on it unchanged, is done (CHANGELOG.md, 2026-12-07), and so is its follow-up,
    recording it to an MP4 from a key script (`--record`, `--keys`, `--demo`). Follow-ups noted: a real-time
    runner for a ROS 2 node, a navigation policy driving the virtual robot, and a simulated lidar (its own progress
    note, below). PR 3 is two: PR 3a,
    the Pi-Plates MOTORplate driver (DC motors over SPI, `rl_hardware.motorplate`, `probe` and `stop`), is done
    (CHANGELOG.md, 2026-12-08). PR 3b is two: PR 3b-1, `spin` and the wheels-lifted calibration (duty to wheel
    speed, giving the robot's `DriveParams` in a TOML file), is done, and so is rehearsing it on a simulated plate
    (`--simulate`, `MOT-0`) (CHANGELOG.md, 2026-12-08); PR 3b-2, after
    `MOT-2` has run on the robot, adds `drive` and the floor runs (`MOT-3`: speed scale, then `wheel_base` and
    `noise_per_metre`), and resends CONFIG while running if `MOT-2` shows the plate takes it live. The board has no
    failsafe of its own.
  - **Progress, simulated lidar** (picked 2026-12-14): done in three PRs (CHANGELOG.md, 2026-12-14 and 2026-12-15):
    wheels that hold the ground, a lidar and wheel encoders with `--explore`, and `evaluate_virtual_explorer.py` with
    SLAM's map in the recording's inset. Its judged run passed 3 of 4 gates; the coverage gate failed, and
    "SLAM accuracy on the virtual robot" (closed 2026-12-19, CHANGELOG.md) took it up.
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
  - **Techniques**: PWM motor control, H-bridges, differential-drive kinematics, odometry, watchdogs and
    fail-safe design.
  - **Needs**: the board is a Pi-Plates MOTORplate (the maintainer, 2026-12-07). Open until PR 3b: whether the motors
    have encoders (the plate reads four tachometer inputs), the plate's address jumpers, and which terminals drive the
    left and right wheels (any two channels; M3/M4, channels 2 and 3, for the finer PWM: the library's 5/8 on M1-M2
    is their full power on a coarser PWM, not a lower speed).
  - **Out of scope**: closed-loop path following on the real robot (the planner's follower, in "Hardware and ROS 2").

- [~] **Voice commands** (picked 2026-12-10)
  - **Progress**: PR 1a, the microphone interface, the intent grammar and the dispatcher with its model-independent
    stop, PR 1b, a virtual microphone on the virtual robot with placeholder motor noise (`VOICE-1`), and PR 2a, the
    `arecord` microphone with WAV clips and resampling (`VOICE-2`), and PR 2b, Vosk speech recognition and `python -m
    rl_hardware.voice` with a dry run on a fake motor board (`VOICE-3`, `VOICE-4`), are done (CHANGELOG.md,
    2026-12-11; the maintainer's decisions: Vosk on the CPU, restricted to the grammar's words; a `voice` extra on
    Linux only, not installed in CI; clips kept local; the model a documented manual download; stop words
    configurable). PR 2c-1, the motors stopping on Ctrl-Z, a second Ctrl-C and behind a hung write, found by the
    safety review of 2c, and PR 2c-2, `listen --drive`, the real motors, starting halted (`VOICE-5`), are done too
    (CHANGELOG.md, 2026-12-12), and so is PR 2d, the motor guardian, a second process that stops the motors after a
    SIGKILL, a freeze or a crash (CHANGELOG.md, 2026-12-13). Left: the rows on the robot, `VOICE-2` to `VOICE-5`. On
    synthetic clips a partial "stop" usually comes within about 240 ms and a
    final 0.7-0.9 s after speech ends, and steady noise can decode as "halt": `VOICE-3` and `VOICE-4` measure both
    with a real voice and the motors running.
  - **Description**: a module that listens on a microphone and turns a spoken command ("forward", "turn left",
    "stop", "lights on") into an intent that drives the motors and LED modules through their interfaces. Speech
    recognition runs offline on the Jetson, behind a wake word; the candidates are Vosk (small, on the CPU) and a
    Whisper model on the GPU (`whisper.cpp` first; `faster-whisper`'s CUDA build on aarch64 is to be checked).
  - **Emulated microphone** (the maintainer, 2026-12-07): a microphone interface with a virtual backend that plays
    recorded or synthesised clips (a command, motor noise mixed in), so the virtual robot of "Motor driving" can be
    spoken to as the robot will be.
  - **Acceptance criteria**: on recorded audio clips (no microphone needed in CI), each command maps to its intent and
    unknown speech to none; the intent parsing is tested on text alone; on the robot, the share of commands
    recognised and the time from the end of speech to the action are reported (a `TESTING.md` row).
  - **Edge cases**: "stop" must work at once and must never depend on the network or on recognition confidence
    alone, so a physical stop stays; motor noise reaches the microphone; a command misheard as a drive command;
    the model's memory beside the rest of the stack on the Orin.
  - **Techniques**: audio capture, on-device speech models, intent parsing, human-robot interaction, keeping a
    safety path independent of a model.
  - **Needs**: a USB microphone, and the maintainer's choice of speech model (a new dependency).
  - **Follow-ups (proposed, 2026-12-21)**:
    - An extensible grammar, so a robot registers its own phrases and intents without editing `voice.intents`
      (`_PHRASES`, `COMMAND_WORDS`); it reaches the stop-word check in `voice.dispatcher` (`_stop_words`), the
      recogniser's word list (`grammar_words`, which `voice.vosk_recognizer` reads) and `voice.cli`.
    - After the "Behaviour layer"'s arbitration: the dispatcher hands intents to the arbiter instead of driving,
      and records an intent it has no handler for (`VoiceDispatcher.handle` matches `Stop`, `Move`, `Lights` and
      `Resume` only). The stop path stays independent of the model; a later language-model intent source goes
      through the arbiter, never on the stop path.
    - An injected clock, so a live wall-clock microphone can drive a paced simulation (`listen` refuses a frame timed
      on another clock).
    - A cross-platform microphone behind `audio.microphone.Microphone` (sounddevice: a new dependency, the
      maintainer's decision), and the `voice` extra on Windows: vosk 0.3.45 has a `win_amd64` wheel but no macOS one
      (PyPI, 2026-12-21). The extra is Linux-only by the maintainer's decision of 2026-12-11; widening it reopens
      that decision, which stays theirs.
  - **Out of scope**: speaking back (the "Audio out" item); a robot's own phrases and intents, which it registers
    from its own repository.

### Robot Platform (added 2026-12-21)

What a robot built on the `rl-*` wheels needs between the drivers and its own code, so that the same robot code runs
on the virtual robot and on the real one. Proposed, not ordered: the maintainer orders and picks them. Shared by all of
them:

- **The split**: the general parts live here (interfaces, the runtime, the virtual robot's side, drivers, players);
  what makes a robot that robot lives in its own repository and builds on them: its model, pin map and calibration,
  the assembly of its real hardware, its routines, its phrases, sounds and place names, and the timing of its whole
  loop.
- **Related items elsewhere**: command arbitration and tasks ("Behaviour layer"), an extensible voice grammar
  ("Voice commands", follow-ups), and encoders, a lidar driver, an e-stop and a sonar reflex ("Hardware and ROS 2",
  follow-ups for a real base).

- [ ] **Audio out (proposed)**
  - **Description**: a `Speaker` protocol beside `audio.microphone.Microphone`, a fake that records what it plays, a
    real backend, and a clip and tone player that advances each tick like the LED patterns. On Linux an `aplay`
    backend mirrors the `arecord` microphone with no new dependency; a cross-platform sounddevice backend is a new
    dependency and the maintainer's decision. The virtual robot plays to a file or a fake.
  - **Acceptance criteria**: the fake records each clip and tone with its time on the robot's clock; a clip in another
    sample rate is resampled or refused with a clear error; a stop or a new clip cuts the one playing; `TESTING.md`
    gains a row for the real speaker.
  - **Edge cases**: no audio device; the device busy; the microphone hearing the speaker (the voice dispatcher must
    not act on the robot's own sounds).
  - **Techniques**: audio output, non-blocking playback, acoustic echo on a robot.
  - **Runtime** (CHANGELOG.md, 2026-12-22): the player runs in a runtime step, ticked like the LED patterns, and the
    speaker and the microphone join `HardwareBundle` as optional fields.
  - **Needs**: a speaker on the robot, and the maintainer's choice of the cross-platform backend.
  - **Out of scope**: speech synthesis; a robot's own sounds, which live in its repository.

- [~] **Maps and named places across sessions** (picked 2026-12-22)
  - **Progress**: PRs 1, 2a and 2b of 4. PR 1, map persistence (`feature/saved-maps`): `rl_navigation.mapping.SavedMap`
    and `--explore --save-map FILE.npz`; PR 2a, the goal drive shared with `SlamNavigator` (`feature/goal-drive`):
    `rl_navigation.autonomy.GoalDrive` and `LostDetector.record` (CHANGELOG.md, 2026-12-22); PR 2b, the localize mode
    (`feature/map-navigator`): `rl_navigation.autonomy.MapNavigator`, `go_to` and `status`, `place_problem`
    (CHANGELOG.md, 2026-12-23). Next: PR 3, named places and the two-session check (the "Behaviour layer"'s PR 1, which
    it needed, has landed). For PR 3: a "here" place can be refused or unreachable (in 3 of 68 probe runs a goal where
    the robot stood was `too_close` on the saved map or had no path to it), so `--place dock=here` must report that; and
    `SlamNavigator.go_to` refuses an unobserved goal, which a later navigate mode on SLAM may need.
  - **Decisions** (the maintainer's, 2026-12-22): the lost check is accepted when, from the true start on rooms
    10000-10047 with noise independent of the run that built the map, it reports no false lost and no contact; every
    wrong-room start is lost before any motion over 0.05 m; every 1 m start error is lost, or settles within 0.1 m of
    the true pose, before any motion over 0.05 m (amended 2026-12-23, when room 10039 found its true pose before
    moving); and a kidnap is lost within 10 updates. The two-session check is a CI test plus a 10-room report. The
    navigation-task modules in `rl_hardware/runtime` (`explore.py`, `localize.py`, a later `navigate.py`) may import
    `rl_navigation.autonomy`, `planning` and `mapping.saved_map`.
  - **Description**: save and load a SLAM map as `.npz` (no pickle); a localize mode, `MclLocalizer` on a
    `FrozenGridMap` of the loaded map, with a lost check; and named places stored as poses in the map frame. Today
    `SlamNavigator.build` always starts an empty map, and going to a place works only in the session that explored.
    `MclLocalizer` does not fit the `Slam` protocol (it has no `grid`, and its `update` returns an `MclUpdate`), so
    the localize mode gets its own loop, `MapNavigator` (PR 2b), sharing the goal drive with `SlamNavigator` (PR 2a).
  - **Acceptance criteria**: a map saved and loaded is equal cell for cell, with its frame and resolution; a file
    that is not a map, or from another format version, is refused; on the virtual robot, a second session on the
    loaded map localizes from a known start and reaches a named place saved in the first; a lost localizer halts the
    drive as `LostDetector` does.
  - **Edge cases**: a start pose far from the true one; a room changed since the map was made; a named place in
    unobserved or occupied cells; the 10 m arena's coverage problem ("Loop closure and SLAM follow-ups", map
    coverage).
  - **Out of scope**: global relocalisation from an unknown start (with "Relocalisation after a lost SLAM run"),
    map merging, a robot's place names.
  - **Techniques**: map persistence, Monte Carlo localization on a prior map, map frames.

- [ ] **Step times on the Orin, and C++ only where measured (proposed)**
  - **Description**: each module's step time on the Jetson Orin Nano, pinned to one core: SLAM and exploring, voice
    recognition, audio in and out, later the camera; reported per module as the exploration report's "Step time on one
    core" is, so a robot can add up its own budget. One SLAM-and-explore step is measured on one core already, on
    a machine the report does not name: median 45.38 ms, worst 102.0 ms, on layouts 85000 to 85099 after the match
    gate fix (`docs/benchmarks/exploration_results.md`), so its worst step overruns a 10 Hz period. A kernel that a
    robot's measured loop shows over budget is ported to C++ (nanobind or pybind11, a new dependency and a build
    change for the wheels: the maintainer's decision), keeping the NumPy version as the reference with a parity
    test.
  - **Acceptance criteria**: a report of median, 99th percentile and worst step per module, with the layouts or
    clips, the core and the load; any port matches its NumPy reference within a stated tolerance and is measured
    faster on the Orin.
  - **Edge cases**: thermal throttling over a long run; other load on the core; a first call's warm-up (imports,
    allocation) counted as a step; a module whose cost depends on the map's size or the scan's beam count.
  - **Techniques**: profiling on an embedded board, real-time budgets, Python-to-C++ bindings.
  - **Needs**: the maintainer's choice of binding library and of the build change for the wheels, when a port is
    planned.
  - **Out of scope**: a robot's whole loop and how it splits into processes and cores (its repository's); porting
    anything not measured over budget.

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

- [ ] **A learned flanking enemy**: PPO on the discrete tactical actions against the game's scripted player bot, one
  room. The claim, the reward and the win-rate band are written down before the run. The environment
  is done (CHANGELOG.md, 2026-12-14). Blocked on the game carrying out more than two tactics and on
  the game's C# reader of the JSON weights (`docs/json-weights.md`; CHANGELOG.md, 2026-12-13).
- [ ] **A learned boss**: the player's habits (parry rate, kiting, dodge timing) as observations,
  trained against bots with different play styles. Blocked on the flanking-enemy item and the game's boss arena.
- [ ] **An RL playtest bot (proposed)**: a player agent trained against the scripted enemies to find what humans miss
  (unblockable combos, cheese spots, enemies that get stuck); it never ships in the game (the game's planned
  playtest bot). It needs a step protocol that plays the player's side; today's plays the enemy's.
