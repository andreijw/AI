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
| Isaac ROS on the robot | Phase 8 "Hardware and ROS 2" (Isaac ROS 4.6 supports Jetson Orin on JetPack 7.2; Isaac ROS documentation, read 2026-11-09) |
| Autonomous navigation | Phase 8 "Navigation without ground truth", then "Frontier exploration" and the "Behaviour layer" (proposed); "Loop closure and SLAM follow-ups" and "Planning follow-ups" (planning and control: CHANGELOG.md, 2026-11-19) |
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

- [ ] **Localise on a frozen SLAM-built map with a likelihood-field measurement model** (added 2026-11-29, when 3b
  of "Occupancy-grid mapping and SLAM" was dropped; not picked)
  - **Description**: let the robot map once (the scan-matching front end, which maps every scan since 2026-11-29) and
    then localize on that frozen grid. MCL first, weighting each particle by the likelihood field of the grid
    (`rl_navigation.mapping.fields.DistanceField`) rather than by ray casting; an EKF variant on the same measurement is
    optional. It replaces 3b's ray-cast `GridMap`, whose probe evidence is in the CHANGELOG's "3b dropped" entry
    (2026-11-29). The SLAM-4 10 m rows score the map such a run would freeze (map precision 0.963 with 64 beams, 0.999
    with 360; CHANGELOG.md, 2026-11-29).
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
  - **Out of scope**: building the map (mapping PR 1 and the scan-matching front end), a ray-cast `RangeMap` for the
    existing EKF, the HC-SR04, and changing the robot's arena.

- [ ] **Sonar SLAM: the HC-SR04 model in the filters and in SLAM** (added 2026-11-30; after "HC-SR04 simulation,
  driver and calibration before wiring", whose PR 6 adds the opt-in physical preset; not picked)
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
  - **Lidar rows**: the comparison plays the HC-SR04 sensor only.
  - **A faster search for bigger arenas**: a pathological serpentine makes the fill 106 ms, and a 400 × 400 grid is
    about 16 times slower; a vectorised wavefront if bigger arenas come.

- [ ] **Navigation without ground truth (proposed)**: the whole stack in one loop in simulation
  - **Description**: today each layer is judged with the others given the truth: the planner rows use the true pose
    (`Navigator` with `TrueMap` or `OnlineMap`), and SLAM is scored while a wanderer drives on the simulator's state,
    never with the planner steering on SLAM's own estimate. Here the scan-matching SLAM front end gives both the pose
    and the map (a `PlanningMap` over its grid), the `Navigator` plans on them, and `PurePursuit` drives from the
    estimated pose. Nothing in the loop reads the simulator's state.
  - **Acceptance criteria**: judged on fresh layouts against gates registered after tuning: the share of goals reached,
    collisions and time to goal, each against the same navigator on the true pose and map (needs the lidar rows of
    "Planning follow-ups" as its baseline); the pose error while driving; the time one loop step takes on one Jetson
    core.
  - **Edge cases**: a SLAM pose that jumps after a scan match moves the robot along its path in one step; a wall the map
    has not seen yet; a goal in space no scan has reached; a lost SLAM run (detected, for example, by N consecutive
    updates without an accepted match: `ScanMatchUpdate.match` None or not `accepted`) must stop the robot, not drive it
    on a wrong pose.
  - **Techniques**: closing the estimation and control loop, separation of estimation and control in practice.
  - **Out of scope**: the HC-SR04 (the front end is lidar only), exploration (the next item), real hardware.
  - **Replaces** the planning follow-up "The EKF pose in the loop".

- [ ] **Frontier exploration (proposed; after "Navigation without ground truth")**
  - **Description**: the robot starts in an unknown arena with no goal and maps it by itself. The frontiers are the
    free cells of the SLAM grid next to unknown ones; the explorer picks one (by distance and the unknown area it
    may reveal), drives there through the `Navigator`, and stops when no reachable frontier is left.
  - **Acceptance criteria**: judged on fresh layouts: the share of the reachable free space mapped, the map's
    precision and recall against the arena, the distance driven and the time taken, against an upper bound such as
    a run on the true map's frontiers; no collisions.
  - **Edge cases**: a frontier behind a gap narrower than the robot; a frontier that never closes (a gap in the
    sensor's view, sensor dropout); oscillating between two frontiers of equal value; doors and corridors.
  - **Techniques**: frontier-based exploration, information gain, exploration as a planning problem.
  - **Out of scope**: learning an exploration policy with RL (a possible follow-up that compares against this
    baseline), several robots.

- [ ] **Behaviour layer (proposed)**
  - **Description**: a small task executive above the navigator: a behaviour tree or state machine with tasks such as
    explore, go to a named place, return to the start, follow a target (a simulated target until "Camera perception"),
    and stop. Named places are saved poses on the map. Commands come from a plain interface, so the voice module, a
    keyboard or ROS 2 can drive it.
  - **Acceptance criteria**: in simulation, a scripted list of commands runs to the end with each task's result
    reported; a stop takes effect on the next step from any state; a failed task (unreachable place, lost
    localization) ends in a defined safe state, not a crash.
  - **Edge cases**: a new command while a task runs (it replaces the task, except that stop always wins); a named
    place outside the current map; a task that never ends (a timeout).
  - **Techniques**: behaviour trees, task-level control, safety priorities.
  - **Out of scope**: speech (the "Voice commands" item), learning behaviours.

- [ ] **Camera perception (proposed)**
  - **Description**: perception beyond range sensors with a camera on the robot: detect and track a person to follow
    (a pretrained detector on the GPU), and fiducial markers (AprilTag or ArUco) as known landmarks for docking and for
    relocalizing. The output is plain data (a bearing, a range, a pose) for the behaviour layer and the filters.
  - **Feasibility**: plausible on the Orin's GPU through ONNX Runtime or TensorRT; not prototyped.
  - **Needs**: the maintainer's choice of camera and of the new dependencies (a detector model, OpenCV or a marker
    library).
  - **Techniques**: object detection and tracking, camera calibration, fiducial pose estimation, running models on
    an embedded GPU.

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

### Robot Components (added 2026-11-29)

Drivers for a small robot's parts, built one module at a time (the maintainer, 2026-11-29). In build order: the pins
come first, since the sonar, the lights and the motors all run through them, and voice comes last, since it commands the
others; the HC-SR04's model, driver and calibration are built in simulation before the sonar is wired. Shared by all of
them:

- **Placement** (the architect review of the HC-SR04 plan, approved 2026-11-30): a `rl_navigation.hardware` package,
  whose GPIO interface and fake backend import nothing from `rl_navigation`, so that moving it to its own distribution
  later is a rename. Like `rl_navigation.sim`, the modules import neither Gymnasium nor `rl_core`, so the robot can
  import them without the trainer.
- **Every driver sits behind a small interface with a fake backend**, so the tests and CI run without the board,
  and code written against the fake runs unchanged on the Jetson. Tests that need the real board are marked and
  skip elsewhere, as the `needs_*` marks do (`tests/helpers.py`), with a `TESTING.md` row each for the maintainer.
- **New dependencies are the maintainer's decision** when each item is planned (CLAUDE.md), and so is any wiring or
  part to buy.

- [ ] **GPIO pins and LED lights**
  - **Description**: a module that drives the Jetson's 40-pin header: name a pin, set it as an input or an output, read
    and write it, wait for an edge with a timestamp, and release every pin on exit. On top of it, LEDs: on, off, blink
    patterns and, on the header's PWM pins, brightness. This board has `/dev/gpiochip0` and `/dev/gpiochip1`, the
    libgpiod 1.6.3 tools and `python3-jetson-gpio` 2.1.13 in the system Python, neither binding in `.venv` (checked
    2026-11-30); the candidates are libgpiod's Python binding (`gpiod`, with kernel timestamps on edges) and
    `Jetson.GPIO` (edges waited on with epoll in a Python thread, with no kernel timestamp).
  - **Acceptance criteria**: the fake backend records every write and edge, so the tests check the pin logic and the
    blink timing without hardware; on the robot, an LED blinks at the set rate (a `TESTING.md` row); no pin is left
    driven after an exception or Ctrl-C.
  - **Edge cases**: the header's pins are 3.3 V, and a 5 V signal into one can damage the board; header pin numbers,
    the chip's line offsets and the board's pin names are three different numberings; PWM on the header needs the
    pinmux configured (`jetson-io`); a pin another process already holds; a timing loop in Python jitters by
    milliseconds, so blinking uses timers or the PWM hardware.
  - **Techniques**: embedded Linux GPIO (the character device that replaced sysfs), pin multiplexing, current
    limits and resistors for LEDs, cleaning up hardware state safely.
  - **Out of scope**: addressable RGB strips (NeoPixels need their own timing or SPI; a follow-up if wanted).

- [~] **HC-SR04 simulation, driver and calibration before wiring** (picked 2026-11-30; six stacked PRs: 1 the
  physical model, 2 the GPIO interface and the device at the pin, 3 the driver, 4 `rl_navigation.stats`, 5 the
  calibration, 6 an opt-in `hc_sr04_physical()`)
  - **Progress (PR 1, 2026-11-30)**: `rl_navigation.sim.ultrasound` and `sim.echoes`, the physical model, NumPy
    only and used by nothing existing yet: the speed of sound (within 0.1 % of Cramer 1993 from 0 to 30 °C), ISO
    9613-1 absorption (1.32 dB/m at 40 kHz, 20 °C, 50 % RH), a piston 6 dB down two-way at 16.0°, specular echoes
    by the image method with `cast_rays` for occlusion, and threshold detection on the 8-cycle burst (whole cycles
    of λ/2 = 4.3 mm, at most 7, about 30 mm; an on-axis plane is lost beyond 4.34 m; a wall still answers out to
    about ±29° at 1 m, ±17° at 3 m and ±8° at 4 m, with the placeholders). 70 tests, 16 mutations killed
    (CHANGELOG.md, 2026-11-30).
  - **Progress (PR 2, 2026-11-30)**: `rl_navigation.hardware`: the GPIO interface (`hardware.gpio`; one clock
    domain, lines held until released or the chip closes, edges read in batches, `drain` and `overflowed`), the fake
    backend on a virtual clock (`hardware.fake_gpio`; bounded queues with overflow, exact, kernel or userspace
    timestamps) and the module at its pins (`hardware.hcsr04_device`; 10 µs trigger, busy while pinging, echo
    width 2r / c, 38 ms timeout or a clone stuck high, from a scripted range or `sim.echoes.ping` in an arena).
    `gpio` and `fake_gpio` import the standard library only. 71 tests, 30 mutations killed (CHANGELOG.md,
    2026-11-30).
  - **Progress (PR 3, 2026-11-30)**: `rl_navigation.hardware.range_finder`, the `RangeFinder` interface that code
    using ranges to navigate depends on (with the reading contract in `classify` and a scripted `FakeRangeFinder`), and
    `rl_navigation.hardware.hcsr04`, the driver for one sensor behind it: lines held until closed, the clock domain
    checked, stale edges drained, edges before the trigger and a fall before the rise ignored, deadlines judged by
    timestamp, a status and `max_range` for no echo, an echo past range, no response, a busy or stuck line and an
    overflow, temperature-corrected range with a calibration scale and offset, an optional median. On the fake it
    reads a scripted target within 1 mm from −10 to 40 °C. 92 tests, 47 mutations killed (CHANGELOG.md,
    2026-11-30).
  - **Progress (PR 4, 2026-11-30)**: `rl_navigation.stats` (standard library only): `chi2_quantile` and
    `wilson_interval` moved there with every importer updated and no second import path, values unchanged, plus a new
    `t_quantile` (Cornish–Fisher: at 0.975 within 0.74 % of the table from 3 degrees of freedom, at 0.995 3.3 % low
    at 3). `chi2_quantile`'s low-dof
    limit is stated and pinned (CHANGELOG.md, 2026-11-30).
  - **Progress (PR 5, 2026-11-30)**: `rl_navigation.hardware.calibration` and its command: from a log of pings at
    measured distances it fits dropout (Wilson), scale and offset (t) and noise (χ²) with 95 % intervals and the
    readings behind each, and suggests the driver's `scale` and `offset_m` and `hc_sr04()`'s `noise_std` and
    `dropout_prob`. Through the driver on the simulated module it recovers known parameters inside their intervals,
    which narrow as 1/√N. 37 tests, 26 mutations killed (CHANGELOG.md, 2026-11-30).
  - **Progress (figures, 2026-12-01)**: five figures of the model, the pins, the driver and the calibration in
    `docs/learn/navigation/sim-and-sensors.md`, made by `scripts/make_doc_media.py`'s new `sonar` kind from
    `scripts/sonar_figures.py`; each caption's claim is pinned by a test (CHANGELOG.md, 2026-12-01).
  - **Description**: a physical model of the HC-SR04, a pin-level simulation of the module, and the driver and the
    calibration finished and tested against it, so wiring a sensor is a GPIO backend, a level shifter and one
    calibration run. The model (`rl_navigation.sim.ultrasound`, `sim.echoes`; NumPy only): the speed of sound from
    temperature and humidity, ISO 9613-1 absorption at 40 kHz, a piston's directivity, specular echoes from planes,
    cylinders and concave corners and weak ones from convex edges (`cast_rays` for occlusion), and threshold
    detection on the 8-cycle burst, which delays weak echoes by whole cycles of λ/2 = 4.3 mm. In
    `rl_navigation.hardware`: a small GPIO interface (lines held until closed, edge events with timestamps in the
    clock's domain, draining and overflow), a fake backend on a virtual clock, the module at the pin (trigger, echo,
    timeout, a clone that sticks high), and the driver (trigger, edges, range with temperature correction, the
    simulator's `max_range` for every failure, an optional median). The calibration fits scale, offset, noise and
    dropout with intervals. `wilson_interval` and `chi2_quantile` move to `rl_navigation.stats` first. Optionally,
    `RangeSensor` gains an opt-in echo model (`hc_sr04_physical()`); `hc_sr04()` is unchanged.
  - **Acceptance criteria**: each model constant is cited or marked a placeholder in its docstring; the model's
    closed-form checks pass (speed of sound, the piston's null and −6 dB angle, an oblique wall's perpendicular
    range, silence past the specular angle); on the fake backend the driver reads a scripted target within 1 mm with
    exact timestamps from −10 to 40 °C, gives `max_range` with a status for no echo, an echo past range, a stuck
    line, an absent module and an overflow, drains stale edges and holds its lines until closed; the calibration
    recovers known parameters from simulated logs within its 95 % intervals, which narrow as 1/√N; nothing in
    `hardware` or the new `sim` modules loads Gymnasium or `rl_core`, `hardware.gpio` and `hardware.fake_gpio`
    import nothing from `rl_navigation`, and nothing below `hardware` imports it; no golden test, published number
    or `hc_sr04()` default changes.
  - **Edge cases**: the cycle bias is λ/2 a cycle, not λ; the datasheet's 340 m/s and µs/58 differ by 1.4 % (42 mm
    at 3 m); 1 °C is 5.5 mm at 3 m; an oblique smooth wall reads its perpendicular distance, nothing, or a corner
    beyond it; the detection angle narrows with range; clones that never end a missing echo; stale edges from the
    last ping and a full edge queue; a backend without kernel timestamps jitters by up to milliseconds (172 mm a
    millisecond).
  - **Techniques**: airborne ultrasonic ranging (speed of sound, absorption, directivity, specular reflection),
    threshold detection, testing a driver against a simulated device, GPIO edge timestamps, calibration with
    confidence intervals.
  - **Out of scope, follow-ups**: several sonars fired in turn (order, gap, the scan's timing), crosstalk, ghost echoes
    and bistatic paths; fitting the model's placeholders (R0, amplitude jitter, piston radius, Q) from logs at known
    angles; a repeated-calibration coverage test; the libgpiod backend and any new dependency (the GPIO item); rerunning
    any gate under the physical mode (a later experiment PR); a sonar measurement model in the filters and the mapper
    ("Sonar SLAM"); the floor's echo and obstacle height (the simulator is 2D); the lidar.

- [ ] **Sonar sensor library (HC-SR04)**
  - **Description**: the on-hardware half of the HC-SR04 work; the model, the driver, the fake backend and the
    calibration are built and tested in simulation first ("HC-SR04 simulation, driver and calibration before
    wiring", above). Here: a libgpiod backend for the GPIO interface (with the GPIO item), the wiring with a level
    shifter or divider on the 5 V echo line, and one calibration run at measured distances that replaces the
    placeholders in `rl_navigation.sim.sensors.hc_sr04` and in the physical model. Later, the readings feed the
    existing estimation, mapping and SLAM code in place of the simulated `RangeSensor` (in "Hardware and ROS 2").
  - **Acceptance criteria**: on the robot, readings at measured distances from 0.1 to 3 m are within the datasheet's
    accuracy, and the fitted noise and dropout are reported with the number of readings behind them.
  - **Edge cases**: the echo pin is 5 V and needs a level shifter or divider for the 3.3 V header; Linux scheduling
    jitter of tens of microseconds is several millimetres of range, so timing uses kernel edge timestamps, not a
    Python busy loop; several sonars fired together hear each other's echoes, so they fire in turn with a gap;
    soft or angled surfaces give no echo; the simulator models five sonars, and a robot may carry fewer.
  - **Techniques**: sensor drivers and timing, calibration against ground truth, fitting a noise model, the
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
  - **Techniques**: PWM motor control, H-bridges, differential-drive kinematics, odometry, watchdogs and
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
  - **Techniques**: audio capture, on-device speech models, intent parsing, human-robot interaction, keeping a
    safety path independent of a model.
  - **Needs**: a USB microphone, and the maintainer's choice of speech model (a new dependency).
  - **Out of scope**: speaking back; sounds through a speaker would be a small follow-up.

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
