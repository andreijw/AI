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
| Robot platform | "Robot Platform" (proposed): the runtime between the virtual robot and a real one, audio out (done; CHANGELOG.md, 2026-12-25), maps across sessions, step times on the Orin |
| Isaac ROS on the robot | Phase 8 "Hardware and ROS 2" (Isaac ROS 4.6 supports Jetson Orin on JetPack 7.2; Isaac ROS documentation, read 2026-11-09) |
| Autonomous navigation | Phase 8 "Navigation without ground truth" (done; CHANGELOG.md, 2026-12-03), then "Frontier exploration" (done; CHANGELOG.md, 2026-12-09) with its follow-ups, and the "Behaviour layer" (done; CHANGELOG.md, 2026-12-24); "Loop closure and SLAM follow-ups" and "Planning follow-ups" (planning and control: CHANGELOG.md, 2026-11-19) |
| Camera perception | Phase 8 "Camera perception" (in progress): following a simulated person first (CHANGELOG.md, 2026-12-25), then fiducial markers, person tracking on the GPU and a camera on the robot |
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

- [~] **Profile and speed up the code, the tests and CI** (added 2026-12-31 at the maintainer's request; plan
  approved 2027-01-01)
  - **Progress**: the profile report and the plan are done and approved (2027-01-01). The maintainer's decisions:
    `pytest-xdist` yes (a new dev dependency, last, after an audit of the forking and wall-clock tests);
    `test_import_footprint` in one subprocess, yes; `--durations=25` in CI's Unit Tests, yes; the checkpoint generators'
    target and the voice-task map stay as they are (both would change what a test checks). Targets: CI's Unit Tests job
    at least 20 s faster from the fixture work, at least 40 s with the import-footprint change, and a median of at most
    260 s with `pytest-xdist`; the local suite 7 %, 15 % and 45 % below a quiet develop run; `SLAM-5` median at most 23
    ms on the Jetson once both SLAM changes are in, p99 not above 32.9 ms. Done: the run queue's cancel flake, the
    faster test fixtures (5.8 % off the local suite), `pytest-xdist` with `--durations=25` in CI (CI's Unit Tests job at
    a median of 254 s over five runs; a Linux fork check is pending) bucketed ray traversal in SLAM's mapping, 5 % off
    the SLAM update's median and 18 % off its p99 on the Windows PC, and the incremental distance field for scan
    matching, 12 to 22 % off the median (CHANGELOG.md, 2027-01-01). Left: the Jetson's `SLAM-5`, `FMAP-2` and one-core
    `EXPL-2` step-time runs, which close the item. Dropped: one world pass shared by the frozen-map filters, built and
    measured on 2027-01-01. Simulating the world is 0.13 s of a 17 to 30 s `frozen_map_trial` (the four filters take the
    rest), so it saved nothing; the patch is kept in `~/rl-experiments/frozen-shared/` on the development PC.
  - **Description**: nothing has been profiled. The test suite takes 8 to 10 minutes on the Windows PC (10227 passed
    in 524 s on 2026-12-31; 616 s for develop `c1f9c45` with three tuning runs beside
    it), and CI's Unit Tests job takes 6.5 to 9.7 minutes, the long pole of the four jobs (Checks 1.1 to 1.8, Packages
    1.3 to 2.0, Virtual Robot 2.5 to 4.2; five runs of 2026-12-25 to 2026-12-31). In that 616 s run the slowest 60
    tests took 266 s, half of it in virtual-robot episodes (`test_runtime_sim` 19.6 s, `test_frozen_map_evaluation`
    18.6 s, the `test_make_doc_media` figures and the `test_virtual_explore_again`, `_voice_tasks` and `_person`
    tests at 4 to 8 s each), several replaying a whole exploration to check one line; the other 10,600 tests took
    the rest. On the robot, the hot paths (the SLAM step, MCL on a frozen map, the planner's inflation and A*) are
    gated by their step time on the Jetson (`SLAM-5`, `FMAP-2`, `EXPL-2`'s step time) but were never profiled for
    where the time goes.
  - **Approach, to be planned**:
    - profile first: `cProfile` and `pytest --durations` (no new dependency) for the suite, the CI jobs' own
      step timings, and the robot's step on this PC and on one Jetson core;
    - then the cheapest wins, each measured: episodes shared between tests by module- or session-scoped fixtures;
      vectorised NumPy where the profile shows a Python loop in a hot path.
    - The maintainer decides the rest: `pytest-xdist` for local and CI runs (a new dependency, which the fork
      ordering in `tests/conftest.py` must allow), and CI changes such as caching or splitting the Unit Tests job
      (`.github/`).
  - **Acceptance criteria**:
    - A profile report comes first: where the suite's, CI's and the robot step's time goes.
    - Then the suite's wall time and CI's Unit Tests time fall by a target the maintainer sets from that report,
      with no test dropped and coverage not falling.
    - The robot's step time (p99, one Jetson core) falls or holds.
    - No figure changes: the golden tests, and the benchmark and exploration figures, are bit for bit the same, or a
      change is measured and explained.
  - **Edge cases**:
    - `tests/conftest.py` orders the tests that start native threads (ONNX, SDL, a MuJoCo GL context) last, because a
      fork after one may deadlock; a parallel runner must keep that.
    - Windows and Linux differ (no fork on Windows), and the Jetson has one core for the robot.
  - **Out of scope**: changing what a test checks; hyperparameters and configs; the walls item's own step-time gate.

- [ ] **A live microphone for the virtual robot, on Windows too** (added 2026-12-31 at the maintainer's request; not
  yet planned)
  - **Description**: the virtual robot hears voice only from a script (`--voice <file>`, through its virtual
    microphone; docs/usage.md, Voice on the virtual robot's command line). The live path, `rl_hardware.audio`'s
    `arecord` microphone with Vosk, runs only on Linux (ALSA), so on the Windows PC nobody can speak to the virtual
    robot. The maintainer wants to: `VR-12`'s commands said into the PC's microphone instead of a script.
  - **Approach, to be planned**: a microphone backend behind the existing `Microphone` seam that records on Windows,
    and on macOS and Linux too (PortAudio through `sounddevice` is the likely one: a new dependency, the maintainer's);
    Vosk on Windows (wheels and a model through `RL_VOSK_MODEL`, to be checked); an option on
    `python -m rl_hardware.virtual` that listens live, with the device chosen as the ALSA names are today.
  - **Acceptance criteria**: on the Windows PC, "robot forward" said into the microphone drives the virtual robot,
    and "stop" halts it, through the same listener, arbiter and echo gate as a script (the virtual `FakeSpeaker`'s
    sounds are still ignored); the backend is tested through the seam with a fake device, and CI installs neither
    the backend nor Vosk (their tests skip there, as `needs_vosk` does); a new `TESTING.md` row, run by the
    maintainer with their voice.
  - **Edge cases**: no microphone, or a busy one, refuses to start with the device's message; a sample rate other
    than 16 kHz is resampled (`rl_hardware.audio.resample`); the keys still take the drive from voice.
  - **Out of scope**: new phrases or a wake word; the real robot's microphone, which `arecord` already serves.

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
    `LostDetector` halts the robot until it is told where it stands (`SlamNavigator.reanchor`, which the virtual
    robot's Reset does at the start pose; CHANGELOG.md, 2026-12-24). A recovery of its own (stop, turn and match
    against the map built so far, or MCL on
    the SLAM grid with the frozen-map tooling; `MapNavigator`, the localize mode on a saved map, builds the same
    pieces; CHANGELOG.md, 2026-12-23), judged on layouts where SLAM is made to lose track: no judged episode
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

- [~] **The map draws walls a cell too thick** (added 2026-12-25; from "The explorer leaves small pockets never seen",
  CHANGELOG.md, 2026-12-25; picked 2026-12-31; in progress: PR 1 of 3, scoring on the 5 cm grid, #408, and PR 2 of 3,
  the planner's 5 cm view of a finer grid, #409, merged; PR 3 of 3, SLAM's map at 2.5 cm, built and tuned; all three
  CHANGELOG.md, 2026-12-31)
  - **Progress**: SLAM's map is the 2.5 cm grid (`ScanMatchSettings` `resolution=0.025`, `match_subdivision=1`),
    planned on at 5 cm and scored on the 5 cm grid by area. On tuning only (CHANGELOG.md, 2026-12-31) `E-slam` reaches
    0.99 on 191 of 200 layouts against 176 and `seen_not_free` halves, the virtual robot's tuning rooms reach it in 47
    of 48 against 44, and `FMAP-1`'s RMSE falls on the 7 m rows; on the 10 m rows its excess over the true pose rises
    (+2.5 to +2.8 mm at 360 beams, +3.7 to +6.2 mm and a NEES ratio of 2.08 to 2.57 at 64 beams), inside the
    registered bounds (+11.4 mm and 3.68). The least clearance on `E-slam` falls from 0.164 to 0.123 m and `E-edge`
    drops cases 6 and 7 below 0.99. The step is slower on a contended Windows machine: mean 9.79 to 10.89 ms on
    `E-slam` (pooled 10-step p99 23.1 to 31.3 ms, worst step 156 to 361 ms), 4.12 to 7.32 ms on `E-truepose` and
    26.9 to 31.7 ms on `E-big`, since the planner's 5 cm view costs more than mapping one grid saves. The judged runs
    of 2027-01-01, with the gates the maintainer registered that day (TESTING.md `EXPL-2`, `VR-6`, `FMAP-1`;
    `docs/benchmarks/exploration_results.md` and `virtual_exploration_results.md`): `EXPL-2` passes 10 of 12 on
    layouts 86000 to 86499 (486 layouts at coverage 0.99 against develop's 454, `seen_not_free` 0.0023 against
    0.0049), failing the time ratio as written down and the distance ratio, 1.5025 against 1.461, which was not
    expected (develop 1.4214 on the same layouts); `VR-6` passes 4 of 4 (coverage in 95 of 100, at the bound);
    `FMAP-1` passes every row but `big64`'s ratio gate, as written down. Left:
    - on the Jetson: the paired step-time gate under `taskset` on one core (registered 2027-01-01: p99 at most 1.05
      times develop's, worst step at most develop's plus 10 ms), `FMAP-2`, `SLAM-5`, `PLAN-1b`, and for ROS
      the published map's size (four times the cells) and its republish rate (`map_version`);
    - a follow-up for step time (the maintainer, 2027-01-01): refresh only the blocks of the planner's view whose
      fine cells changed, in place of `block_view` and `subcell_gaps` over the whole window (about 0.86 ms a step on
      Windows);
    - the virtual robot's "no path reaches from the start" refusal of `--place` lost its example room (seed 10020 now
      saves, and so does every tuning room 10000 to 10047 with `dock=here`): `VR-10` needs a fixed unreachable place,
      and the command line a test of the refusal.
  - **Description**: the occupancy grid marks every cell a lidar return falls in as wholly occupied, and the planner
    inflates from the cell's square, so on the 5 cm grid a wall reads up to a cell thicker on each side than it is. Two
    misses come from it. Necks with 0.126 to 0.175 m of true clearance at their centre close in the map's configuration
    space, and the explorer leaves the pockets behind them unseen (965 of the 1755 uncovered cells on `E-truepose`'s 9
    misses on layouts 12000 to 12099), as do passages 0.35 to 0.45 m wide (tuning layouts 12025 and 12057 at coverage
    0.91 to 0.95 before the last resort squeezed through some of them; the maintainer, 2026-12-09; CHANGELOG.md,
    2026-12-13). Free cells next to walls end mapped occupied: 90 % of the uncovered cells on the virtual robot's tuning
    rooms 10000 to 10047, and on 4 of `E-slam`'s 100 tuning layouts over 1 % of the region (84 to 181 cells, against 17
    to 45 on the true pose), which caps it at 96 of 100 at coverage 0.99. The necks are the quantisation alone; the
    mapped-occupied misses are the quantisation plus SLAM's pose error, which draws a wall where several scans
    disagree. Chosen: the finer mapping grid (2.5 cm, the scan matcher's grid), weighed against memory and step time
    on one Jetson core; wall positions kept below the cell (a sub-cell offset or an end-point count per cell) were not
    built, and the grazing-ray mapping fix (the "Frontier exploration follow-ups") would also sharpen walls. The
    reports' `seen_not_free` column measures the second miss directly (CHANGELOG.md, 2026-12-25).
  - **Acceptance criteria**: on tuning first (layouts 12000 to 12199, rooms 10000 to 10047), `seen_not_free` falls on
    `E-slam` and on the virtual robot and more layouts reach 0.99 on `E-truepose` and `E-slam`, with no collision, lost
    run or timeout added; then judged on seeds never read, with gates registered before the run: `FMAP-1`, `EXPL-2`'s
    gates and `VR-6`'s, with `VR-6` rerun on the robot runtime. This item takes over `VR-6`'s coverage miss (94 of 100
    against 95 on rooms 91000 to 91099; CHANGELOG.md, 2026-12-17), which is wall blur on the tuning rooms, not pockets;
    the judged rooms were not diagnosed (CHANGELOG.md, 2026-12-25). Rooms 90000 to 90099, 91000 to 91099 and 92000 to
    92099 and layouts 83000 to 83499, 85000 to 85499 and 86000 to 86499 are not run again. Step time stays within
    today's one-core figures plus a margin the maintainer sets.
  - **Edge cases**: a gap narrower than the robot stays closed (`E-edge`'s 0.15 m gap); the true-pose rows show the
    quantisation alone, the SLAM rows add pose error on top; virtual room 10008 misses on 66 cells never seen and 91
    mapped occupied, and seeing all 66 still leaves 0.989 (on the 5 cm map; it is the one tuning room still below 0.99
    on the 2.5 cm map). Settled: the region and every map figure are on one 5 cm grid whatever the map's resolution
    (PR 1), and saved maps (`SavedMap`, format 1) already carry the resolution.
  - **Out of scope**: how coverage is measured; the frontier explorer's rules (radius-only pockets stay a known limit
    unless the map opens their necks); reducing SLAM's pose error, though its share of the thick walls is measured
    here (the true-pose rows against the SLAM rows); the explorer's tour time (the next item).

- [ ] **The explorer's tour is about 1.5 times the true map's** (added 2026-12-25; from "The explorer leaves small
  pockets never seen", CHANGELOG.md, 2026-12-25; proposed, not picked)
  - **Description**: `EXPL-2`'s time-ratio gate is missed (1.4847 on layouts 83000 to 83499 and 1.4906 on 85000 to
    85499, against 1.472; CHANGELOG.md, 2026-12-19 and 2026-12-21), and pockets do not cause it. On tuning layouts
    12000 to 12099, steps spent on targets that opened fewer than 5 region cells are 31 % on `E-truepose` against
    6.5 % on `E-oracle`; that is attribution by summed steps, not removable time (CHANGELOG.md, 2026-12-25). Two
    hypotheses from the judged run of 2026-12-09: choosing on a map still being built, or `E-oracle` ordering its
    targets with the whole arena known; `E-truepose` is over the time bound too (1.486 on layouts 81000 to 81499,
    CHANGELOG.md, 2026-12-12). First define a pursuit (from choice to switch, arrival or blacklist) and measure what
    ends the futile ones, then design. SLAM's 2.5 cm map lengthens the tour a little more: on layouts 86000 to 86499
    `E-slam`'s median distance ratio to `E-oracle` went from develop's 1.4214 to 1.5025, past the 1.461 bound, with
    its per-layout distance ratio to develop's at a median of 1.012 (longer on 279 of 500), as much on the layouts
    whose coverage rose as on the others (TESTING.md `EXPL-2`).
  - **Acceptance criteria**: any change to the frontier code also changes `E-oracle`, which runs the same code, so
    `E-oracle` is rerun with each variant; judged on layouts 87000 to 87499 (reserved, never read) by paired effect
    sizes (the median paired time ratio with an interval) and non-inferiority on coverage, not by a count of layouts.
  - **Out of scope**: the map's wall thickness (the item above).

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
    2026-12-17), since the gate adds no work per step; no run has changed the grid alone, so time that first. Since
    2026-12-31 the 2.5 cm grid is the map itself (k = 1), which maps one grid instead of two but plans on a 5 cm view
    of it; S4 has not been timed on it (the Jetson checks of "The map draws walls a cell too thick"). Find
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
  - **Walls a cell thick close narrow passages** (the maintainer, 2026-12-09): moved into "The map draws walls a cell
    too thick" (2026-12-25), with its tuning layouts 12025 and 12057; the judged gates keep the current region, and the
    reports now give the cells behind such passages as `never_seen` (CHANGELOG.md, 2026-12-25).
  - **Rooms and doors**: a seeded rooms-and-doors layout generator, so doors and corridors are judged on fresh layouts
    rather than the hand-built `E-edge` arenas (the maintainer's decision, 2026-12-08).
  - **Ratio gates from a widely spread tuning sample** (the judged run, 2026-12-09): `E-slam`'s distance and time ratios
    to `E-oracle` failed at 1.493 and 1.533 against bounds of 1.461 and 1.472; `E-truepose` was at 1.458 and 1.506, and
    `E-slam` at 1.008 against it (CHANGELOG.md, 2026-12-09; the 47caffb report in the history of
    `docs/benchmarks/exploration_results.md`). The tuning median's own 95 % bootstrap
    interval, 1.309 to 1.491, held the bound: `FMAP-1`'s rule resamples the tuning layouts, so it covers a judged run's
    spread around the tuning median but not that median's error. Set the next ratio gate from a two-sample bound (or
    more tuning layouts). The rerun after the ghost fix (2026-12-12, layouts 81000 to 81499) passed both at 1.429 and
    1.471, but `E-truepose` was at 1.433 and 1.486, over the time bound; why the tour is about 1.5 times the true
    map's is now its own item, "The explorer's tour is about 1.5 times the true map's".
  - **The last resort's leftovers** (CHANGELOG.md, 2026-12-13): `E-big` still stops early on layout 12158 (coverage
    0.897; the last resort runs and finds nothing to try; not investigated). The area rule counts unknown space inside
    solid obstacles, so 4 of 500 runs drive to a gap that shows nothing new, which takes `E-slam`'s time ratio on
    layouts 81000 to 81499 to 1.478, over the 1.472 bound: tell an obstacle's inside from a room, and choose the rule on
    layouts not read yet. A judged run on fresh layouts (82000 to 82499) is the maintainer's decision.
  - **An exploration policy learned with RL**, compared against this explorer as the baseline.

- [~] **Camera perception** (approved 2026-12-25; PR 1 of 4)
  - **Progress**: PR 1, following a simulated person (`feature/camera-perception`; CHANGELOG.md, 2026-12-25): the
    `Detection` data type and `DetectionReader`, `Sensors.detections` and `HardwareBundle.detectors`, a target tracker
    in the odometry frame with latency compensation, the follow controller, `FollowingStep` and `FollowTask`, and on
    the virtual robot a walking person seen by a simulated camera (`--follow --person X,Y`; `TESTING.md` `VR-18`). No
    new dependency. Next: PR 2, AprilTag markers through `opencv-python-headless` as an optional extra; PR 3, a person
    detector (YOLOX-Tiny through onnxruntime; Ultralytics' AGPL models avoided); PR 4, a USB camera on the robot. Each
    needs the maintainer's decisions when it starts.
  - **PR 1, the maintainer's decisions (2026-12-25)**: a target lost, never seen, or a camera stopped stops the robot
    and the task list goes on (`goes_on`); follow distance 1 m, never nearer than 0.6 m and never reversing, top speed
    0.3 m/s, lost after 3 s without a sighting, one follow at most 600 s. The robot trails a person walking at
    0.25 m/s by about 1.25 m, and loses anyone faster than 0.3 m/s.
  - **PR 1, acceptance criteria**: on the fixed seed the robot stays within [0.6, 1.85] m of the person on at least
    80 % of ticks after first sighting, with no contacts; the 20-seed counts are reported; the three endings ("no
    target seen", "target lost", "camera stopped") each end the task; a follow over SLAM leaves SLAM not lost.
  - **Next, from PR 1**: the simulated person now starts walking with the follow (`feature/follow-walk-start`;
    CHANGELOG.md, 2026-12-25), so `--explore --follow` finds a person whose route starts in view when the exploration
    ends. A person out of view when the follow starts is still never seen: the follow stands still while searching. The
    follow is to turn in place to search (the maintainer's decision, 2027-01-01), on the virtual robot first; its turn
    rate, how long it searches and what ends the search are proposed in that PR's plan.
  - **Follow-ups**: velocity feed-forward if the 0.25 m lag matters on the robot; no real-robot follow before the
    sonar proximity reflex ("Hardware and ROS 2", follow-ups).
  - **Description**: perception beyond range sensors with a camera on the robot: detect and track a person to follow
    (a pretrained detector on the GPU), and fiducial markers (AprilTag or ArUco) as known landmarks for docking and for
    relocalizing. The output is plain data (a bearing, a range, a pose) for the behaviour layer and the filters. A
    "follow a target" task for the task executive (`rl_hardware.runtime.executive`; CHANGELOG.md, 2026-12-24), on a
    simulated target first, was left for this item when the "Behaviour layer" closed.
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
    - A sonar proximity reflex (the command arbiter's `REFLEX` priority, `rl_hardware.runtime.arbiter`; CHANGELOG.md,
      2026-12-22) and a GPIO e-stop input that halts the drive as a stop command does. Left here when the "Behaviour
      layer" closed (CHANGELOG.md, 2026-12-24): the arbiter giving the drive back, after a reflex, to the source that
      held it before (today a source that lost the drive needs a new command to take it back, the maintainer's decision
      of 2026-12-23; nothing pre-empts a user source yet), and an e-stop holding the drive under a hold of its own,
      not a source's stop.
    - A bound on the runtime's `Inbox` (`rl_hardware.runtime.contract`) once events have priorities, so a flood of
      events cannot grow it without limit (left open by the "Behaviour layer", CHANGELOG.md, 2026-12-24).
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
      (`_PHRASES`, `COMMAND_WORDS`, and the task phrases `_TASK_PHRASES` and `TASK_WORDS`); it reaches the stop-word
      check in `voice.settings` (`_stop_words`), the recogniser's word list (`VoiceSettings.vocabulary`, from
      `grammar_words`, which `voice.vosk_recognizer` reads) and `voice.cli`.
    - A language-model intent source, a later source of the command arbiter as voice is, never on the stop path
      (moved from the "Behaviour layer", CHANGELOG.md, 2026-12-24).
    - An injected clock, so a live wall-clock microphone can drive a paced simulation (`VoiceListener` refuses a frame
      timed on another clock).
    - A cross-platform microphone behind `audio.microphone.Microphone` (sounddevice: a new dependency, the
      maintainer's decision), and the `voice` extra on Windows: vosk 0.3.45 has a `win_amd64` wheel but no macOS one
      (PyPI, 2026-12-21). The extra is Linux-only by the maintainer's decision of 2026-12-11; widening it reopens
      that decision, which stays theirs.
  - **Out of scope**: speaking back (done: Audio out, CHANGELOG.md, 2026-12-25); a robot's own phrases and intents,
    which it registers from its own repository.

### Robot Platform (added 2026-12-21)

What a robot built on the `rl-*` wheels needs between the drivers and its own code, so that the same robot code runs
on the virtual robot and on the real one. Proposed, not ordered: the maintainer orders and picks them. Shared by all of
them:

- **The split**: the general parts live here (interfaces, the runtime, the virtual robot's side, drivers, players);
  what makes a robot that robot lives in its own repository and builds on them: its model, pin map and calibration,
  the assembly of its real hardware, its routines, its phrases, sounds and place names, and the timing of its whole
  loop.
- **Related items elsewhere**: command arbitration and tasks (done; CHANGELOG.md, 2026-12-24), an extensible voice
  grammar ("Voice commands", follow-ups), and encoders, a lidar driver, an e-stop and a sonar reflex ("Hardware and ROS
  2", follow-ups for a real base).

- [ ] **Audio out follow-ups** (left open when "Audio out" closed, 2026-12-25; CHANGELOG.md, 2026-12-25; not picked)
  - **The real speaker on the robot**: run `TESTING.md` `AUD-1` (the maintainer, on the robot with a USB speaker).
    Nothing has played on a real speaker yet, and `aplay`'s flags and messages are written from its documentation
    and source; the run also measures `aplay`'s start latency and whether a clip on a USB speaker can overrun the
    player's 1 s hung deadline.
  - **`list_playback_devices()`**, to match the microphone's `list_capture_devices()`.
  - **A cut `aplay` that never ends** keeps the sound log open, so voice ignores everything but a stop; it is counted
    once, 1 s after the cut, and at 4 of them the speaker refuses to play. Whether to close the gate after a longer
    wait, trading the echo gate for commands, is open.
  - **Custom ALSA device names** (an `.asoundrc` alias): refused since the device allowlist (CHANGELOG.md,
    2026-12-25); an explicit opt-in is the maintainer's decision, if a robot needs one.
  - **A cross-platform speaker backend** (sounddevice, a new dependency): the maintainer's decision, not taken.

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
