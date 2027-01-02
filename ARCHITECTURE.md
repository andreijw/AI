# Architecture Documentation

## Overview

This document describes the decoupled architecture of the reinforcement learning framework, explaining its design
principles, module boundaries, continuous and discrete agent abstractions, challenge packages, and artifact scoping.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     benchmark.py & CLI (repository root)                    │
│                         (Multi-Agent Benchmarking)                          │
└─────────────────────────────────────┬───────────────────────────────────────┘
                                      │
                                      ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│       Challenge packages (rl-challenges, rl-navigation): entry points       │
│                                                                             │
│  rl_cartpole     CartPoleEnv     CartPoleChallenge     discrete; noise, DR  │
│  rl_pendulum     PendulumEnv     PendulumChallenge     continuous; noise, DR│
│  rl_acrobot      AcrobotEnv      AcrobotChallenge      discrete swing-up    │
│  rl_mountaincar  MountainCarEnv  MountainCarChallenge  discrete, exploration│
│                                  MountainCarContinuousChallenge  continuous │
│  rl_lunarlander  LunarLanderEnv  LunarLanderChallenge  discrete; Box2D      │
│                                  LunarLanderContinuousChallenge  continuous │
│  rl_bipedalwalker BipedalWalkerEnv BipedalWalkerChallenge continuous; Box2D │
│  rl_invertedpendulum InvertedPendulumEnv InvertedPendulumChallenge  MuJoCo  │
│                      InvertedDoublePendulumChallenge  continuous; MuJoCo    │
│  rl_hopper       HopperEnv       HopperChallenge       continuous; MuJoCo   │
│  rl_halfcheetah  HalfCheetahEnv  HalfCheetahChallenge  continuous; MuJoCo   │
│  rl_reacher      ReacherEnv      ReacherChallenge      continuous; MuJoCo   │
│  rl_taxi         TaxiEnv         TaxiChallenge         one-hot; action mask │
│                                                                             │
│  rl_navigation   NavigationEnv   NavigationChallenge   discrete; noise, DR  │
│                                  NavigationContinuousChallenge  continuous  │
│                  over gym_env.py (Gymnasium + sim/ only, no rl_core)        │
│                  over sim/ (NumPy only: no gymnasium, no rl_core)           │
│                                                                             │
│  Each holds a BaseEnvWrapper subclass, ENV_DEFAULTS + make_env_from_config, │
│  and a BenchmarkChallenge subclass with AGENT_CLASSES and CONFIG_MAP        │
└─────────────────────────────────────┬───────────────────────────────────────┘
                                      │
                                      ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│                    rl-core: packages/rl-core/src/rl_core/                   │
│                     (Algorithm-Agnostic Core Framework)                     │
│                                                                             │
│  agents/               training/                 utils/                     │
│  - BaseAgent           - Trainer (loop)          - config.py (YAML/JSON)    │
│  - Discrete Agents     - Checkpoint manager      - logger.py (JSONL)        │
│  - Continuous Agents                             - video.py (MP4 recording) │
│  - ReplayBuffer                                  - visualization.py [plot]  │
│                                                  - smoothing.py (averages)  │
│                                                                             │
│  challenges/                                                                │
│  - BenchmarkChallenge, CHALLENGES registry, discover_challenges()           │
│                                                                             │
│  environments/                                                              │
│  - BaseEnvWrapper (seeding, observation noise, episode statistics)          │
│  - observation.py (velocity masking and frame stacking, after the noise)    │
│  - checked_randomization, ParameterBounds (randomization ranges)            │
│  - JsonLineProcess (a simulator run as a child process)                     │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Distributions

The code ships as five distributions under `packages/`, each with its own `pyproject.toml`, version and `CHANGELOG.md`;
import names are the same as before the split (2026-11-11). Solid arrows are requirements, dotted ones the
`rl_core.challenges` entry points that `discover_challenges()` loads (and one import within a distribution). The scripts
at the repository root (`train.py`, `record.py`, `export.py`, `robustness.py`, `benchmark.py`) and `configs/` are in no
distribution: training runs from a checkout.

```mermaid
flowchart LR
    subgraph Core ["rl-core (packages/rl-core)"]
        RlCore["rl_core: agents, training, challenges registry, export"]
    end
    subgraph Nav ["rl-navigation (packages/rl-navigation)"]
        NavLib["rl_navigation.sim, estimation, mapping, slam, planning, autonomy, video (NumPy only at import)"]
        NavGym["rl_navigation.gym_env (extra gym)"]
        NavChallenge["rl_navigation.environments, benchmark (extra challenge)"]
    end
    subgraph Hardware ["rl-hardware (packages/rl-hardware)"]
        HwLib["rl_hardware: gpio, spi and their fakes, range_finder, HC-SR04 model, driver and calibration, motors, drive, its settings file and calibration, the MOTORplate backend, the microphone interface, an arecord microphone, a virtual microphone, WAV clips, a speaker interface with a fake, voice commands, Vosk speech recognition and the robot runtime (one step, two runners, a command arbiter)"]
        HwVirtual["rl_hardware.virtual: the virtual robot, its key scripts and MP4 recorder (extra virtual)"]
    end
    subgraph Ros ["rl-ros (packages/rl-ros)"]
        RosCore["rl_ros: messages, convert, navigator_core, sim_robot (the ROS nodes' logic, no ROS)"]
        RosNodes["rl_ros.nodes: navigator and sim_bridge nodes (rclpy and the message packages, from apt)"]
    end
    Bringup["ros2/rl_ros_bringup: ament package, entry points, sim.launch.py, configs"]
    subgraph Challenges ["rl-challenges (packages/rl-challenges)"]
        Classic["rl_cartpole, rl_pendulum, rl_acrobot, rl_mountaincar,<br/>rl_lunarlander, rl_bipedalwalker, rl_invertedpendulum, rl_hopper,<br/>rl_halfcheetah, rl_reacher, rl_taxi"]
    end
    Game["another project (a game)"]
    Scripts["train.py, record.py, export.py, robustness.py, benchmark.py"]

    NavLib --> NumPy["numpy"]
    HwLib --> NavLib
    RosCore --> NavLib
    RosNodes --> RosCore
    Bringup --> RosNodes
    HwVirtual --> HwLib
    HwVirtual --> MuJoCo["mujoco (extra virtual)"]
    NavGym --> NavLib
    NavGym --> Gymnasium["gymnasium"]
    NavChallenge -. imports .-> NavGym
    NavChallenge --> RlCore
    NavChallenge --> Gymnasium
    Classic --> RlCore
    Classic --> Gymnasium
    Game --> RlCore
    RlCore --> Gymnasium
    RlCore --> NumPy
    RlCore --> Other["pyyaml"]
    RlCore --> Matplotlib["matplotlib (extra plot)"]
    Scripts --> RlCore
    RlCore -. entry points .-> Classic
    RlCore -. entry points .-> NavChallenge
    RlCore -. entry points .-> Game
```

A robot imports `rl-navigation` alone and gets NumPy only; `rl-hardware` requires `rl-navigation` (never the reverse),
and adds the robot's parts; `rl-ros` requires `rl-navigation` too and holds the ROS 2 nodes' logic in plain Python
(rclpy and the message packages come from apt, never pip, and only its node modules, `rl_ros.nodes`, import them;
the ament package `ros2/rl_ros_bringup` installs their entry points, launch file and configs). A dependent pins
`rl-core` with `~=0.x.0` (`~=0.1.0` stops before 0.2): in 0.x a minor version may break, and `~=0.1` would admit it.
Releases and the order of tags are in [docs/releasing.md](docs/releasing.md).

---

## Design Principles

1. **Core Decoupling**: Algorithms and trainers in `rl_core` have zero coupling to specific Gymnasium environments.
2. **Challenge Isolation**: Challenge-specific environments, physics domain randomizations, and configs reside in
   independent packages (`rl_cartpole`, `rl_pendulum`, `rl_acrobot`, `rl_mountaincar`, `rl_lunarlander`,
   `rl_bipedalwalker`, `rl_invertedpendulum`, `rl_hopper`, `rl_halfcheetah`, `rl_reacher`, `rl_taxi`,
   `rl_navigation`).
   `rl_navigation` (Phase 8) is a library first, in layers, each importing only the ones below it, so a robot's or
   another project's code can stop at any layer (`tests/test_import_footprint.py`):
   - `rl_navigation.sim` (`geometry`: `Arena`, batched `cast_rays`, swept-disc `segment_hits`, `clearance`,
     `occupancy_grid`; `kinematics`; `sensors`: `RangeSensor` with its `mount_origins` and `ray_angles`, the one
     place a mount's position and its rays' directions are worked out, `hc_sr04`, `hc_sr04_physical` (an opt-in
     `echo_model` that reads `echoes.ping` instead of the cone), `lidar`, and `usable_readings`, the
     one rule for a reading that carries a range, which the estimators and the mapper share; `odometry`:
     `WheelOdometry`; `layouts`; `world`: `World`; `render`: the arena as an RGB array, `RangeSensor.beams` drawn over
     it, and overlay painters for points, paths and pose markers; `ultrasound`: the speed of sound, ISO 9613-1
     absorption, a piston's directivity, `TransducerModel` and `HC_SR04_MODEL`, and threshold `detection` of a burst;
     `echoes`: a pulse-echo sensor's specular echoes in an `Arena`, found from its surfaces with `cast_rays` for
     occlusion, and `ping`, one reading with its whole-cycle bias; used by a `RangeSensor` only when given an
     `echo_model`, never by the environments)
     imports only NumPy and the standard library, never Gymnasium or `rl_core`.
   - `rl_navigation.estimation` is the robot's own code beside the Gymnasium layer, not under it: pose estimation on a
     known map (`ekf`: `EkfLocalizer`, and `predict_pose`, the one-reading predict (`PosePrediction`: pose, Jacobian
     `F`, noise) that `EkfSlam` shares; `kalman`: `kalman_update` in Joseph form; `mcl`: `MclLocalizer`, augmented Monte
     Carlo localization with its pure resampling and likelihood functions; `evaluation`: seeded trials with either
     filter, optionally with a kidnapping, against the simulator's true pose, and the `FactoryContext` (`range_map`,
     `odometry`, `start`, `covariance`, `rng`, `robot_radius`) that every filter factory is called with, as
     `factory(context)`; `runs`: `record_run`, the seeded wander with no filter in the loop whose scans and true poses
     the mapping and SLAM desk tools read, a desk tool the package's `__init__` does not import; `averages`: the
     NaN-on-empty mean and median of the evaluation tools, the sign and McNemar tests and the sliding means of step
     times; `comparison`: the EKF and MCL on the same seeds as a Markdown
     report and a command line, a desk-tool package (`instrumentation`, `records`, `metrics`, `runner`, `report`, `cli`,
     re-exported by its `__init__`) that the package's `__init__` does not import;
     `recording`: snapshots of both filters on one seeded trial and the frames painted from them, another desk tool the
     package does not import; the `rl_navigation.localization_video` command, outside the package, writes them to an
     MP4 through `rl_navigation.video`). It imports NumPy and `rl_navigation.sim` only, never `gym_env`,
     the framework's layer, Gymnasium or `rl_core`, and no environment, wrapper or benchmark challenge calls it
     (the maintainer's decision, 2026-11-06).
     Its seam to the map is the `RangeMap` protocol in `maps` (`min_range`, `max_range`, `noise_std`,
     `expected_ranges` from `(P, 3)` poses to `(P, N)` ranges, `inf` where a beam meets nothing, and `free`, which the
     EKF asks of a blind scan's estimate); the particle filter asks for `ParticleMap`, which casts no ray: a
     `ParticleSpace` (`bounds`, a strict `free` for drawing particles anywhere, a `passable` for moving them and
     drawing a start around a given pose) and a
     `BeamMeasurement` (the sensor's limits and noise, `num_readings`, and `beam_residuals` from `(P, 3)` poses to
     `(P, M)` residuals in metres, which the filter turns into likelihoods).
     `SensorMap` implements both with the simulator's ray casts on a known `Arena`; a map the robot built plugs in the
     same way (`mapping.likelihood_field.FrozenGridMap`; CHANGELOG.md, 2026-12-03), so the filters never name the map's
     type. The encoders are a simulator object,
     `WheelOdometry`, which the filter also uses as its motion model; it draws from its own generator, so adding it
     changed no seeded trajectory of the environment (`tests/test_env_golden.py`).
   - `rl_navigation.mapping` is a peer of `estimation`, not a layer over it: a log-odds occupancy grid built from range
     scans at known poses (`beams`: the exact, vectorised traversal of the cells a ray crosses and the inverse sensor
     model's choice of free and occupied cells; `grid`: `OccupancyGrid` and its `LogOddsModel` presets for the lidar and
     the HC-SR04; `fields`: `distance_field` and `DistanceField`, the distance from each cell centre to the nearest
     occupied one, sampled bilinearly with its gradient, which the scan matcher minimises, or its value alone, and
     patched around changed cells (`DistanceField.updated`); `likelihood_field`: `FrozenGridMap`, a snapshot of a grid
     that MCL localizes on, a `ParticleMap` by structure whose residual is the field at each beam's end point, with a
     strict `free` and a lenient `passable`; `saved_map`:
     `SavedMap`, a frozen grid with its planning box, named places and a JSON `meta`, saved to a `.npz` of format
     version 1 and loaded in a later session, every other file refused as a `MapFileError` without unpickling or
     inflating a member past its cap: only stored or deflated members are opened, and each member's size and
     `.npy` header are checked before its data is read; and `place_problem`, why a robot of a given footprint
     cannot be sent to a place on a map: `"off_map"`, `"unobserved"`, `"occupied"` or `"too_close"`). Its core imports
     NumPy and `rl_navigation.sim` only, so it runs on the robot without the estimators. `beams` also holds
     `scan_endpoints`, a lidar scan's usable end points, which the scan matcher and the likelihood field share.
     `evaluation`, seeded runs on `run_trial`'s trajectory (recorded by `estimation.runs.record_run`, which it
     re-exports) scored against the arena rasterised with `occupancy_grid`, is a desk tool the package's `__init__` does
     not import, and the only module of `mapping` that imports `estimation`;
     neither `estimation` nor the challenge imports `mapping`. The grid is not a `RangeMap`: a ray-cast one for the EKF
     was probed and dropped (CHANGELOG.md, 2026-11-29); MCL localizes on a frozen grid through `FrozenGridMap`, a
     likelihood-field measurement instead of ray casting (CHANGELOG.md, 2026-12-01 and 2026-12-03).
   - `rl_navigation.slam` is a layer above `estimation`: simultaneous localization and mapping. `features` cuts a
     lidar scan into segments (bridging up to 3° of dropped beams) and fits circles to them (an algebraic start, a
     geometric Gauss-Newton fit weighted by each beam's incidence, a residual test, a two-line test against box
     corners and checks that a result is sound);
     `ekf_slam` (`EkfSlam`) estimates the pose and a map of those circles in one Gaussian: Thrun's EKF-SLAM (Tables 10.1
     and 10.2, with the provisional list) with first-estimate Jacobians (FEJ, Huang et al. 2008), one batch Joseph
     update per scan, a 15 mm model-error floor per feature, EKF2's second-order term with the unobservable frame taken
     out (`second_order_covariance`, so that one update after a long unseen stretch does not collapse the heading), and
     guards so that it never raises on a scan's content. `scan_matching` matches a lidar scan against the log-odds grid
     (a 2.5 cm map by default; `match_subdivision` keeps a finer matching grid beside it; `match_points`: Gauss-Newton
     on the grid's distance field with the odometry prediction as a prior, as Hector SLAM does; a truncated quadratic
     over the beams in the grid, steps halved while the cost rises, and checks on inliers,
     residual RMS and a chi-square gate before a match is accepted) and `ScanMatchingSlam` keeps one pose and the grid
     by it: predict with `predict_pose`, match, map the scan at the matched pose when the match is accepted (no loop
     closure, no map uncertainty). `EkfSlam` and `ScanMatchingSlam` keep the `Localizer` protocol, so `run_trial` drives
     them like the localizers. Its core imports NumPy, `rl_navigation.sim`, `rl_navigation.stats` (`chi2_quantile`), the
     `estimation` core (`kalman_update`, `symmetrized`, `predict_pose`, the pose checks) and the `mapping` core
     (`OccupancyGrid`, `DistanceField`), never `estimation`'s or `mapping`'s desk tools
     (`tests/test_import_footprint.py`). `frames` (`BOUNDS_MARGIN`, `arena_bounds`, `arena_frame`) is the core's
     grid frame: the arena grown by 1 m, shared by the robot-side loop and the desk tools. `feature_evaluation`,
     `evaluation` (`slam_trial`, `SlamFactory`, the oracle, the aligned scoring) and `scan_evaluation` (`SCAN-1`,
     `SLAM-4` and `SLAM-5`: `scan1_trials`, `scan_slam_trial`, `ScanSlamFactory`, the frozen rows) and
     `frozen_map_evaluation` (`FMAP-1` and `FMAP-2`: MCL on the frozen map of a `SLAM-4` map pass, scored on a second
     pass, `run_trial`'s `trajectory_seed`, in the map's `MapFrame`) are desk tools the package's `__init__` does not
     import;
     they take their scans and true poses from `estimation.runs.record_run`, and `scan_evaluation` scores maps with
     `mapping.evaluation` (`map_from_poses`, `score_map`). Nothing below it (`estimation`, `mapping`, the Gymnasium
     layer, the challenge) imports it. **Move triggers:** when a third package needs `predict_pose` and `kalman_update`,
     they move to a shared module (`sim` for the motion model). Done: `chi2_quantile` and `wilson_interval` moved to
     `rl_navigation.stats`, with a new `t_quantile`, ahead of the sensor calibration, their next user (CHANGELOG.md,
     2026-11-30); `record_run` moved to `estimation.runs` when `slam` became its second user, and the filter factories
     take one `FactoryContext` instead of six keywords when `SlamFactory` became the fourth (CHANGELOG.md, 2026-11-20).
   - `rl_navigation.planning` plans and follows on a map: `grid` (the configuration space), `astar`, `smoothing`,
     `follower` (`PurePursuit` and the environment's action mappings), `navigator` (`Navigator`, which replans on a
     margin ladder, and its maps: `TrueMap`, the arena as an oracle; `OccupancyMap`, a view of a log-odds grid another
     object writes, optionally cropped to the arena's box, whose edges are then the walls, planned on coarser cells
     than the grid's when given a `planning_resolution` (a 5 cm view of a 2.5 cm grid, inflated from the fine cells),
     and with
     `unknown_blocked` blocking the cells no scan reached, for a frozen map that will not grow; and `OnlineMap`, an
     `OccupancyMap` that its own `update` writes from the robot's scans) and `frontiers`. `Navigator.invalidate` makes
     the next command plan again. `frontiers.find_frontiers`, for exploration, finds where the seen free space of an
     `OccupancyMap`'s window meets the unknown and which of those frontiers the robot can reach, on the navigator's
     grid at its smallest inflation (`grid.base_inflation`) and from its escape bubble (`grid.escape_bubble`).
     `explorer.FrontierExplorer` chooses the frontier a navigator drives to: once a step, before the navigator's
     command, it runs cheap checks on its target (closed, arrived, `"no_path"` for a rescan turn, out of budget) and at
     most one `find_frontiers` evaluation, keeps the continuing cluster unless another scores more than 1.25 times as
     much, blacklists targets that never close, run out of budget or have no path for a whole rescan turn, and places
     whose target vanishes from the search while still open `vanish_limit` times (a ghost against a surface), and sets
     the goal with `Navigator.retarget` (a `Navigator` may have no goal, and then commands zero). It stops for good as
     `"complete"`, `"timeout"` or `"lost"`. Before `"complete"` it tries a last resort once
     (`ExplorerParams.last_resort_area`, None for off): bans for not closing after arrival are forgiven, and a second
     search at the robot's radius alone finds gaps the map draws a cell too narrow, tried when enough unknown space lies
     behind them; from then on its goals carry `squeeze=True`, which adds that radius as the ladder's last level; once
     on it, no wider level plans through its escape bubble. The area rule is the explorer's, the extra level the
     navigator's, so each stays usable without the other. The package imports NumPy, `rl_navigation.sim` and the
     `mapping` core, never the estimators, SLAM, the Gymnasium layer or the planning comparison
     (`rl_navigation.planning_comparison`, the desk harness that imports it) or the exploration comparison
     (`rl_navigation.exploration_comparison`).
   - `rl_navigation.autonomy` is the loop above both: `SlamNavigator` takes one encoder reading and one lidar scan per
     step, runs the scan-matching front end, and plans and follows with a `Navigator` on an `OccupancyMap` of the front
     end's grid cropped to the arena, steering from SLAM's estimate. It commands zero until a scan is mapped, halts
     when `LostDetector` sees `lost_after` updates in a row without an accepted match, until `reanchor` tells it where
     the robot stands (the front end's `reanchor`: the map kept, a fresh lost count; with an opt-in
     `goal_radius` it latches `reached` and commands zero until a new goal is given; `SlamExplorer` refuses one),
     and replans when the estimate moves farther from the last one (after steps perceived while halted, from the one
     it last commanded from) than the follower's projection window, `lookahead + v_max dt`. The replan and the arrival
     latch, with the `Navigator` itself, are `GoalDrive`
     (`autonomy.driving`), the command half of a loop on its own estimate, whatever made the estimate, with
     `go_to(goal, problem, goal_radius=)` (no goal when the loop's place check, `place_problem_on`, found a problem; an
     arrival radius for that goal alone, which a loop without one arrives within), `halt` and
     `status`, one of the statuses defined there (`"starting"`, `"settling"`, `"idle"`, `"driving"`, `"reached"`,
     `"no_path"`, `"lost"`), which an executive maps one to one onto a task's outcome. `LostDetector`
     (`autonomy.lost`) is the lost rule both loops halt by: `record(ok)` on an update's outcome, which `observe`
     reads off a scan match. The front end comes in through a seam
     (`Slam`, a protocol; `SlamNavigator.build` makes a `ScanMatchingSlam` on the `slam.frames` grid). It loads only
     the robot cores (`sim`, `estimation`, `mapping`, `planning`, `slam`, `stats`), never the Gymnasium layer or a
     desk tool that scores against the simulator's truth (`tests/test_import_footprint.py`), so nothing in it can read
     the simulator's state. `SlamNavigator.step` is `perceive` (predict, update, the lost check, the map's refresh)
     then `command` (`GoalDrive`'s arrival latch, jump check and navigator's command), so that `SlamExplorer`, the
     same loop built without a goal, sets the goal from this step's map in between and drives to a new target on the
     step it is chosen:

     ```mermaid
     sequenceDiagram
         participant Explorer as SlamExplorer.step
         participant Loop as SlamNavigator
         participant Drive as GoalDrive
         participant Frontier as FrontierExplorer
         participant Nav as Navigator
         alt status complete, timeout or lost
             Explorer-->>Explorer: STOP (SLAM is run no more)
         end
         Explorer->>Loop: perceive(wheel_travel, readings)
         Loop-->>Explorer: ready (a scan mapped, not lost)
         alt loop.halted
             Explorer->>Frontier: halt(navigator)
             Explorer-->>Explorer: STOP
         end
         Explorer->>Frontier: step(world_map, pose, navigator, ready)
         Frontier->>Frontier: cheap checks; find_frontiers when due
         opt the stop_confirm-th empty evaluation
             Frontier->>Frontier: last resort: forgive settle bans, search tighter gaps
         end
         Frontier->>Nav: retarget(goal or None, squeeze) when the target changes
         Explorer->>Loop: command()
         Loop->>Drive: command(pose, world_map)
         Drive->>Nav: command(pose, world_map), after invalidate() on a jump
         Nav-->>Drive: Command
         Drive-->>Loop: Command
         Loop-->>Explorer: Command
     ```

     The planning comparison plays
     it as its `S` rows (`S-slam-c`, `S-slam-d`; `S-slam-c-noisy` from a noisy start, with the goal and arena handed
     over in the frame it defines, reported only) through `planning_comparison.SlamController`, which copies the goal,
     the start and the robot's configuration at reset and then reads only the observation's scan and executed command
     (turned into encoder readings with `WheelOdometry` noise from the episode's seed). `PlannerRow.map_source` alone
     names a row's controller (`CONTROLLER_FACTORIES`); `play` ends an episode when the controller halts and scores its
     estimate against the true pose.
     The exploration comparison (`rl_navigation.exploration_comparison`, the desk harness behind the root
     `compare_explorer.py`) plays `SlamExplorer` until it stops, as `E-slam`, and the same explorer on the true pose
     (`E-truepose`, a `TruePoseSlam` double that maps at the world's pose) and on the true map (`E-oracle`, without
     the last resort), on 10 ×
     10 m arenas (`E-big`) and on hand-built arenas (`E-edge`); it scores coverage of the region the robot can see
     and the map's precision and recall with `mapping.evaluation`; it imports NumPy, the robot cores and two desk
     tools (`mapping.evaluation`, which imports `estimation`, and `slam.scan_evaluation`, for `BIG_ARENA`), never
     Gymnasium or `rl_core` (`tests/test_import_footprint.py`).

     `MapNavigator` (`autonomy.map_navigator`) is the localize loop, for a map saved in an earlier session: MCL
     (`MclLocalizer` at `estimation.mcl.GRID_MAP_SETTINGS`) on a `FrozenGridMap` of the `SavedMap`, and the same
     `GoalDrive` on an `OccupancyMap` of it with `unknown_blocked`. It does not fit the `Slam` seam (MCL owns no grid
     and its update is no scan match), so it is a loop of its own, and it imports no SLAM module. Its
     `LocalizationCheck` trusts the estimate only while the scan agrees with the map there: the share of the scan's
     usable beams the map explains at the estimate (`explained_share`) must be at least `settle_min` for
     `settle_after` updates in a row before it drives (lost if not within `settle_budget`; the robot stands still
     meanwhile, so a wrong start ends lost, or settled wherever the filter's injection finds a pose the scan agrees
     with, before it moves: the true pose in the rooms probed, a look-alike in a symmetric room, which the check
     cannot tell apart), and it is lost after
     `lost_after` updates in a row under `track_min`, or when the estimate jumps past the follower's window plus
     `jump_margin` in one update (an injection's takeover, a global relocalisation it does not trust). On
     `"no_path"` it commands zero instead of the navigator's rescan turn, since the map will not change. Both loops'
     `go_to(xy)` check the place on their own grid, the footprint being the navigator's `robot_radius`.

     `LocalizationCheck`'s states, one update at a time (the robot commands exactly zero until `tracking`):

     ```mermaid
     stateDiagram-v2
         [*] --> settling
         settling --> tracking: share >= settle_min, settle_after updates in a row
         settling --> lost: not settled within settle_budget updates
         tracking --> lost: lost_after updates under track_min, or a jump past the window + jump_margin
         lost --> [*]: latched, the filter runs no more
     ```

   - `rl_hardware` (the distribution `rl-hardware`, which requires `rl-navigation`) is the robot's side of the sensors
     and motors: code that talks to pins and boards, run against a fake before any wire is connected. `gpio` holds the
     protocols a driver is written against (`Clock`, `OutputLine`, `InputLine`, `GpioChip`; `Edge`, `EdgeEvent`;
     `GpioError`, `LineBusyError`) with one clock domain, lines held from request until `release()` or the chip's
     `close()`, and `read_edges(timeout_ns)` returning a batch, which fits libgpiod 1.6 and 2.x. `fake_gpio` is the test
     double: `VirtualClock` (virtual nanoseconds, no sleeping), `PacedClock` (a `VirtualClock` held to the wall clock,
     anchored to its start so it does not drift, for a simulation a person watches), `FakeChip` (records writes,
     bounded per-line edge queues with an overflow flag and sequence gaps) and `TimestampModel` (exact, kernel or
     userspace jitter; placeholders).
     `hcsr04_device` simulates the module at its pins (`HcSr04Device`, echo from `ScriptedEcho` or from `EchoScene`,
     which calls `sim.echoes.ping`). `range_finder` is the interface a range sensor's users depend on: the `RangeFinder`
     protocol (`min_range`, `max_range`, `measure() -> Reading`, `close()`, a context manager), `Reading`, `Status` and
     `classify`, the one rule that turns a range into a reading (OK only for `min_range < r < max_range`, as
     `usable_readings`; `min_range` and `TOO_CLOSE` at or below, `max_range` and `NO_ECHO` at or beyond).
     `fake_range_finder` is `FakeRangeFinder`, a scripted `RangeFinder` (`None` or `inf` for no echo) for testing
     consumers with no chip. `hcsr04` is the driver for one module (`HcSr04`, `HcSr04Settings`), a `RangeFinder` written
     against `gpio` only. `calibration` is a desk tool that nothing imports (`rl_hardware/__init__` does not): it fits a
     log of pings at measured distances (taken by `log_pings` from an `HcSr04` and written by `write_log`) for dropout,
     scale and offset, and range noise, each with a 95 % interval, and suggests values for `HcSr04Settings` and
     `hc_sr04()` without editing them. It takes the driver, not a `RangeFinder`, since it needs each ping's width and
     air. Swapping works at two levels: code that consumes ranges takes a `RangeFinder`, so the driver or a
     `FakeRangeFinder` stands in; the driver takes a `GpioChip` and its clock, so the fake chip with the simulated
     module or a real backend stands in. The driver judges deadlines by edge timestamps, reads every queued edge, and is
     meant for a backend that stamps edges in the kernel (userspace stamps spread the width). `gpio`, `fake_gpio`,
     `range_finder` and `fake_range_finder` import the standard library and each other only, so the code beyond them
     (LEDs, a GPIO backend) needs no NumPy; `pin_map` (a header's pins by number and name), `orin_nano_pins` (the Orin
     Nano's table and a guard that the board is one) and `led` (an LED and its blink patterns over any `OutputLine`,
     with `Pattern.step_at`, the step in force at a time, and `LightsLike`, what a light's users need of it) are
     standard library too; `linux_gpio` is the real chip (`GpiodChip`, `MonotonicClock`), standard library plus `gpiod`
     imported only when a chip is opened (the `gpio` extra, `tests/test_source_conventions.py`; its signal lists hold
     the platform's signals, so it imports on Windows), and `gpio_cli` lists
     the header read-only and blinks an LED on one pin. `motors` is the wheels' counterpart of `gpio`: the `MotorBoard`
     and `MotorChannel` protocols (a channel takes a signed duty in [-1, 1], held from `request_channel` until
     `release()` or the board's `close()`), `MotorError` and `ChannelBusyError`; `fake_motors` is `FakeMotorBoard`,
     which records every `DutyWrite` and refuses a held channel or a duty out of range; both are standard library.
     `drive` is `DifferentialDrive`, which turns a `(v, omega)` command into the two duties through
     `WheelOdometry.wheel_travel`, the simulator's own wheel model, scaled down whole past `max_wheel_speed`, ramped by
     one shared fraction, then lifted past each wheel's dead zone (`DriveParams` holds the limits and each side's dead
     zone, inversion and gain); `halt()` latches a stop that always wins, a watchdog writes 0 when commands stop, and
     `start()` ticks on a daemon thread under one lock with `halt()`. The watchdog is in the process, so a `SIGKILL` or
     a crash is left to the board, and the MOTORplate has no failsafe; `motor_guardian` covers it (below).
     `hcsr04_device` imports NumPy and
     `rl_navigation.sim`; `hcsr04` and `drive` import `sim` (for `hc_sr04()`'s limits and `speed_of_sound`, and for
     `WheelOdometry`); `calibration` imports `hcsr04`, `sim` and `line_fit`. `line_fit` is the least-squares line both
     calibrations fit (`fit_line`; `LineFit.at` and `LineFit.root`, the delta method's interval for where the line
     crosses 0; `Interval`, `sd_interval`, `varies`), on `rl_navigation.stats`. `drive_calibration` is the drive's desk
     tool, imported by nothing: it fits spins of each lifted wheel (`motorplate_cli spin`) for each wheel's dead zone,
     top speed and direction, and prints the `[drive]` lines without editing a file. `drive_config` reads the robot's
     drive settings, a TOML file kept outside the repository (`[drive]`, `[odometry]`, `[motorplate]`), into
     `DriveParams` and the plate's address and channels (`load_drive_config`, `parse_drive_config`, `DriveConfig`), and
     holds the one rule that turns each wheel's dead zone and top speed into the `[drive]` lines (`wheel_settings`,
     `drive_settings`, `DriveSettings.toml`), which `drive_calibration` uses for a fit and for the simulated truth; it
     imports `drive` and `sim`. `wheel_model` is a wheel's speed for a duty, standard library only: `MotorModel` (one
     direction: a dead zone, then a line up to full speed) and `WheelTruth` (a model for each sign of duty, inversion,
     and a breakaway margin above the dead zone that holds a wheel at rest, with hysteresis once it turns), used by
     the virtual robot and the simulated plate. `cli_args` holds the argparse types the tools share (`bounded`,
     `POSITIVE`), standard library only, and `values` the setting checks the modules share (`is_number`, `is_whole`: a
     bool is neither; `check_positive`, `check_positive_int`, `check_non_negative`), standard library only. The
     dependency runs one way: `rl_hardware` imports `rl_navigation.sim`, `rl_navigation.stats` and (for the virtual
     robot's recordings) `rl_navigation.video`, nothing else of it, and nothing in `rl_navigation` imports `rl_hardware`
     (`tests/test_source_conventions.py`, `tests/test_import_footprint.py`). Nothing outside this repository uses
     `rl_hardware` yet. The navigation-task modules are the exception to that boundary (the maintainer's decisions,
     2026-12-14 and 2026-12-22): `runtime/explore.py`, the robot runtime's SLAM session and exploring step, and
     `runtime/localize.py`,
     its go-to step on a saved map, also import `rl_navigation.autonomy`, `rl_navigation.planning` and
     `rl_navigation.mapping.saved_map` (to save the map explored, and to load it in a later session), and
     `runtime/navigation.py`, the settings both plan with, imports `rl_navigation.planning`. `rl_hardware.runtime`
     imports none of them, and the virtual robot's CLI imports them, through `virtual/explore.py` and
     `virtual/localize.py`, only for `--explore` and `--map`.

     `spi` is the SPI layer beside `gpio`: the `SpiDevice` protocol (one chip select; `transfer(tx, speed_hz=,
     delay_us=)` returns the bytes clocked in, `close()`, a context manager) and `SpiError`. `linux_spi` is the real
     device (`LinuxSpiDevice(bus, cs)`, `/dev/spidev<bus>.<cs>` in mode 0 with 8-bit words, one `SPI_IOC_MESSAGE(1)`
     ioctl per transfer, the request built with `ctypes`; `fcntl` is imported when a device is opened, so the module
     imports on Windows), and `fake_spi` the test double (`FakeSpiDevice` on a `VirtualClock`: records every
     `Transfer`, spends the bytes' time on the clock, answers through a connected peer). `motorplate` is the first real
     `MotorBoard`: `MotorPlate` drives the Pi-Plates MOTORplate's four DC motors (channels 0 to 3) by framing
     four-byte commands on an `SpiDevice` between FRAME line writes on any `OutputLine`, as the pi-plates library 11.0
     does. Opening checks the address (ADDR) and resets the board (RESET); the board's acceleration is always 0
     because the drive ramps; while a motor runs each write is resent (SPEED, or STOP for 0), since the board answers
     nothing; one lock covers each operation's frames; `close()`, a `with` block and an `atexit` hook stop all four.
     `closing` (`run_all`) runs every step of the plate's and the drive's close, whatever fails or interrupts it.
     The board has no watchdog of its own, so a `SIGKILL` leaves its motors running until a STOP or RESET
     (`motorplate_cli stop`), or until `motor_guardian` sends them.
     `motorplate_device` is the plate simulated at its pins, as `hcsr04_device` is the sonar
     (`MotorPlateDevice`: answers a `FakeSpiDevice`, watches FRAME on a `FakeChip`, records frames, gap violations
     and torn frames). `orin_nano_motorplate` (`open_motorplate`) opens the plate on this board's header, refusing
     another board or a FRAME line something holds; `motorplate_cli` and the voice tool use it. `motorplate_cli`
     (`probe`, `stop`, and `spin` of one channel with the wheels lifted, for the drive's calibration) is a tool run as
     a module that nothing imports. `motorplate_sim` puts wheels on that simulated plate for a desk rehearsal of the
     calibration: `SimulatedPlate` assembles the `FakeChip`, the `FakeSpiDevice`, the `MotorPlateDevice` and
     `SimWheels` (each wheel turning as its `WheelTruth` says for the duty the plate holds, integrated between
     commands by wrapping the SPI device's peer), counts a window as a person would (`count_window`) and presses
     Ctrl-C a reaction after a wheel starts (`pressing_ctrl_c`); `motorplate_cli ... --simulate` runs the real driver
     on it, on a `PacedClock` (or a `VirtualClock` with `--fast`), and `drive_calibration --compare-simulated` checks
     a fit against its `DEFAULT_WHEELS`. `spi`, `fake_spi`,
     `motorplate`, `motorplate_device` and `motorplate_sim` are standard library only; `linux_spi` adds `fcntl`, and
     the tool adds `linux_gpio` for FRAME (the `gpio` extra, `tests/test_source_conventions.py`) and NumPy, imported
     only for a simulated spin's counting errors. The same code runs on the fakes in tests and on the header on the
     robot:

     ```mermaid
     flowchart LR
         Drive["DifferentialDrive"] -- "set_duty" --> Plate["MotorPlate: MotorBoard"]
         Plate -- "FRAME high, then low" --> Line["OutputLine (gpio)"]
         Plate -- "four-byte commands, replies" --> Spi["SpiDevice (spi)"]
         Line -.-> Gpiod["GpiodChip (linux_gpio): header pin 22"]
         Line -.-> FakeChip["FakeChip (fake_gpio)"]
         Spi -.-> LinuxSpi["LinuxSpiDevice (linux_spi): /dev/spidev0.1"]
         Spi -.-> FakeSpi["FakeSpiDevice (fake_spi)"]
         FakeChip -- "attach: FRAME edges" --> Device["MotorPlateDevice (motorplate_device)"]
         FakeSpi -- "connect: answers" --> Device
         Device -- "duties" --> Wheels["SimWheels: WheelTruth (motorplate_sim)"]
         Cli["motorplate_cli probe, stop, spin"] --> Plate
         Cli -. "--simulate" .-> Sim["SimulatedPlate (motorplate_sim)"]
         Sim -.-> FakeChip
         Sim -.-> FakeSpi
     ```

     `motor_guardian` is the failsafe the plate lacks, as a second process, so it survives what the driving process
     does not (SIGKILL, a crash in native code, SIGSTOP). Both halves are in one module: `started` runs the child (this
     interpreter, from an argument list, in its own session) and waits until it is ready; `guarded` wraps any
     `MotorBoard` so that each successful write is a beat on a pipe, says `driving` before the first write and `resting`
     once every channel is released (silence counts only in between), and `closed` only if no close of the board
     raised; the child's `watch` turns the pipe into a verdict and `recover` opens and closes the plate. The
     motors stay in the driving process: a child that owned them would leave them running when it was the one killed.
     `voice.cli` is its only user, and a dry run never loads it. The tests' child is a script with a folder as its
     plate (`tests/guardian_robot.py`), and `tests/conftest.py` fails a test that would start the real one:

     ```mermaid
     flowchart LR
         Drive["DifferentialDrive"] -- "set_duty every tick" --> Guarded["guarded board (parent)"]
         Guarded -- "set_duty" --> Plate["MotorPlate"]
         Guarded -- "pipe: armed, driving, beats, resting, closed" --> Watch["watch (child process)"]
         Watch -- "closed, or never armed" --> End["end, touch nothing"]
         Watch -- "pipe ended after armed" --> Recover["recover: RESET, four STOPs"]
         Watch -- "0.5 s without a beat while driving" --> Kill["SIGKILL the parent"]
         Kill --> Recover
     ```

     `virtual` is the virtual robot: those fakes and the drive on a generic two-wheeled base in MuJoCo (the `virtual`
     extra, imported only inside its functions, so `import rl_hardware.virtual` needs no MuJoCo;
     `tests/test_source_conventions.py`, `tests/test_import_footprint.py`). `world.build_world` compiles the robot's
     MJCF (the packaged `robot.xml`, or the user's own that follows the robot model contract, which lives only in
     `world`'s docstring) with a navigation `Arena` in the arena's frame. It checks the contract in two stages, the
     names on the spec, then the compiled model, and raises one `RobotModelError` per stage naming every problem; the
     checks' maths (`axle_problems`, `distance_to_axis`, `wheel_scale`, `radius_problem`, `led_colours`, `planar_pose`,
     `footprint_radius`) are NumPy functions on arrays, so CI tests them without MuJoCo. `world.robot_geometry` reads
     the wheel base, radius, each wheel's control scale and the footprint radius from the model's kinematics in the
     base's frame, and `robot.VirtualRobot` wires the emulated hardware to it. Its wheels are two `WheelTruth`, by
     default `robot.believed_wheels`: the ones its `DriveParams` describe, wiring included, so the robot's settings file
     (`--drive-config`) drives it as commanded. `launch.room` sizes the room's start
     clearance to a given model's footprint (`LayoutParams.robot_radius`) and refuses one too big for it, and
     `cli.check_model` prints what the drivers will find in a model (`--check-model`). One `VirtualClock` is the
     master: it steps the physics every timestep, ticks the drive every period (the drive never `start()`s its
     thread), and runs any other repeating action; a blocking driver call (`HcSr04.measure()`, `Led.play()`) sleeps on
     that clock and so runs the world on.
     A scheduled action must never call a driver, and an exception in one surfaces from the waiting call (`advance()`
     closes the robot). The sonars hear the 2D `Arena` through `EchoScene`, at the poses of the model's `sonar_*`
     sites, not MuJoCo's geometry:

     ```mermaid
     flowchart LR
         Clock["VirtualClock"] -- "every timestep" --> Step["_step_physics: mj_step"]
         Clock -- "every period" --> Tick["DifferentialDrive.tick"]
         Tick -- "duty" --> Board["FakeMotorBoard"]
         Board -- "WheelTruth: duty to wheel speed" --> Step
         Step -- "sonar site poses" --> Scene["EchoScene on the Arena"]
         Scene --> Device["HcSr04Device"]
         Device -- "echo edges" --> Chip["FakeChip"]
         Chip --> Driver["HcSr04.measure, sleeps on the clock"]
         Driver -. "runs the world on" .-> Clock
         Led["Led.play"] -- "line writes" --> Chip
         Chip -- "lit or dark" --> Geom["led_* geom colour"]
     ```

     `cli` is `python -m rl_hardware.virtual`: every mode runs on the robot runtime (below) through one function,
     `cli.run_arbitrated`, on `SimHardware`. MuJoCo's viewer posts pressed keys to the run's `runtime.Inbox`, and
     `key_script.play_keys` schedules a key script's events (`parse_key_script`; the packaged `demo.keys` for `--demo`)
     to post theirs at their virtual times, so a scripted key takes the path of a pressed one (standard library only).
     With `--record`, `recording.Recorder` renders a frame offscreen at each exact virtual time k/fps, reading only the
     robot (pose, drive, LED), the sonar lines the run prints and, with `--explore`, SLAM's map for its inset
     (`Recorder.slam_map`, set from `runtime.explore.slam_map`), and pushes it to `rl_navigation.video.VideoWriter`; it
     imports MuJoCo inside its functions, and `gl_backend` picks `MUJOCO_GL` (EGL on Linux) before MuJoCo is imported:

     ```mermaid
     flowchart LR
         Viewer["MuJoCo viewer: pressed keys"] --> Inbox["runtime.Inbox"]
         Script["key_script.play_keys: scripted keys"] -- "clock.schedule, at their times" --> Inbox
         Voice["voice.speaking: scripted phrases, listener in the runner's wait"] -- "VoiceHalt, Heard" --> Inbox
         Inbox --> Run["cli.run_arbitrated: run_virtual every 100 ms"]
         Run --> Robot["VirtualRobot and its VirtualClock"]
         Run -- "sonar lines" --> Recorder["recording.Recorder"]
         Robot -- "every 1/fps virtual s" --> Recorder
         Script -- "caption" --> Recorder
         Recorder -- "RGB frames" --> Writer["rl_navigation.video.VideoWriter: H.264 MP4"]
     ```

     `launch` is how a run is shown, whatever drives the robot: `launch.run_session` opens a robot, posts the keys, key
     script and resets to the run's inbox and hands it to a `drive` function, in the viewer (held to the wall clock by
     `paced`), headless or under a `Recorder` (`Show`); `launch.run_timed` is the run to a set time. It has two callers:
     `cli`, for its modes, and `launch.launch_robot`, for a robot built in its own repository. That one takes a function
     from the virtual robot's `SimHardware` and the room's `Layout` to an `Assembly` (the robot's bundle with its extra
     actuators, its own step, and whether it has ended) and puts nothing around the step but a recording's sonar lines:
     the arbiter, with a `KeySource` for the keys, is the robot's. `cli` imports `launch`, which imports
     `recording`, never the other way:

     ```mermaid
     flowchart LR
         Modes["cli._run: --explore, --map, --follow, the keys"] -- "session, drive" --> Session["launch.run_session"]
         Own["launch_robot: a robot's own assemble(hardware, layout)"] -- "session, drive" --> Session
         Session --> Viewer["the viewer, paced"]
         Session --> Headless["headless"]
         Session --> Record["recording.Recorder, VideoWriter"]
         Modes -. "cli.run_arbitrated: the launcher's arbiter" .-> Timed["launch.run_timed: run_virtual, then on to --seconds"]
         Own -. "Assembly.step, the robot's own arbiter" .-> Timed
     ```

     `run_arbitrated` runs `run_virtual` with the viewer's keys behind `runtime.arbiter.ArbiterStep` (below) as its
     user, and any other sources after them; the command line's one run (`_drive`) is its one caller there. With
     `--voice FILE`, `virtual/voice.py` parses the voice script and `speaking` builds voice's parts as the run starts: a
     `ScriptedRecognizer` of the phrases, a `VirtualMicrophone` without noise, the `VoiceListener` in the runner's wait
     (`listening_world`, inside a `ClosingWorld` that closes the robot on any error there, as the microphone's read runs
     the clock and with it the physics and the recorder) and the `VoiceSource`, a second user source after the keys
     (`cli.arbitrated_sources`: the keys, voice, then the task), so voice wins a same-tick tie; `VoiceLines` prints its
     records (`voice.lines`, shared with `python -m rl_hardware.voice listen`) before the arbiter's lines. The voice
     modules are imported only with `--voice`. Without `--explore` or `--map` the keys (and voice) are its only sources;
     with `--explore`, the command line's one run (`_drive`) adds, as autonomy, the task executive (below) over
     `runtime/explore.py`'s `SlamSession` (below), running its `ExploreTask` and then, with `--explore --go-to
     X,Y[,THETA]|start ...`, one `GoToTask` per leg on SLAM's map (`slam_legs`), as `cli.explore` does from Python
     without voice and legs, the session told the room's start pose and size by `virtual/explore.py`'s
     `exploring_params`, never the robot's true pose, and the viewer's Reset (`VirtualRobot.on_reset`, which a physics
     step calls when the physics' time has gone back; `reset_to_start` for a key script's `reset`) and Insert posted
     as `runtime/events.py`'s `AtStart` and `ExploreAgain` (`launch.reset_poster`, `launch.key_poster`); with
     `--map FILE --go-to NAME [--go-to NAME ...]`, the CLI adds
     the executive over `runtime/localize.py`'s
     `MapSession` with one `GoToTask` per place (below), built by `virtual/localize.py`'s `going_to` from the room's
     start pose (moved by `--start-error`), the saved map and the places, with the robot's noise on a stream of its own
     (`localize_stream`), every place checked first (`route_refusal`). `cli.ExecutiveLines` wraps the executive and
     prints each task's end and each refusal. With `--voice`, on `--explore` or `--map`, voice's `Heard` events reach
     the executive too (`virtual/voice.py`'s `voice_tasks`, below), and `cli._voice_settings` hands voice the places it
     may name (`VoiceSettings(places=...)`): the `--place` places given by position, or the saved map's; the legs voice
     asks for resolve against those and the start pose, under `start`. A `--place` given by position is also a leg for
     `--explore --go-to NAME`. Every 100 ms tick the runner reads `sensors.VirtualEncoders` (the wheels' travel since
     the last read, from the physics' wheel angles, with `WheelOdometry.noisy`), `sensors.VirtualLidar` (a `RangeSensor`
     read in the 2D arena from the base's true pose, as the sonars are) and one sonar in turn, and with `--follow` the
     camera, `sensors.VirtualPersonSensor`: it sees `person.WalkingPerson`, a person walking a route as a pure
     function of the clock from a start the follow task's start sets (`person.StartsTheWalk`, 2 s later), from the
     true poses (a field of view, a range and the arena's obstacles about a mount 0.1 m ahead), takes a frame every
     100 ms on the robot's clock and delivers each 100 ms later, stamped with its capture, with noise and dropouts
     from `person.person_stream` (the room's fourth stream, so the robot's are as without it). In MuJoCo the person is
     a mocap capsule that collides with nothing (`build_world(person_at=...)`, moved before every physics step);
     `cli._follow_task` runs a `FollowTask` (wrapped by `cli._follow_and_walk`) over `FollowingStep(IdleBody())`, and
     with `--explore` the follow is the list's last task over the `SlamSession` (`_exploring(body=...)`);
     `person.PersonWatch` measures the true distance for the closing line. `keys.KeySource`, at user
     priority, turns the arrows into a speed and turn rate it asks for while either is not zero, Enter and Home into a
     stop and a resume, and End into a blink of the first LED, which the runner's `PatternPlayer` plays while the robot
     drives on; the executive, at autonomy priority, asks every tick for its body's command, or for its safe state's.
     `cli.ArbiterLines` prints the arbiter's decisions (to stdout, beside the recording's caption) and
     `launch.SonarLines` a sonar line once every sonar has been read. The run ends once `explore.finished` (the
     executive's list or route has ended and the wheels have stopped), at `--seconds`, or when the window closes, with
     the drive halted; a run cut by `--seconds` has its world advanced to `--seconds`, halted, so a recording has
     `--seconds` times `--fps` frames.
     `runtime.check_watchdog` refuses a `--drive-config` whose watchdog is under two ticks, in every mode:

     ```mermaid
     flowchart LR
         Viewer["MuJoCo viewer: pressed keys"] --> Inbox["runtime.Inbox"]
         Robot["VirtualRobot: wheel angles, true pose"] --> Sensors["sensors.VirtualEncoders, VirtualLidar, a sonar"]
         Inbox -- "events" --> Runner["runtime.run_virtual, every 100 ms"]
         Sensors -- "travel, scan, range" --> Runner
         Runner -- "Sensors" --> Arbiter["launch.SonarLines, cli.ArbiterLines, runtime.arbiter.ArbiterStep"]
         Arbiter -- "Sensors" --> Keys["keys.KeySource (user)"]
         Arbiter -. "Sensors, with --explore" .-> Step["runtime.executive.Executive over runtime.explore.SlamSession (autonomy)"]
         Step -- "travel, scan" --> Slam["rl_navigation.autonomy.SlamExplorer, then SlamNavigator.go_to"]
         Slam -- "Command" --> Step
         Keys -- "request: command, halt, resume, blink" --> Arbiter
         Arbiter -. "Sensors, with --voice" .-> VoiceSource["voice.source.VoiceSource (user, after the keys)"]
         VoiceSource -- "request: command, halt, resume, lights" --> Arbiter
         Step -- "request: command" --> Arbiter
         Arbiter -. "Sensors, with --map" .-> GoTo["runtime.executive.Executive over runtime.localize.MapSession, a GoToTask a place (autonomy)"]
         GoTo -- "travel, scan" --> Mcl["rl_navigation.autonomy.MapNavigator on the saved map"]
         Mcl -- "Command" --> GoTo
         GoTo -- "request: command" --> Arbiter
         Arbiter -- "Outputs: the one command, halt, resume, blink" --> Runner
         Runner --> Drive["DifferentialDrive, LED"]
     ```

     `evaluate_virtual_explorer.py`, at the root beside `compare_explorer.py`, is the desk tool that judges it: it
     runs the same `ExploreStep` on `SimHardware` with `run_virtual`, its `SlamExplorer` (`explore_steering`) wrapped
     to score each step against the true pose, ends a room at the first `VirtualRobot.room_contacts()`, and keeps and
     reports the rooms with `rl_navigation.exploration_comparison`'s records, coverage and report, so `rl_hardware`
     itself imports none of that harness.

     `runtime` is the robot runtime: one step function for the virtual robot, fakes and the robot, so a robot's loop
     is written once. `contract` holds what a step sees and returns: `RobotStep.step(now_ns, sensors) -> Outputs`
     reads no clock and touches no hardware; `Sensors` carry only what is new this tick (`scan`, `wheel_travel`,
     `ranges`, the halt latch as `drive_halted`, `events`, and each detector's new frame in `detections`); `Outputs`
     are this tick's requests, not state (`command`, `halt`, `resume`, `lights` by name, `actuators` by name, and
     `sound`: a `Clip` to start, `Silence` to cut it, None to leave it). `Inbox` is the one place another thread
     reaches the loop: `post` and `drain` under one lock, drained once a tick into `Sensors.events` (a stop that must
     not wait for a tick, voice's, still halts the drive directly, after posting its stop: the runner drains the inbox
     after reading the latch, so a halt a step sees comes with its stop). `hardware` is what a robot's parts are to the
     runner: the `HardwareBundle` dataclass, where only `drive` (a `motors.DriveLike`) is required and the rest are
     optional fields or names (`lidar` a `ScanReader`, which may say there is no new scan; `encoders` a `Reader`,
     moved here from `virtual/explore.py`; `range_finders`, `lights` (`led.LightsLike`), `actuators` (`Actuator`) and
     `detectors` (`perception.DetectionReader`) by name; `speaker`, `microphone`, which voice's listener reads and not
     the runner, and `sound_log`, when the speaker sounded), and two protocols an actuator may also meet: `Ticked`,
     advanced each tick, and `Stoppable`, stopped when the run ends. The bundle's owner closes its parts.
     `sound.SoundPlayer` plays a step's clips on the speaker, polling it each tick: every way a sound stops closes its
     window in the `audio.speaker.SoundLog`, a `SpeakerError` (and a clip still playing 1 s past its length) is counted
     and not raised, and nothing blocks. `lights.PatternPlayer` plays a `led.Pattern` one tick at a time through
     `Pattern.step_at`, writing only on a change, so a pattern never blocks or needs a thread.
     `arbiter` puts several command sources on one drive: `ArbiterStep({name: (Priority, step)})` steps each source,
     itself a `RobotStep` whose `Outputs` are its request, and its `Arbiter` decides, with the priority stop >
     `REFLEX` > `USER` > `AUTONOMY`. A stop wins on its tick in any order and holds under its source's name until that
     source or a higher one resumes; a halt it did not order (a direct `halt()`, a run that starts halted), seen
     while no stop holds, holds as `DRIVE`'s, at autonomy rank, unless the latch rose on a stop's tick, when it is
     that stop's (a direct halt posts its stop first); a resume behind its back while a stop holds is halted again.
     A source holds the drive while it keeps asking, so silence hands it back on the same tick; at equal priority the
     drive changes hands only when a source starts asking or changes its command, and the holder that lost it so
     forfeits it until it asks anew (not if it changed its own command on that tick). Idle, it sends `(0, 0)` every
     tick. Every change and every refusal, with its reason, is a `Decision`, drained by `Arbiter.decisions()` and
     written as a line by `decision_line`; a run of one refusal is recorded once, and a stop that still holds is not
     recorded again while the drive is halted. It counts ticks, not time, and imports no SLAM.
     `runner` holds both runners on one loop: `run_virtual` waits by advancing a `VirtualWorld` (the `VirtualRobot`),
     single-threaded; `run_robot` waits on the wall clock (`MonotonicClock`) inside `exit_on_signals(MOTOR_SIGNALS)`,
     so Ctrl-Z, like Ctrl-C and SIGTERM, ends the run rather than suspending it. Each tick, in this order:

     ```mermaid
     flowchart LR
         Now["now_ns: the tick's start"] --> Read["encoders, lidar, one range finder in turn, detectors"]
         Read --> Latch["drive.halted"]
         Latch --> Inbox["Inbox.drain: events, last"]
         Inbox --> Step["RobotStep.step(now_ns, Sensors)"]
         Step -- "Outputs" --> Drive["halt, else resume; then command"]
         Drive --> Named["lights to PatternPlayer, actuators by name, sound to SoundPlayer; a missing part dropped and counted"]
         Named --> Tick["PatternPlayer.tick, Ticked.tick, SoundPlayer.tick: Speaker.poll, SoundLog"]
         Tick --> Wait["next_deadline: wait, or skip missed deadlines and report an Overrun"]
         Wait --> Now
         Wait -- "until(), max_ns, an exception or a signal" --> End["drive.halt(), Stoppable.stop, sound cut, every light dark"]
     ```

     Halt is applied before resume, and a resume in the same tick as a halt is skipped, so a stop wins; a command
     follows both and a halted drive ignores it. Ticks fall on a grid anchored at the run's start, `period_ns` apart
     (`RunParams`, 100 ms by default): `next_deadline` gives the first deadline at or after a tick's end, so a tick that
     overran skips the deadlines it passed (counted in `RunReport.overruns` and passed to `on_overrun` as an
     `Overrun`), none runs twice and the phase is kept, as `PacedClock` and `Led.play` keep theirs. A run ends as the
     tick that met `until()` or `max_ns` ends, before any wait. However it ends, the drive is halted, then the actuators
     that can stop are stopped, the sound is cut and every light is written dark; the latch stays set, so the next run
     starts halted. A Ctrl-C or exit raised while stopping is raised in place of the run's error, and every other
     failure is added as a note to the one raised. `runtime` imports NumPy and other `rl_hardware` modules only, never
     SLAM, a planner or `virtual` (`tests/test_import_footprint.py`).

     Three modules put a robot on the runtime. `runtime/steering.py`'s `SteeringStep` is the clock both navigation
     steps share: it steps a steering loop (anything with `step(travel, scan)`, `status` and `ended`) on a grid of its
     own whatever the runner's period, with the wheels' travel since its last step; it does not step while the drive is
     halted (given a `perceive`, a halted tick that is due hands it the travel and scan instead, so SLAM maps them), and
     asks for a stop once the loop has ended. `runtime/navigation.py` holds the settings both
     navigation steps plan with (`navigation_params`, `speed_limits`, `check_watchdog`, the 100 ms period and the
     scan timeout).

     `runtime/executive.py`'s `Executive` runs a list of tasks over one body, the step that drives (a `SlamSession`
     with an `ExploreTask` and its legs, or a `MapSession` with a `GoToTask` a place): it steps the body exactly once
     every tick, and each task is a goal
     over it, `start` on the task's first tick and `poll` after the body's step, its first result kept. A task times
     out on running time (the ticks that start with the drive not halted, so a stop pauses it). Each end is a
     `TaskReport` (`task_line` writes it; `cli.ExecutiveLines` prints it), and `finish` reports what the run cut short.
     A result that `goes_on` (an exploration out of budget) hands over to the next task as a success does. A failure
     skips the rest and, when the failed task's `halt_on_failure` is set (a go-to leg), halts the drive once, held as
     the executive's stop; otherwise (exploring) the executive asks for `(0, 0)`, as an ended exploration does.
     `append` adds a task at the end, and a list that has ended runs again from it, lifting nothing the arbiter holds.
     `replace` ends the running task instead: abandoned if it had started, reported `TaskEnd.REPLACED` (`replaced by
     <name>`), and the new task inserted in the next slot and run from this tick, the rest following it; so every report
     keeps its slot (`tasks[report.index - 1]` is the task it reports), and on a list that has ended a replace is an
     append. `event_tasks` maps an event type of `Sensors.events` to a function of the event and the tasks `remaining`
     (`EventTask`), called before the tick's step, which gives an order: `Append(task)`, `Replace(task)`,
     `Refused(what, reason)` (recorded as a `Refusal`), or None. **The function decides**, one per event type and so
     per source; the executive knows nothing of where an order came from or of priority. Two orders on one tick follow
     each other, so of two replaces the later wins and the earlier is reported `REPLACED` without a start. `reports()`
     hands over the task reports and the refusals in one stream, in the order they happened (`results` holds the
     reports only, `refusals` the refusals; `refusal_line` writes one as `explore refused exploring again: an
     exploration is running or waiting`). The orders' builders know nothing of their source: `runtime/explore.py`'s
     `exploring_events` (a Reset once the list has ended appends an exploration, as does Insert, refused while one
     runs or waits) and `explore_order` (an exploration that replaces, refused the same way), `slam_leg` (a leg on
     SLAM's map), and `runtime/localize.py`'s `go_to_order` (a leg to a named place that replaces, refused when no
     place has the name). `virtual/voice.py`'s `voice_tasks` is the function for voice's `Heard`: a `GoTo` to
     `go_to_order`, an `Explore` to `explore_order` (on `--map`, which has no SLAM session, a `Refused`), anything else
     no order. Voice's tasks replace (the maintainer's decision, 2026-12-24); a stop still wins, since a task that
     starts under a stop or a failed leg's halt waits there like any task:

     ```mermaid
     stateDiagram-v2
         [*] --> RUNNING
         RUNNING --> RUNNING: a task succeeded or goes on, the next starts on the next tick
         RUNNING --> RUNNING: a task replaced (voice), the new one runs from this tick
         RUNNING --> DONE: the last task succeeded
         RUNNING --> SAFE: a task failed or timed out (the rest skipped)
         DONE --> RUNNING: a task appended or replacing (a Reset, Insert, voice)
         SAFE --> RUNNING: a task appended or replacing
         DONE: DONE, the body's outputs pass through
         SAFE: SAFE, one halt, then nothing (or (0, 0) without the halt)
     ```

     How an event reaches the list, voice's for one (`cli._exploring`, `cli._go_to_task`):

     ```mermaid
     flowchart LR
         Inbox["Inbox: Heard, AtStart, ExploreAgain"] -- "Sensors.events" --> Exec["Executive: event_tasks by event type"]
         Exec -- "Heard" --> Voice["virtual.voice.voice_tasks"]
         Exec -- "AtStart, ExploreAgain" --> Events["runtime.explore.exploring_events"]
         Voice -- "GoTo" --> GoToOrder["runtime.localize.go_to_order"]
         Voice -- "Explore" --> ExploreOrder["runtime.explore.explore_order"]
         GoToOrder & ExploreOrder & Events -- "Append, Replace or Refused" --> Exec
         Exec -- "TaskReport, Refusal" --> Lines["cli.ExecutiveLines: task_line, refusal_line"]
     ```

     A camera's detector is a sensor like the lidar: `rl_hardware/perception/detection.py` holds `Detection` (a
     label, a bearing and a range about the base's origin, the range None without depth, the frame's capture time and
     a confidence) and `DetectionReader`, which `HardwareBundle.detectors` holds by name; the runner reads each after
     the range finder and puts a new frame's detections in `Sensors.detections` (a detector with no new frame has no
     entry). `perception` imports the standard library only, and nothing of the runtime. `runtime/follow.py` follows
     a person on them (NumPy and `rl_navigation.sim` only, imported only explicitly): `TargetTracker` keeps one target
     in an odometry frame of its own, integrating the wheels' travel from where the follow began and placing each
     sighting with the pose of its capture (a second of poses kept: the camera's latency); the target point stays put
     while unseen (coasting). `follow_command` is a proportional law toward it that never reverses, trailing a walking
     person at `follow_distance + v / k_v`. `FollowingStep` steps its body every tick (the `SlamSession`, the
     `MapSession`, or `IdleBody`, which stands; a body must idle when its task is abandoned, so not an `ExploreStep`)
     and, while following, replaces the body's command with the follow's, the body's lights, actuators and halt
     passing through: it overrides the body's own stops (a lost SLAM's), since it runs on the camera, and stands on its
     own when the camera gives no frame. `FollowTask` starts and stops the following; it fails when the tracker ends
     (`no target seen`, `target lost`, `camera stopped`, each after 3 s), with `goes_on` set, so the robot stands and
     the list goes on (the maintainer's decision, 2026-12-25):

     ```mermaid
     flowchart LR
         Camera["DetectionReader (VirtualPersonSensor)"] -- "Sensors.detections" --> Exec["Executive"]
         Exec -- "start: follow(), abandon: stop_following()" --> Task["FollowTask"]
         Task -- "follow, stop_following" --> Follow["FollowingStep"]
         Exec -- "step, every tick" --> Follow
         Follow -- "step, every tick" --> Body["body: SlamSession, MapSession or IdleBody"]
         Follow -- "update: travel, detections, AtStart" --> Tracker["TargetTracker"]
         Tracker -- "pose, target, state" --> Law["follow_command"]
         Law -- "(v, omega) in place of the body's" --> Follow
         Task -- "poll: FollowingStep.ended" --> Exec
     ```

     `runtime/explore.py` and `runtime/localize.py` are imported only explicitly. `runtime/explore.py` holds
     `SlamSession`, the one SLAM of an `--explore` run: a `SlamNavigator` stepped for the whole run by a
     `SteeringStep` that never ends (halted ticks perceived), which explores while asked (`explore`, a fresh
     `SlamExplorer` on the map so far, started in the next step after its events, and ended `lost` there while SLAM
     has lost the robot; `stop_exploring`) and otherwise steps the loop, whose goal its `goals` view sets for a
     `GoToTask` (`slam_legs`: arrival within `ARRIVAL_RADIUS`, a "no path" tolerated for one rescan turn). On an
     `AtStart` event it re-anchors SLAM at the configured start pose (`SlamNavigator.reanchor`: the map kept, a lost
     robot found again) and drops the travel added up since its last step.
     `ExploreTask` is the exploration as a task: complete succeeds, a budget run
     out `goes_on`, lost fails without a halt. The same module holds `ExploreStep`, a `RobotStep` that only explores,
     which `evaluate_virtual_explorer.py` scores: it drives a `SlamExplorer` built by `explore_steering` from a
     configured start pose and arena size (`ExploreStepParams`), never from a simulator's truth, and steps it on a grid
     of its own (`EXPLORE_PERIOD_NS`, 100 ms, the follower's `dt`) whatever the runner's period: on the first tick at or
     after each grid time that brings a new scan, with the wheels' travel of every tick since its last step, the
     halted ones included. Every tick it sends its last command again, which feeds the drive's watchdog; while the
     drive is halted it sends nothing and does not step, so the exploration's budgets wait; without a scan for
     `scan_timeout_ns` it asks for a stop, and once the exploration has ended it asks for one every tick. `slam_map`
     gives the map its SLAM has built, which the virtual robot's recording shows. `save_exploration_map` saves it with
     named places, each checked first by `rl_navigation.autonomy.map_navigator.place_refusal` from the configured start
     (`here` is the session's SLAM pose when the map is saved), and writes nothing when one fails or SLAM has lost the
     robot. `runtime/localize.py`'s `go_to_session` builds a `MapSession`: a `MapNavigator` on a
     `load_saved_map` map from a configured start pose (`LocalizeStepParams`), run in one `SteeringStep` that ends only
     once the loop is lost, so the legs of a route share it and the wheels' travel between two legs reaches MCL. Each
     `GoToTask` is one leg, a goal over the session that ends reached, lost or with no path, or at its start when the
     map refuses the place; `MapSession.problem` checks a place without changing the goal, and `idle` lets go of it.
     `virtual/hardware.py`'s `SimHardware.build(arena, start, params)` makes a `VirtualRobot` and its `HardwareBundle`
     (its drive, a `VirtualLidar` and `VirtualEncoders`, and the sonar and LED drivers of `virtual/drivers.py`'s
     `robot_drivers`, by the model's names, and a recording `FakeSpeaker` unless `speaker=` gives one), closed
     together (a speaker given stays the caller's). Its `DriveParams` are required, the robot's own, so the
     virtual drive ramps as the robot's does; `VirtualRobot(clock=)` takes a `PacedClock` to keep the run to the wall
     clock. The virtual robot's `--explore` runs on both (above).

     `audio` and `voice` are voice commands and audio out, standard library only but for `audio.pcm`,
     `audio.virtual_microphone`, `audio.wav`, `audio.resample` and `audio.clips`, which use NumPy, `voice.cli`, which
     uses them, `voice.source`, which imports the runtime's contract, and `voice.vosk_recognizer`, which imports vosk
     (the `voice` extra) when a model is opened and is the only
     module that does (`tests/test_source_conventions.py`).
     `audio.microphone` is the interface a microphone implements: `AudioFormat` (16-bit mono PCM at a rate, with
     `ns_at`, exact integer sample times), `AudioFrame` (the samples, the first one's capture time and the frame's end
     on a named clock, and the samples an overrun dropped before it) and the `Microphone` protocol (`read(samples)`
     blocks until the last sample is captured). `audio.pcm` converts PCM to and from float samples (saturating and
     counting what clips, refusing NaN) and makes test signals; `audio.virtual_microphone.VirtualMicrophone` is a
     `Microphone` on any clock whose stream is clips on a timeline plus a `NoiseSource`: a read sleeps the clock to
     its last sample (on the virtual robot that steps the world, as a sonar's measurement does), and a reader more
     than `buffer_ns` behind loses the oldest audio. `MotorNoise` is a hum and a hiss that follow
     `VirtualRobot.wheel_rim_speeds`, with placeholder gains, on a stream from `VirtualRobot.spawn_rng` (spawned after
     the sonars', which stay as they were). `audio.arecord_microphone.ArecordMicrophone` is the real `Microphone`:
     ALSA's `arecord` as a child process (an argument list with an absolute path, `LC_ALL=C`; only this module,
     `audio.aplay_speaker` and `motor_guardian` start a process in `rl_hardware`), with arecord's overrun lines as
     `dropped`, and capture times from a start-of-stream estimate that may rise only on a caught-up read and only at 200
     ppm, so a slow reader's backlog shows as lag in `listen`, for as long as it lasts, instead of being absorbed (an
     overrun moves the timeline only after the audio already in the pipe); `clock` is required, so it stays portable
     (`linux_gpio.MonotonicClock` on the robot).
     `audio.wav` reads and writes 16-bit WAV clips and plays one into a `Playable` (a `VirtualMicrophone`), resampled by
     `audio.resample` (windowed sinc, Kaiser). For audio out, `audio.speaker` has the `Speaker` protocol (`play`,
     `poll`, `stop`, `close`, none of the first three blocking), `Clip` (PCM with its `AudioFormat`), `SpeakerError` and
     `SoundLog` (when the robot sounded, with a 500 ms tail); `audio.clips` makes clips from samples, WAV files and
     tones; `audio.fake_speaker.FakeSpeaker` records them on a clock, and `audio.aplay_speaker.AplaySpeaker` is the real
     one: ALSA's `aplay` as a child process per clip, fed from a non-blocking pipe by `poll`, killed for a cut, its
     failures `SpeakerError`s; `audio.alsa` is what it shares with the microphone (the tool's lookup, `LC_ALL=C`,
     stopping the process, and `check_device`, which takes only ALSA's own device names with plain arguments, as a name
     is ALSA configuration). Other systems have no speaker backend. Given the log (`own_sound=bundle.sound_log.covers`),
     the voice listener ignores all but a stop while the robot sounds. `voice.speech` is the recogniser seam:
     `SpeechRecognizer.accept(frame)`
     returns `Transcript`s, partial or final, with an optional confidence; `voice.fake_speech.ScriptedRecognizer`
     returns a script's transcripts by clock time and records the frames it got. `voice.intents` is the grammar, text
     only (`parse_intent` to `Stop`, `Resume`, `Move`, `Lights`, `GoTo`, `Explore`, or None; `is_stop` alone for the
     stop words, which `VoiceSettings.stop_words` sets; `grammar_words` the words a recogniser listens for, from the
     same wake word, stop words and places). The task intents, `GoTo(place)` (`HOME`, `"start"`, the start pose) and
     `Explore`, are in the grammar only when a task list's place names are given (`places`, None otherwise), so the
     robot's `listen` hears what it always did; `MOVING_INTENTS` are those a failing listener posts with no intent.
     `voice.settings.VoiceSettings` holds what voice acts on (the wake word, the stop words, the gate, the leases up
     to `MAX_LEASE_NS`, the `places`, each checked by `place_name_problem`, and the `vocabulary` a recogniser is limited
     to), with the stop kept independent of the model: `intent_of` makes a stop word a stop in any
     transcript at any confidence, and a move pass the gate. Voice is a source of the command arbiter, the listen side
     split from the loop. `voice.listener.VoiceListener` applies that rule 1 and posts `voice.events` to the
     run's `Inbox`: a `VoiceHalt` for every stop word, posted **before** it halts the drive itself through
     `motors.Halts` (halt only, from its own thread), a `VoiceFault` for each of its own failures (lag, lost audio, an
     error, no frame done for `max_lag_ns`), halting only for the first of a run of them, a run that ends after 1 s of
     frames heard in time (`recover_ns`), a `Heard` for every other final transcript (a resume or a move with no intent
     while it fails, posted after the frame's failure), a `Listened` after each frame, a `ListenFailed` for its error.
     A failure's halt is no source's request, so the arbiter holds it as `DRIVE`'s, and the keys' Home or, once voice
     has recovered, voice's own resume lifts it (the maintainer's decisions, 2026-12-23); a spoken stop holds as
     voice's. Given `own_sound`, a final transcript that is no stop, whose words ended while the robot sounded or within
     the tail after it (`speech_end_ns`, else when it was returned), is posted with no intent (`OWN_SOUND`); a stop
     always counts (the maintainer's decisions, 2026-12-25). `listen(mic, recognizer, listener)` is one frame. It runs
     on a daemon thread on the robot (`start_listening`, which owns the microphone, reopens it after lost audio and
     closes it, and a watch thread that fails the listener once when no frame is done within `max_lag_ns`;
     `Listening.stop()` joins both with a timeout and says whether both ended), or in the runner's wait on the virtual
     robot and in tests (`listening_world` for `run_virtual`, `listening_clock` for `run_robot`, which reopens the
     microphone when given `reopen=`), which hears only the frames that end by the wait's deadline, so the ticks stay on
     their grid. `voice.source.VoiceSource` is the loop's
     step at user priority: it folds a tick's events in order, a stop winning whatever the order and asked for even when
     the drive is already halted (so the arbiter holds it as voice's), asks for a leased command every tick, and ends,
     without a halt, a lease whose listener has fallen more than `stale_ns` (`max_lag_ns`) behind; a `ListenFailed` ends
     the lease and is recorded, and the run goes on for the other sources; a task (`GoTo`, `Explore`) asks nothing of
     the arbiter and is recorded as `Action.TASK`, `handed to the task list`, since the executive takes it from the same
     `Heard` event (`virtual/voice.py`'s `voice_tasks`, above); `VoiceSource.events` are `voice.events`'
     `VoiceEvent`s, each with an `Action`. Only the runner reaches a drive, the listener's halt apart
     (`tests/test_source_conventions.py`, by a receiver named `drive`).
     `voice.vosk_recognizer.VoskRecognizer` is the `SpeechRecognizer` on the robot: Vosk's `KaldiRecognizer` behind
     a small `KaldiLike` protocol (what the tests fake, from JSON recorded on the Jetson), restricted to the grammar's
     words plus `[unk]`, partials reported when they change, finals with the least sure word's confidence and
     `Transcript.speech_end_ns`; `open_vosk` loads a model by its path only. A spoken stop is not instant (a partial
     in a 240 ms decode block, at worst the final 0.7 to 1.0 s after the word), so the drive's watchdog and a
     physical stop stay the safety path. `voice.cli` (`python -m rl_hardware.voice`) lists devices, scores recorded
     clips (`transcribe`), and runs `listen` on a real `DifferentialDrive`: `run_robot` at a 50 ms tick over an
     `ArbiterStep` with `VoiceSource` as its user, the listener on its thread through a `start_listening` seam (the
     runner's wait in the virtual-time tests), printing voice's events, the arbiter's decisions, the duties and the
     longest tick; over a `FakeMotorBoard` as a dry run, which loads neither `motorplate` nor `linux_spi`
     (`tests/test_import_footprint.py`), or with `--drive` over the MOTORplate, starting halted under voice's stop,
     with the board closed before the microphone on every way out:

     ```mermaid
     flowchart LR
         Mic["Microphone.read: AudioFrame"] --> Rec["SpeechRecognizer.accept"]
         Rec -- "Transcript" --> Listener["VoiceListener: VoiceSettings.intent_of"]
         Listener -- "a stop word, any confidence" --> Halt["post VoiceHalt, then drive.halt()"]
         Listener -- "lag, lost audio, an error, no frame: the first of a run" --> Fault["post VoiceFault, then drive.halt()"]
         Listener -- "final, confident: Heard" --> Inbox["Inbox"]
         Log["SoundLog: when the robot sounded"] -. "own_sound: all but a stop has no intent" .-> Listener
         Halt --> Inbox
         Fault --> Inbox
         Inbox -- "drained each tick" --> Source["VoiceSource: lease, resume, lights"]
         Source --> Arbiter["ArbiterStep: holds, drive"]
         Arbiter --> Runner["run_robot: the drive and the lights"]
     ```

     **Moved out of `rl-navigation` (before any release; the
     maintainer, 2026-12-03):** the move trigger (its first module that is not a range sensor, or its first binding
     extra, `gpio`) was met by the planned LEDs and GPIO backend, so `hardware` is the distribution `rl-hardware` and
     every module moved with it, so that its dependency on `sim` and `stats` points the one way.
   - `rl_ros` (the distribution `rl-ros`, which requires `rl-navigation`) is the ROS 2 nodes' logic, written so it
     runs and is tested without ROS: `messages` holds frozen float64 dataclasses shaped like the messages (`Scan`,
     `Odom`, `Goal`, `GridCells`); `convert` turns them into the library's arrays and back (`sensor_from_scan`, whose
     mounts wrap as `lidar()`'s do; `readings_from_scan`, REP 117's ranges to NaN; `wheel_travel_from_odometry` and
     `OdomIntegrator`, inverses of each other on the simulator's odometry model; `compose`, `invert`,
     `interpolate_pose`; quaternions, the 6D covariance and `grid_cells`); `navigator_core.NavigatorCore` is the
     navigator node without a clock: one step per scan, odometry paired with the scan by its stamp, a mode chosen
     once (`NavigateMode` on `SlamNavigator` with a `goal_radius`, or `ExploreMode` on `SlamExplorer`, without the
     explorer's last resort unless `last_resort` is set), and stop wins (a watchdog from the last stepped scan's
     receipt, and lost after an odometry jump); `sim_robot.SimRobot` is the simulator as a robot (`Robot` protocol),
     commands in and a scan and odometry out per tick, in `run_episode`'s order. It imports NumPy and the robot side of
     `rl_navigation` only, never Gymnasium, a comparison or a desk tool, and only `rl_ros.nodes` (the navigator and sim
     bridge nodes) may import rclpy, `rcl_interfaces`, `*_msgs` or `tf2_ros` (`tests/test_source_conventions.py`,
     `tests/test_import_footprint.py`).
   - `rl_navigation.gym_env` (`NavigationGymEnv`) is the Gymnasium environment over the simulator, and importing it
     registers `Navigation-v0` and `NavigationContinuous-v0`. It imports Gymnasium and `rl_navigation.sim` only, so
     `import rl_navigation.gym_env; gym.make("NavigationContinuous-v0")` works without the training framework.
   - `rl_navigation.environments` (`NavigationEnv`, a `BaseEnvWrapper`) and `rl_navigation.benchmark` (the two
     challenges) are the framework's layer, as in every other challenge package.

   `rl_navigation/__init__.py` imports nothing, so importing a subpackage loads only what that subpackage needs.
3. **Discrete & Continuous Symmetry**: Shared base interfaces support discrete action selection and continuous
   bounded control (Gaussian policies).
4. **Structured Artifact Scoping**: Generated logs, checkpoints, plots, and videos are partitioned deterministically
   by challenge and algorithm: `<artifact_root>/<challenge>/<agent>/`.
5. **Pure NumPy Neural Foundations**: Neural network architectures and gradient optimizations (Adam, He-init, clipped
   PPO, GAE) are implemented natively in NumPy without heavyweight external frameworks. One `Adam` in
   `rl_core/agents/optim.py` serves the continuous agents and, with `optimizer: adam` in the agent config, REINFORCE,
   Actor-Critic, PPO and DQN, which otherwise use plain SGD. With SGD, `max_grad_norm` clips the global norm of the
   mean gradient through `ClippedSGD`, as Adam's does; without it DQN's SGD clips each gradient element at
   `grad_clip_value`, and the others do not clip. DDPG's two-hidden-layer actor and critic use the shared
   `rl_core/agents/mlp.py` (stateless forward and backward passes over named weights), and every continuous agent
   reads its bounds through `rl_core/agents/bounds.py`. Discrete PPO takes the standard form when its config sets
   `rollout_steps`, `minibatch_size` and `gae_lambda`: it buffers whole episodes until it holds `rollout_steps`
   transitions, computes GAE over them (`rl_core/agents/returns.py`, shared with continuous PPO) and takes
   `ppo_epochs` passes of shuffled `minibatch_size` steps. Without those keys it trains on each episode alone, full
   batch, with return-minus-value advantages. The Trainer calls `update` once per episode by default; PPO returns no
   metrics on the episodes it only stores. With `training.update_every: N` it calls `update` every N steps inside the
   episode instead, with the steps since the last call, and the rest with the step that ends the episode. Only an
   agent that learns from a replay buffer, the continuous Actor-Critic with `n_steps` equal to N, or PPO with
   several training environments (below), accepts that
   (`enable_mid_episode_updates(update_every)`, which `BaseAgent` refuses): DQN and DDPG take `MidEpisodeUpdates` from
   `rl_core/agents/mid_episode.py`, which counts gradient steps over every transition trained on, so
   `updates_per_step: 0.5` still means one step per two transitions with one transition per call. The PyTorch backends
   copy only the actor back to NumPy after an update and the rest before a checkpoint. Both PPO agents keep those
   episodes in one `EpisodeRollout` (`rl_core/agents/rollout.py`), which saves them in checkpoints and restores them
   on load; a rollout still partly filled when training ends is not trained on. Each episode ends its GAE trace, and
   an episode cut by the time limit (or by `max_steps_per_episode`) adds γ·V(next state) to its last reward, so
   CartPole's 500-step limit is not a terminal state. Continuous PPO buffers whole episodes the same way with its own
   `rollout_steps` and applies the same rule; both read it from `episode_end` in `rl_core/agents/returns.py`. The
   discrete Actor-Critic, and the continuous one with `n_steps` 0, apply it only with `bootstrap_truncation: true`
   (default false); REINFORCE has no critic and treats a cut as an end. DQN and
   DDPG store the trainer's `terminated` flag, so they bootstrap through time limits too. The continuous Actor-Critic
   replays each episode in `n_steps` chunks, each with GAE targets bootstrapped from the chunk's next state unless the
   episode truly terminated; with `training.update_every` equal to `n_steps` it trains each chunk as the Trainer hands
   it over instead, so the next is sampled by the updated policy (true A2C). Both continuous Gaussian agents can bound
   their policy mean inside the action bounds (`bounded_mean`: bias + scale·tanh(z)); without it the linear mean head
   can drift past a bound, where every executed action is the same. DDPG explores with Gaussian noise or, with
   `noise_type: ornstein_uhlenbeck`, with the temporally correlated noise of `rl_core/agents/exploration_noise.py`,
   and resets that noise in `end_episode`, which the Trainer calls after every training episode's `update` and before
   any checkpoint save (`BaseAgent.end_episode`, a no-op by default). `update` itself no longer resets it, so an agent
   updated mid-episode keeps its noise process running. TD3 (`TD3Agent`, a `DDPGAgent` subclass) adds a second critic
   and target critic (taking the smaller target), target-policy smoothing noise drawn from its own seed stream, and
   actor and target updates on every `policy_delay`-th gradient step. SAC (`SACAgent`) has twin critics and their
   targets, a squashed Gaussian actor with no target, and a learned temperature `log_ent_coef`, a one-parameter group
   saved with its Adam; its update's noise comes from its own seed stream. All three build on `OffPolicyAgent`
   (`rl_core/agents/off_policy.py`), which holds what a replay-buffer agent for bounded continuous actions shares: the
   common config keys with each class's `DEFAULTS`, the action bounds, the replay buffer, warm-up and `select_action`
   (the subclass supplies `_training_action`), when `update` trains, the critic loss and one step for each critic
   `_critic_names` lists, Polyak averaging and checkpoints, which a file lacking one of the agent's networks fails to
   load ("not a TD3 checkpoint"). It draws no weights: each subclass's `_build_networks` keeps its own draw order.

---

## Component Architecture

The high-level interaction between the training orchestration, environment wrappers, and agent policies is
visualized below. Arrows are imports; a dotted one is a desk tool's (`evaluation`) import that the package's core does
not make. The training package imports no challenge: the challenges registry imports it (budgets and the curriculum),
and the robustness benchmark, which needs both, is the top-level `rl_core.robustness` (in `training/` in 0.1.0,
where the old path now warns). The export's rollout imports the registry's `ChallengeEnv`.

```mermaid
flowchart TD
    subgraph CLI ["Entrypoints (repository root, in no distribution)"]
        Train["train.py"]
        Record["record.py"]
        Export["export.py"]
        Robust["robustness.py"]
        Bench["benchmark.py"]
    end

    subgraph Challenges ["Challenge Layer (rl-challenges; rl_navigation in rl-navigation)"]
        CartPole["rl_cartpole: CartPoleEnv (Discrete)"]
        Pendulum["rl_pendulum: PendulumEnv (Continuous)"]
        Acrobot["rl_acrobot: AcrobotEnv (Discrete)"]
        MountainCar["rl_mountaincar: MountainCarEnv (Discrete and Continuous)"]
        LunarLander["rl_lunarlander: LunarLanderEnv (Discrete and Continuous, Box2D)"]
        BipedalWalker["rl_bipedalwalker: BipedalWalkerEnv (Continuous, Box2D)"]
        InvertedPendulum["rl_invertedpendulum: InvertedPendulumEnv (Single and Double, MuJoCo)"]
        Hopper["rl_hopper: HopperEnv (Continuous, MuJoCo)"]
        HalfCheetah["rl_halfcheetah: HalfCheetahEnv (Continuous, MuJoCo)"]
        Reacher["rl_reacher: ReacherEnv (Continuous, MuJoCo)"]
        Taxi["rl_taxi: TaxiEnv (Discrete, one-hot state, action mask)"]
        Navigation["rl_navigation: NavigationEnv (Discrete and Continuous)"]
    end

    subgraph Libraries ["Libraries in rl-navigation (no rl_core)"]
        NavGym["rl_navigation.gym_env: Navigation-v0, NavigationContinuous-v0 (Gymnasium + sim only)"]
        NavSim["rl_navigation.sim: NumPy simulator (arena, ray casting, sensors, odometry, layouts, World, render)"]
        NavEst["rl_navigation.estimation: EkfLocalizer and MclLocalizer over a RangeMap (NumPy + sim + stats)"]
        NavAvg["rl_navigation.estimation.averages: NaN-on-empty mean and median, sign and McNemar tests, sliding means (NumPy only)"]
        NavCmp["rl_navigation.estimation.comparison: EKF against MCL, report and CLI (desk tool)"]
        NavRuns["rl_navigation.estimation.runs: record_run, scans and true poses with no filter (desk tool)"]
        NavExpCmp["rl_navigation.exploration_comparison: SlamExplorer against the true pose and the true map, report (desk tool)"]
        NavMap["rl_navigation.mapping: log-odds OccupancyGrid, its DistanceField and FrozenGridMap (core: NumPy + sim)"]
        NavSlam["rl_navigation.slam: landmark EKF-SLAM and scan matching (core: NumPy + sim + stats + estimation and mapping cores)"]
        NavPlan["rl_navigation.planning: A*, pure pursuit, Navigator on TrueMap, OnlineMap or OccupancyMap, frontiers, FrontierExplorer (NumPy + sim + mapping)"]
        NavAuto["rl_navigation.autonomy: SlamNavigator, the planner on SLAM's own pose and map, MapNavigator, MCL on a saved map, GoalDrive, their command half, and SlamExplorer, frontier exploration on SLAM (robot cores only)"]
        NavStats["rl_navigation.stats: chi-square and t quantiles, Wilson interval (stdlib only)"]
        NavVideo["rl_navigation.video: VideoWriter, H.264 MP4s frame by frame (NumPy; imageio-ffmpeg at the first frame)"]
    end

    subgraph Ros2 ["rl_ros (rl-ros, requires rl-navigation)"]
        RosNav["rl_ros: messages, convert (NumPy + sim + mapping grid); navigator_core (convert + autonomy + planning); sim_robot (convert + sim)"]
        RosNodes2["rl_ros.nodes: navigator, sim_bridge, conversions, parameters, spin (rl_ros + rclpy, message packages, tf2_ros from apt)"]
        RosBringup["ros2/rl_ros_bringup: ament package, navigator and sim_bridge entry points, sim.launch.py (rl_ros.nodes)"]
    end

    subgraph Hw ["rl_hardware (rl-hardware, requires rl-navigation)"]
        NavHw["rl_hardware: gpio, fake_gpio, range_finder, fake_range_finder, pin_map, orin_nano_pins, led, motors, fake_motors (stdlib); drive (sim); linux_gpio (stdlib + gpiod, extra gpio); spi, fake_spi, motorplate, motorplate_device (stdlib); motor_guardian (stdlib, a child process); linux_spi (stdlib + fcntl); motorplate_sim, wheel_model, values (stdlib); audio.microphone, audio.arecord_microphone (arecord, a child process) and voice: speech, fake_speech, intents, settings, events, listener (stdlib); audio.speaker, audio.fake_speaker (stdlib); audio.clips (NumPy); voice.source (runtime); audio.pcm, audio.virtual_microphone, audio.wav, audio.resample (NumPy); voice.vosk_recognizer (stdlib + vosk, extra voice); voice.cli (NumPy + drive + drive_config + runtime, a fake motor board); motorplate_cli (linux_gpio, extra gpio; NumPy for a simulated spin); cli_args (stdlib); hcsr04_device (NumPy + sim); hcsr04 driver (sim); line_fit (stats); calibration and drive_calibration desk tools (line_fit; drive_calibration also motorplate_sim); drive_config (drive + sim, tomllib); virtual (NumPy + sim + video + mujoco and imageio-ffmpeg, extra virtual; virtual.explore through runtime.explore); runtime (NumPy + the interfaces above); runtime.explore also autonomy + planning"]
    end

    subgraph Core ["rl_core Framework (rl-core)"]
        Trainer["Trainer (training loop & eval)"]
        
        subgraph Agents ["Agent Implementations"]
            BaseAgent["BaseAgent"]
            DiscreteAgents["Discrete: Random, Reinforce, Actor-Critic, PPO, DQN"]
            ContinuousAgents["Continuous: Random, A2C, PPO, DDPG, TD3, SAC"]
        end

        EnvBase["environments: BaseEnvWrapper"]
        Registry["challenges: BenchmarkChallenge, ChallengeEnv, discover_challenges registry"]

        subgraph Utils ["Utility Infrastructure"]
            Config["config.py"]
            Logger["logger.py"]
            Video["video.py"]
            Viz["visualization.py: plots, matplotlib from the plot extra"]
            Smooth["smoothing.py"]
        end

        ExportPkg["export: c_header, json_weights, onnx_model, verify, rollout"]
        RobustMod["robustness: perturbed greedy rows"]
    end

    Train --> Core
    Record --> Core
    Bench --> Core
    Train --> Challenges
    Record --> Challenges
    Export --> Challenges
    Robust --> RobustMod
    Robust --> Challenges
    RobustMod --> Registry
    RobustMod --> Trainer
    Export --> ExportPkg
    ExportPkg --> Agents
    ExportPkg --> Registry
    Bench --> Challenges
    Registry --> Trainer
    Registry --> Agents
    Trainer --> Agents
    Trainer --> Utils
    CartPole --> EnvBase
    Pendulum --> EnvBase
    Acrobot --> EnvBase
    MountainCar --> EnvBase
    LunarLander --> EnvBase
    BipedalWalker --> EnvBase
    InvertedPendulum --> EnvBase
    Hopper --> EnvBase
    HalfCheetah --> EnvBase
    Reacher --> EnvBase
    Taxi --> EnvBase
    Navigation --> EnvBase
    Navigation --> NavGym
    Challenges --> Registry
    NavGym --> NavSim
    NavEst --> NavSim
    NavEst --> NavAvg
    NavEst --> NavStats
    NavCmp --> NavEst
    NavCmp --> NavSim
    NavMap --> NavSim
    NavHw --> NavSim
    RosNav --> NavAuto
    RosNav --> NavSim
    RosNodes2 --> RosNav
    RosBringup --> RosNodes2
    NavHw --> NavVideo
    NavSlam --> NavEst
    NavSlam --> NavMap
    NavSlam --> NavSim
    NavSlam --> NavStats
    NavSlam -. evaluation .-> NavRuns
    NavMap -. evaluation .-> NavRuns
    NavRuns --> NavEst
    NavExpCmp --> NavAuto
    NavExpCmp --> NavMap
    NavExpCmp --> NavAvg
    NavExpCmp --> NavStats
    NavExpCmp --> NavPlan
    NavExpCmp --> NavSim
    NavExpCmp --> NavSlam
```

---

## Agent Class Hierarchy

The agent hierarchy provides clean inheritance across discrete and continuous control paradigms:

```mermaid
classDiagram
    class CheckpointMixin {
        <<abstract>>
        +save(path)
        +load(path)
        +observation_settings
        +record_observation_settings(settings, defaults)
        #_checkpoint_arrays()* dict
        #_load_checkpoint_arrays(data)*
        #_check_checkpoint_arrays(data, path)
        #_extra_checkpoint_state() dict
        #_checkpoint_kind() str
    }

    class BaseAgent {
        <<abstract>>
        +int observation_dim
        +int action_dim
        +dict config
        +select_action(obs, training)
        +select_masked_action(obs, mask, training)
        +update(batch)* dict
        +inference_policy() InferencePolicy
        #_inference_network() InferencePolicy
    }

    class DiscreteSampling {
        +select_action(obs, training) int
        +select_masked_action(obs, mask, training) int
        #_action_probabilities(obs, mask)* ndarray
        #_select_action_from_probs(probs, training) int
    }

    class RandomAgent {
        +select_action(obs, training) int
        +select_masked_action(obs, mask, training) int
        +update(batch) dict
    }

    class ContinuousRandomAgent {
        +ndarray action_low
        +ndarray action_high
        +select_action(obs, training) ndarray
        +update(batch) dict
    }

    class ReinforceAgent {
        #_action_probabilities(obs, mask) ndarray
        +update(batch) dict
    }

    class ActorCriticBase {
        <<abstract>>
        #ndarray _W1, _b1, _W_pi, _b_pi, _W_v, _b_v
        #_action_probabilities(obs, mask) ndarray
        #_bootstrap_cut(batch, rewards) tuple
    }

    class ActorCriticAgent {
        +bool bootstrap_truncation
        +update(batch) dict
    }

    class PPOAgent {
        +float clip_epsilon
        +int ppo_epochs
        +int rollout_steps
        +int minibatch_size
        +float gae_lambda
        +update(batch) dict
    }

    class DQNAgent {
        +ReplayBuffer replay_buffer
        +int anneal_steps
        +bool double_q
        +bool dueling
        +str td_loss
        +float|None huber_delta
        +select_action(obs, training) int
        +select_masked_action(obs, mask, training) int
        +update(batch) dict
    }

    class ContinuousActorCriticBase {
        <<abstract>>
        +ndarray action_low
        +ndarray action_high
        +bool bounded_mean
        #ndarray _W1, _b1, _W_mu, _b_mu, _log_std, _W_v, _b_v
        +forward_actor(obs) tuple
        +forward_critic(obs) float
        +select_action(obs, training) ndarray
        #_add_bootstrap(rewards, bootstrap_obs) ndarray
    }

    class ContinuousActorCriticAgent {
        +bool bootstrap_truncation
        +update(trajectory) dict
    }

    class ContinuousPPOAgent {
        +float clip_ratio
        +int anneal_steps
        +int ppo_epochs
        +update(trajectory) dict
    }

    class TorchOffPolicyAgent {
        <<abstract>>
        +BACKEND = "torch"
        +device, dtype, cuda_graph
        #_train_steps(num_updates) dict
        #_step(kind)
        #_step_kind(gradient_step) str
        #_critics_update(targets) list
    }

    class TorchDDPGAgent {
        #_step(kind)
        #_actor_update() list
    }

    class TorchSACAgent {
        +float ent_coef
        #_step(kind)
        #_sample(obs, eps) tuple
    }

    class TorchTD3Agent {
        #_step(kind)
        #_step_kind(gradient_step) str
    }

    class TD3Agent {
        +BACKENDS = torch: TorchTD3Agent
        +int policy_delay
        #_is_actor_step(gradient_step) bool
        #_step_means(...) dict
    }

    class OffPolicyAgent {
        <<abstract>>
        +ReplayBuffer replay_buffer
        +ndarray action_low
        +ndarray action_high
        +select_action(obs, training) ndarray
        +update(batch) dict
        #_training_action(obs) ndarray
        #_critic_names() tuple
        #_critic_step(obs, actions, targets) dict
        #_train_steps(num_updates) dict
    }

    class SACAgent {
        +BACKENDS = torch: TorchSACAgent
        +bool learns_ent_coef
        +float ent_coef
        +float target_entropy
        #dict _actor, _critic, _critic_2, _target_critic, _target_critic_2, _log_ent_coef
        #_policy(obs, eps) PolicySample
        #_train_steps(num_updates) dict
    }

    class DDPGAgent {
        +BACKENDS = torch: TorchDDPGAgent
        #dict _actor, _critic, _target_actor, _target_critic
        #ExplorationNoise _noise
        #_train_steps(num_updates) dict
    }

    CheckpointMixin <|-- BaseAgent
    BaseAgent <|-- RandomAgent
    BaseAgent <|-- ContinuousRandomAgent
    BaseAgent <|-- ReinforceAgent
    BaseAgent <|-- ActorCriticBase
    DiscreteSampling <|-- ReinforceAgent
    DiscreteSampling <|-- ActorCriticBase
    ActorCriticBase <|-- ActorCriticAgent
    ActorCriticBase <|-- PPOAgent
    BaseAgent <|-- DQNAgent
    BaseAgent <|-- ContinuousActorCriticBase
    ContinuousActorCriticBase <|-- ContinuousActorCriticAgent
    ContinuousActorCriticBase <|-- ContinuousPPOAgent
    BaseAgent <|-- OffPolicyAgent
    OffPolicyAgent <|-- DDPGAgent
    OffPolicyAgent <|-- SACAgent
    OffPolicyAgent <|-- TorchOffPolicyAgent
    TorchOffPolicyAgent <|-- TorchDDPGAgent
    DDPGAgent <|-- TorchDDPGAgent
    DDPGAgent <|-- TD3Agent
    TorchDDPGAgent <|-- TorchTD3Agent
    TD3Agent <|-- TorchTD3Agent
    TorchOffPolicyAgent <|-- TorchSACAgent
    SACAgent <|-- TorchSACAgent
```

`BaseAgent` (`rl_core/agents/base_agent.py`) is the acting and training interface. Its checkpoint half is
`CheckpointMixin` (`rl_core/agents/checkpointing.py`): `save` and `load`, the hooks an agent overrides
(`_checkpoint_arrays`, `_load_checkpoint_arrays`, `_check_checkpoint_arrays`, `_extra_checkpoint_state` and its check
and load, `_checkpoint_kind`), the path rules, the generator and observation-setting entries, and the public
`observation_settings` and `record_observation_settings`. Only `BaseAgent` lists the mixin, so it sits just after
`BaseAgent` in every agent's MRO and every override, a PyTorch backend's included, resolves first; the three key
prefixes (generator, observation, normalisation) and `check_checkpoint_shapes` are still importable from `base_agent`.
REINFORCE and `ActorCriticBase` (the discrete Actor-Critic and PPO) list `DiscreteSampling`
(`rl_core/agents/discrete_sampling.py`) before `BaseAgent`: it acts from the probabilities the agent's
`_action_probabilities(obs, mask)` gives, sampling with `_explore_rng` (`_select_action_from_probs`), for
`select_action` and for `select_masked_action`, which chooses among the legal actions of an environment that reports
`info["action_mask"]` ([How each agent works](docs/agents.md#action-masks)). `BaseAgent.select_masked_action` refuses
masks, so an agent that cannot learn with them never silently ignores them.

Every agent is NumPy by default. `BaseAgent.class_for_config(config)` returns the class to build for the config's
`backend` key (`numpy` when absent): the class itself, or the version its `BACKENDS` names, imported only then.
`BenchmarkChallenge.make_agent` builds through it, so `backend: torch` in a DDPG, TD3 or SAC config builds
`TorchDDPGAgent`, `TorchTD3Agent` or `TorchSACAgent`, which run the gradient steps in PyTorch (`_train_steps`, on the
GPU as a CUDA graph) and keep everything else, acting included, in NumPy. Their checkpoints are the NumPy agent's
format, so either backend loads the other's. Only `rl_core/agents/torch_*.py` import torch; nothing imports them
directly. Inheriting the NumPy agent brings its training maths too: each PyTorch class overrides those methods to
raise (`TorchOffPolicyAgent` the shared critic step, Adam step and Polyak; each subclass its own agent's targets and
losses), since running them would train the NumPy mirror of its weights rather than the device.

`TorchOffPolicyAgent` (`rl_core/agents/torch_off_policy.py`) is everything the three backends share: the device
copies, staging, CUDA-graph capture, the NumPy mirror, checkpoints, and the pieces of a step every agent uses (the
critic step over `_critic_names`, the minimum target Q, the bootstrap, Polyak), each the device form of the
`OffPolicyAgent` method of the same role. It reads its layout from the NumPy agent rather than naming it: the
parameter groups (`_networks`; SAC's `log_ent_coef` is a one-value group, not an MLP), the Adam of each trained group
(`_optimizers_by_net`, which also names the checkpoint's `<net>_adam_*` keys, and whose `max_grad_norm` says whether
the group is clipped, so SAC's temperature never is) and the target pairs (`_target_names`). A NumPy agent that
declares more, as TD3Agent declares a second critic, gets them on the device, in the mirror and in each captured
graph's saved state without a change to the base. A backend is `class TorchX(TorchOffPolicyAgent, X)` (or
`class TorchX(TorchDDPGAgent, X)` for a subclass of DDPG), which `class_for_config` accepts because it subclasses `X`,
and supplies only the device step: `_step` for each kind `_step_kind` names (each kind is its own CUDA graph, so TD3's
critic-only and full steps can both be captured), the inputs a step reads (`_input_shapes`, `_sample_inputs`) and its
metrics (`STEP_METRICS`, `_reduce_metrics`). `TorchTD3Agent(TorchDDPGAgent, TD3Agent)` asks TD3Agent's
`_is_actor_step` for each step's kind, stages the target noise from TD3Agent's generator with each batch, and reduces
its metrics through `_step_means`, so the delay rule and the metric means each have one home.
`TorchSACAgent(TorchOffPolicyAgent, SACAgent)` stages both of SAC's noises from SACAgent's generator the same way, so
float64 training matches the NumPy agent to rounding.
Moving the NumPy maths out of the agent classes instead was considered and rejected on 2026-10-26: it would have left
every one of those names hard-coded in the backend.

---

## Training and Rollout Execution Flow

The sequence diagram illustrates how `Trainer` coordinates episode rollouts, trajectory tracking, gradient updates,
evaluation checkpoints, and video captures. `train.py` and the benchmark give the trainer a separate evaluation
environment (built by the challenge's `make_env`, or `setup_eval_env` in the benchmark) and an evaluation seed from
`rl_core.seeding.eval_seed_for`: evaluation episode i resets that environment with `eval_seed + i`, so every
evaluation in a run plays the same start states and how often a run evaluates does not change its training episodes.
The random agents draw their evaluation actions from a separate generator for the same reason. An agent checkpoint
holds every generator the agent draws from and, for DQN and DDPG, the replay buffer, so a loaded agent continues
exactly as the saved one would have. An agent built by a challenge's `make_agent` also records its environment's
observation settings (`BaseEnvWrapper.observation_settings()`, the keys of `OBSERVATION_DEFAULTS`) with
`BaseAgent.record_observation_settings`; `save` stores them as `observation_setting_<name>` and `load` refuses,
before changing anything, a checkpoint saved with other values. An agent with `normalize_observations: true` keeps
a running mean and variance of its inputs (`rl_core.agents.observation_normalizer.RunningMeanStd`, as SB3's
`VecNormalize`); `Trainer` passes every observation through `BaseAgent.normalize_observation` once, updating the
statistics in training and only reading them in evaluation, and the checkpoint holds them as `obs_norm_*`. For the
replay-buffer agents (DQN, DDPG, TD3, SAC) the trainer's batch also carries `raw_observations` and
`raw_next_observations`: the `ReplayBuffer` holds the agent's statistics, stores the raw observations and normalises
each sampled batch with the statistics as they are then, as SB3 does, so no stored input goes stale. Beside it the
trainer writes `trainer_episode_<n>.npz` (episode and step counts, reward and length histories, the update-metric
window, the evaluation seed, each episode's success when every one is known and, for an environment that implements
`rl_core.environments.ResumableEnv`, its generators) as a `TrainerState` that also records the agent file's SHA-256,
both files through `rl_core.training.checkpoints.write_atomically`; `Trainer.resume` (`train.py --resume`) reads both,
so a resumed run ends exactly as an uninterrupted one. The trainer saves every `save_frequency` episodes and, when
built with `save_final=True` (only `train.py` does; the benchmark, `record.py` and `robustness.py` do not), once after
the last episode (not when that episode was just saved or the call trained none), so the newest checkpoint holds the
final weights; an interrupted or failed run saves no more.
With a curriculum
(`rl_core.training.curriculum.CurriculumScheduler`, built from `environment.curriculum` by `curriculum_from_config` in
`train.py` and through the challenge's `setup_curriculum` in the benchmark), the trainer calls the training
environment's `apply_settings` with the scheduler's settings before each training episode and records the episode's
reward with it after; the trainer file holds the curriculum as JSON, and `resume` refuses a different one and replays
the saved rewards to reach the same difficulty. A curriculum needs the evaluation environment, which stays at the
target. Without an evaluation environment (direct `Trainer` callers and tests) evaluation runs on the training
environment. `record.py` passes its playback environment as the evaluation environment with the same seed, so a
playback shows the training run's evaluation start states.

With `training.num_envs` above 1, `train.py` and the benchmark also build the extra training environments
(`BenchmarkChallenge.make_extra_envs`, each seeded with `rl_core.seeding.env_seed`) and pass them as
`Trainer(..., extra_envs=...)`. The trainer then trains through its lockstep collector over an environment pool
(`rl_core.training.parallel`): one batched `reset` of the environments that may start an episode (the curriculum's
settings first) and one batched `step` of every playing one per vector step. The pool never resets an environment on
its own, so a step's observation is always the true last one of a finished episode, and an environment that has
finished draws nothing more. `training.env_pool` chooses the pool: `InlinePool` (`inline`, the default) steps them one
after another, `ThreadedPool` (`threaded`) at the same time, each in its own thread, for environments whose step waits
on another process; both give the same numbers (`tests/test_env_pool.py`). `Trainer.train` closes the pool however
training ends, which ends its threads before the caller closes the environments (except one in a step that hangs, when
a second Ctrl-C stops the wait). The interface is batched so that
worker processes or a simulator stepping many robots as one array could implement it. Without `update_every` each
finished episode goes to the agent's `update` as one batch; with it, every `update_every` vector steps the trainer hands
every environment's steps of that window to `BaseAgent.update_segments` in one call (one segment per environment
and episode, cut where the episode or the window ended). The continuous Actor-Critic makes one A2C step over the
window; PPO (`rl_core.agents.rollout.RolloutWindows`) buffers the window and trains only at the end of a call, its
rollouts whole windows. Episodes are recorded in finish order. The agent opts in through
`BaseAgent.enable_parallel_envs(num_envs, update_every)`, which REINFORCE, both Actor-Critics, PPO (only with
`update_every`, `rollout_steps` a multiple of `update_every × num_envs`) and the random agents accept and the
replay-buffer agents refuse. The trainer file saves every environment's generators (environment i's under `env<i>_`
keys) and `num_envs`, written only above 1; with one environment training uses the single-environment loop and
writes the same files as before.

`Trainer._run_episode` returns a frozen `EpisodeResult(reward, length, success)`, and the public
`Trainer.evaluate_episodes` returns a list of them (`evaluate` averages them). An episode's `success` is
`bool(info["is_success"])` from its last step, the Gymnasium and SB3 Monitor convention, or None when that step's `info`
lacks the key. A rate (`trainer.success_rate`) exists only when every episode in its window is known: `evaluate` gains
`success_rate`, the periodic metrics log gains `success_rate` over its 10 episodes, and `train` gains
`final_success_rate` over the last 100. A challenge whose environment never sets the key produces none of these. The
trainer file's optional `episode_successes` key (one bool per episode) is written only when every outcome is known;
an older trainer file loads with its earlier episodes unknown, but code from before the key refuses a file that has it,
as it does one with `curriculum`. The benchmark's run record gains `eval_success_rate` and `final_success_rate` (over
`--window`) when known, its summary `mean_eval_success_rate` and `mean_final_success_rate` only when every run has them,
and its report an "Eval Success" column only when runs report success. The robustness report gains a "Success" column
likewise; its threshold column is "Reward ≥ <threshold>", a per-episode reward share, not success.

```mermaid
sequenceDiagram
    autonumber
    actor User as User / CLI
    participant Trainer as Trainer
    participant Env as Challenge Env (CartPole, Pendulum, Acrobot, MountainCar)
    participant Agent as Agent (Discrete / Continuous)
    participant Logger as Structured Logger
    participant Disk as Artifact Storage

    User->>Trainer: train()
    loop Episode Loop (1 to num_episodes)
        opt Curriculum
            Trainer->>Env: apply_settings(curriculum.settings())
        end
        Trainer->>Env: reset()
        Env-->>Trainer: obs, info
        loop Step Loop (until done or max_steps)
            Trainer->>Agent: select_action(obs, training=True), or select_masked_action with info's action_mask
            Agent-->>Trainer: action
            Trainer->>Env: step(action)
            Env-->>Trainer: next_obs, reward, terminated, truncated, info
            Trainer->>Trainer: record transition (obs, action, reward, next_obs, done)
        end
        Trainer->>Agent: update(trajectory / batch)
        Agent-->>Trainer: loss_metrics
        opt Curriculum
            Trainer->>Trainer: curriculum.record(episode_reward)
        end
        opt Periodic Evaluation
            Trainer->>Trainer: evaluate(eval_episodes) on the evaluation env, reset(seed=eval_seed + i)
            Trainer->>Logger: log eval stats & rewards
        end
        opt Periodic Checkpoint
            Trainer->>Agent: save(checkpoint_path)
            Agent->>Disk: write agent_episode_<n>.pt
            Trainer->>Disk: write trainer_episode_<n>.npz (counters, histories, env generators)
        end
    end
    opt Final Checkpoint (train.py only, last episode not just saved)
        Trainer->>Disk: write agent_episode_<n>.pt and trainer_episode_<n>.npz
    end
    Trainer-->>User: training_summary_dict
```

---

## Artifact Directory Scoping

To avoid collisions when multiple agents or challenges are evaluated, artifacts are partitioned into structured
challenge and algorithm subdirectories:

```
checkpoints/
├── cartpole/
│   ├── ppo/
│   │   ├── agent_episode_500.pt
│   │   └── trainer_episode_500.npz
│   └── dqn/
└── pendulum/
    ├── ppo/
    │   └── agent_episode_200.pt
    └── actor_critic/

logs/
├── cartpole/
│   └── ppo/
│       ├── rl_cartpole_<timestamp>.log
│       └── metrics_<timestamp>.jsonl
└── pendulum/
    └── ppo/

videos/
├── cartpole/
│   └── ppo/
│       └── cartpole-training-episode-100.mp4
└── pendulum/
    └── ppo/

plots/
├── cartpole/
│   └── ppo/
│       └── training_metrics.png
└── pendulum/
    └── ppo/
```

---

## Extension Guidelines

### Adding a New Challenge

1. Create a new package under `packages/rl-challenges/src/rl_<challenge>/`:
   - `environments/<challenge>_env.py`: the challenge's wrapper, a subclass of
     `rl_core.environments.BaseEnvWrapper`. The base already handles seeding (the constructor seed on the first
     reset only), observation noise, the observation settings (`ObservationOptions`: `frame_stack`, `mask_velocity`,
     `frame_deltas`), episode statistics and `wrap_env`. The
     subclass takes `**observation: Unpack[ObservationOptions]` and passes it to `super().__init__`, lists its
     velocity entries by environment id in `VELOCITY_INDICES` (`mask_velocity` is refused for an id it does not list),
     validates its own settings, calls `_make_env()` (extra keywords go to `gym.make`; for one of Gymnasium's Box2D
     environments, `rl_core.environments.uses_box2d`, it first raises `ImportError` with `BOX2D_INSTALL_HINT`, the
     install steps, where Box2D is missing, so a Box2D wrapper needs no check of its own), and overrides
     `_prepare_action` (action noise) and `_apply_domain_randomization` (per-episode physics, run before the inner
     reset so it sees the new draw); both default to doing nothing. A setting a curriculum may change between
     episodes is listed in `SCHEDULABLE_SETTINGS` (the base lists `obs_noise_std`) and checked in `_checked_setting`,
     which the constructor uses too; `apply_settings` then changes it, all or nothing, if it was
     on at construction (a randomization keeps its parameters and their order of draws). The base's
     `_checked_setting` already checks the shared noise levels, `obs_noise_std` and `action_noise_std` (finite, not
     negative) and `action_noise_prob` (in [0, 1]), for a wrapper that lists them; the subclass handles only its own
     names, such as `domain_randomization`, and passes the rest up. A randomization is checked by
     `rl_core.environments.checked_randomization(value, RANDOMIZABLE_PARAMETERS, bounds)`, which matches names
     case-insensitively against the wrapper's `RANDOMIZABLE_PARAMETERS` (aliases mapped to a canonical name), refuses
     a name given twice, and checks each `[min, max]` against that name's `ParameterBounds` (`low`, `high`,
     `positive`; `POSITIVE` for a physical length, mass or gravity). Pendulum and Navigation use it; CartPole
     still has its own validator.
   - `environments/make_env.py`: `make_env`, an `ENV_DEFAULTS` dict naming each environment setting the challenge
     supports with its default (spreading `rl_core.environments.OBSERVATION_DEFAULTS` into it), and
     `make_env_from_config`, which reads them with `rl_core.utils.read_env_settings`: null takes the
     default, and any other setting given a value is rejected rather than ignored. A wrapper with observation
     settings only builds through `rl_core.environments.env_from_config(wrapper, config, ENV_DEFAULTS)` (Acrobot,
     MountainCar, LunarLander, BipedalWalker, both inverted pendulums, Hopper, HalfCheetah, Reacher, Taxi). Taxi's
     `ENV_DEFAULTS` leaves the observation settings out (its state is fully observed) and adds `action_mask`, which
     hides the environment's `info["action_mask"]` when false. No vectorized factory: `training.num_envs` builds
     several environments (CartPole's and Pendulum's `make_env`, `make_vec_env` and `make_vec_env_from_config`
     were removed in rl-challenges 0.3.0; they have `make_env_from_config` only).
   - `benchmark.py`: a `BenchmarkChallenge` subclass from `rl_core.challenges`, decorated with `@register_challenge`. It
     implements `make_env(env_config, render_mode)` (usually the package's `make_env_from_config`) and lists its agents
     in the class variable `AGENT_CLASSES` (agent type to class). The base class's `supported_agents` and `make_agent`
     read that table and size each agent from the environment's spaces; a challenge overrides only
     `agent_config(agent_config, env)` when its environment adds to the agent's config: a continuous challenge returns
     `with_box_action_bounds(agent_config, env, self.name)` from `rl_core.challenges`, as Pendulum and
     MountainCarContinuous do, to pass on its Box action bounds. The base class builds benchmark runs from these.
     `train.py` and `record.py` pick the challenge whose `name` equals the config's `environment.name` exactly
     (`select_challenge`), or the one `--challenge` names, and build through it, so no script needs an edit. Two
     challenges may share an environment id; the config then needs `--challenge`. One package may hold several
     challenges sharing a wrapper, each with its own `ENV_DEFAULTS`-style table and factory (`rl_mountaincar`,
     `rl_lunarlander` and `rl_navigation`: `make_env_from_config` and `make_continuous_env_from_config`). Declare the
     module as an entry point, the package's one edit outside itself: `rl_<challenge> = "rl_<challenge>.benchmark"`
     under `[project.entry-points."rl_core.challenges"]` in `packages/rl-challenges/pyproject.toml`
     (`test_every_challenge_package_declares_an_entry_point` fails without it), then re-run the editable install, which
     is what writes entry points into the installed metadata. `discover_challenges()` imports every module in that
     group, so the runner needs no edit, and another project (a game) adds a challenge the same way from its own
     `pyproject.toml`. This repository's distributions load first and the rest by distribution and entry name, so a
     plugin cannot take an in-repo key: its clash is recorded as its own failure. A package that fails to import is
     reported with a warning, under its package name, in `run_benchmark`'s unknown-challenge error and at the end of
     `benchmark.py --help`. A challenge's `__init__` must work with no arguments or with `config_dir` alone (the base
     class provides one), and its `key` must not already be registered.
2. Add reference YAML configurations under `configs/<challenge>_<agent>.yaml`.
3. Add corresponding test suites in `tests/test_<challenge>.py`, and the challenge's rows to the per-challenge
   tables in `tests/test_challenge_selection.py` (`EXPECTED_AGENTS`, `ENV_CLASSES`, `CONFIGURED`) and
   `tests/test_committed_configs.py` (`STEP_BUDGETS`); a test there fails while `EXPECTED_AGENTS` or `ENV_CLASSES`
   misses a registered challenge. The seeding, settings and frame-stack tests cover it without an edit, through
   `challenge_env_factories()` in `tests/helpers.py`, which also marks a Box2D environment `needs_box2d`.
4. Add the challenge to the README table (one row, named by its environment id, linking its report) and to
   `README_NAMES` in `tests/test_readme_front_page.py`, which fails while a registered challenge is missing from the
   map or the front page; its row in `docs/results.md` carries the caveats.

### Adding a New Continuous Algorithm

1. Inherit from `ContinuousActorCriticBase` (or `BaseAgent`) in `packages/rl-core/src/rl_core/agents/`.
2. Implement `update(trajectory: list[dict[str, Any]]) -> dict[str, float]` with closed-form or autodiff gradients.
3. Expose the agent in `packages/rl-core/src/rl_core/agents/__init__.py`.
4. Register the agent in the challenge's `AGENT_CLASSES` map.
5. To make it exportable (`export.py`, to C, ONNX or JSON weights), implement `_inference_network()`: its greedy policy
   as an `InferencePolicy` (`rl_core/agents/inference.py`) of dense layers, ReLU between them, and an `argmax`, `clip`
   or `tanh_scale` head. `BaseAgent.inference_policy()` adds the observation normalisation and settings; without the
   method the agent is refused with "has no network to export".
