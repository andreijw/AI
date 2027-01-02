# Changelog

What changed in the framework, newest first, in the style of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
There are no version tags: work merges to `develop`. Each pull request adds its own entry under the day it was
handed off for merge, so it merges complete; sections before 2026-10-21 use the day the pull requests merged (a
month, before October 2026). Each entry is the condensed form of its roadmap item; the full discussion is in the
pull requests and the git history. Open work is in [docs/roadmap.md](docs/roadmap.md).

Results quote the committed config and seeds 1 to 5 unless they say otherwise. They use the 100-episode solve rule
from 2026-10-16; earlier results use the 10-episode rule.
"Solves" is the rolling training average reaching the threshold (475 on CartPole-v1, -200 on Pendulum-v1, -100 on
Acrobot-v1) and
"holds" is the final 100-episode average still at or above it.

## 2027-01-02

### Fixed

- **A restarted base after a long odometry gap is caught as a jump** (`fix/odometry-jump-after-gap`; found in
  `ROS-3` on the Jetson, 2027-01-01). `NavigatorCore`'s jump allowance, `v_max` times the time since the last
  odometry plus `jump_margin`, now caps that time at `scan_timeout + control_period`, the longest the navigator keeps
  a command in force without odometry: 0.25 m after any gap with the defaults, unchanged for gaps under 0.4 s. Before,
  a 6.2 s outage allowed 3.2 m, and the simulated bridge restarted 2.2 m from where it stopped got `exploring` and
  four turn commands before `lost`. `ROS-3` rerun on the Jetson once (2027-01-02): `stale` went straight to `lost`
  2.18 s after the restart, with no command but zero from the watchdog's zero to the end of the run. The docstrings
  say the cap assumes this navigator alone drives the base, so after a long gap `jump_margin` must also cover a real
  base's stopping distance (a new line under "Hardware and ROS 2"'s follow-ups).

## 2027-01-01

### Added

- **The virtual robot's launcher runs a robot's own step and parts** (`feature/virtual-launch`; asked for by a
  downstream robot). `rl_hardware.virtual.launch.launch_robot` takes a function from the virtual robot's hardware and
  its room to an `Assembly` (the bundle with the robot's extra actuators, its own step, whether it has ended) and runs
  it in MuJoCo's viewer, headless or recorded, with key scripts, Reset and Insert posted as events. Before, a robot with
  an actuator or an arbiter of its own had to write that viewer, recording and exit handling again. The command line
  uses the same module, so there is one of each: eleven of its command lines print what they printed before.
  `docs/external-robot-model.md`, section 6, has a complete example, which `tests/test_virtual_launch.py` runs from the
  page. The launcher adds no arbiter and no stop of its own: a robot without a `KeySource` ignores the keys.
  `TESTING.md` `VR-19`.
- **The runners stop a robot's extra actuators** (`feature/stop-extra-actuators`; asked for by R2D2). However a run
  ended, the runners halted the drive, cut the sound and darkened the lights, and left `HardwareBundle.actuators` as
  last commanded: a pan head driven by speed kept turning. An actuator may now meet `Stoppable` (`stop()`), as it may
  meet `Ticked`: it is stopped once, after the last tick and the halt, whether the run ended by `until`, `max_ns`, an
  exception or a signal, and a stop that fails is noted on the run's error. Without `stop()` nothing changes. Out of
  scope: what an actuator does while only the drive is halted (the step's decision), and a watchdog.

### Changed

- **Profile and speed up the code, the tests and CI** (`docs/jetson-timings-2027-01-01` closes the item). A profile
  report, then the maintainer's targets, then the PRs below: the run queue's cancel flake, the faster test fixtures,
  `pytest-xdist` in CI and locally, and two SLAM speed-ups (bucketed ray traversal in the mapping, an incremental
  distance field for scan matching). No test checks anything different, and the golden figures are bit for bit the
  same. Against the targets: CI's Unit Tests median of at most 260 s was met (254 s); the local suite's targets were
  measured per PR on the Windows PC (the fixtures 5.8 % against 7 %), and no combined local figure was taken. Dropped:
  one world pass shared by the frozen-map filters, built and measured on 2027-01-01. Simulating the world is 0.13 s of
  a 17 to 30 s `frozen_map_trial` (the four filters take the rest), so it saved nothing; the patch is kept in
  `~/rl-experiments/frozen-shared/` on the development PC. This PR adds the Jetson's runs by an assistant, with nothing
  else running (the timings on one core, `taskset -c 3`; TESTING.md, 2027-01-01):
  - `SLAM-5` at 2.5 cm: median 20.45 and 20.10 ms on develop before the SLAM PRs, 17.50 and 17.46 ms with the
    bucketed mapping, and 13.20 and 13.18 ms with both (p99 25.7, 21.2 to 21.4 and 18.7 ms). The bar for both, a
    median of at most 23 ms and a p99 of at most 32.9 ms, holds, and so does each PR's own. `FMAP-2` holds at 9.1 to
    9.2 ms (p99 10.6 to 10.8 ms).
  - The exact SLAM golden (`SCAN_SLAM_GOLDEN_EXACT=1`) passes on develop and after each PR. `E-slam`'s one-core
    sliding 10-step p99 on layouts 85000 to 85099 falls from 46.52 to 43.11 and 39.67 ms (worst step 103.9, 101.0 and
    96.6 ms), with completion, collisions and coverage unchanged.
  - 20 runs of `test_frame_stack`'s async vector environment and `test_line_process` under `-n 4` on Linux pass with
    no hang, so a fork in an xdist worker needs no change. The whole suite, with coverage, takes 673 s with `-n 4`
    against 1890.5 s serial (`setup.sh`'s run of the same tree; 10664 passed, 98 skipped either way).
- **The walls item's Jetson timings** (`docs/jetson-timings-2027-01-01`; "The map draws walls a cell too thick"). Walls
  PR 3's paired step-time gate passes: `E-slam`'s sliding 10-step p99 on layouts 12000 to 12099 is 46.59 ms after it
  against 45.72 ms before (1.019 times; bound 1.05), and its worst step 102.7 against 124.7 ms (bound 134.7 ms).
  `PLAN-1b` passes G4 on develop `19413ca` (the worst sliding 10-step p99 is 11.1 ms, the slowest step 62.5 ms), and
  `SLAM-5` and `FMAP-2` pass at 2.5 cm (above).
- **The ROS navigator's map at 2.5 cm** (`docs/ros-map-2-5cm`; "The map draws walls a cell too thick"). On the Jetson,
  `ROS-2`'s explore run on layout 12000 publishes a `/map` of 280 by 280 cells (four times the 5 cm map's), 78.5 KB a
  message, at 0.96 to 0.98 Hz while the map changes: `map_period` (1.0 s) caps it, so the finer map does not raise the
  rate. Exploring completes in 11.7 to 12.3 s (15.4 to 15.6 s on 2026-12-10); the navigator's step time over the first
  100 scans is 30.3 to 32.6 ms median (16.2 to 23.6 ms then), no scan dropped. The walls item's Jetson checks are done.
- **`ROS-2`'s navigate and `ROS-3` at 2.5 cm** (`docs/ros3-2-5cm`). Run twice on the Jetson: navigate reaches the goal
  (the true pose 0.178 m from it); the watchdog's zero comes 0.27 s after the bridge's kill; the bag's replay explores
  and goes `stale` 0.05 s after it ends; a navigator killed with `kill -9` sends nothing and the bridge stops 0.45 s
  after its last command. **Not as expected:** after the bridge's restart the navigator went `exploring` and sent four
  turn commands over 0.29 s before `lost`, since the odometry jump check allows `v_max` times the 6.2 s gap (about
  3.2 m), more than the 2.2 m the reset moved the pose; and on `SIGINT` to the launch's group with the launch handling
  it, as Ctrl-C does, Jazzy's `static_transform_publisher` exits with -2. The note of `ROS-2`'s explore runs above had
  a launch that ignored `SIGINT` (its nodes finished cleanly on the group's signal), so it was not a Ctrl-C; it now
  says so.
- **The virtual robot's exploring clip shows the 2.5 cm map's run** (`docs/virtual-explore-gif`; "The map draws walls a
  cell too thick"). `docs/images/virtual_explore.gif` is remade on the Jetson from seed 1's `--record` run, which now
  ends at 54.6 s (41.4 s on the 5 cm map), so it records 60 s instead of 45 s and the clip has 82 frames instead of 63.
  Its 64 colours are one palette shared by every frame, with Pillow's `optimize`, so it is 467 KB, inside the 600 KiB
  budget (753 KB with a palette a frame, as before). `scripts/doc_media.json` gives the new chain.
- **Lessons in the skills** (`feature/skill-lessons`). `dev-loop`: measure a speed target's share of the workload before
  building it, test a result-preserving speedup against an oracle, and quote paired timings with both statistics; a
  stale `.venv` after a requirements change; dispatch a branch's CI runs one at a time (one runs, one waits, and a newer
  dispatch cancels the waiting one); stacking two open PRs that would conflict; deleting stale remote-tracking refs
  without SSH. `test-crafter`: what pytest-xdist changes for fixtures, ordering and forks, and the cached source
  parsers. `dev-loop` and `experiment-runner` name both machines' cores.
- **Faster test fixtures** (`feature/faster-test-fixtures`; the second PR of "Profile and speed up the code, the tests
  and CI"). The source scans parse and walk each file once per text (`parse_source` and `source_nodes` in
  `tests/helpers.py`, cached on the source text, emptied after each test module); `test_virtual_places`' room 10008 map
  is explored once per session instead of twice (conftest moves one of its tests to the end), and is read-only to the
  tests; `test_import_footprint` imports the robot-side modules one after another in one fresh interpreter instead of
  one each, purging `rl_navigation`, `rl_hardware`, `rl_core` and Gymnasium between modules, so a second offender behind
  a first is still caught (the maintainer's decision, 2027-01-01). Nothing a test checks changed; three self-tests were
  added (10349 passed and 332 skipped, against 10346 and 332). Full suite on the Windows PC, two runs each one after
  another through the run queue: develop 447.7 s and 437.4 s, the branch 418.6 s and 414.7 s, 26 s or 5.8 % faster;
  `test_import_footprint` 32.9 to 17.8 s and `test_source_conventions` 11.3 to 4.8 s (means of the two runs'
  `--durations`). The 7 % local target is for the fixture and SLAM PRs together; CI's figure is judged once
  `--durations=25` is in CI's log.

- **The test suite runs on several cores** (`feature/pytest-xdist`; the last CI PR of "Profile and speed up the code,
  the tests and CI"). `pytest-xdist` 3.9.0 (with `execnet` 2.1.2) is a new dev dependency, pinned in
  `requirements-lock.txt` (the maintainer's decision, 2027-01-01); CI's Unit Tests run `pytest -n auto --durations=25`,
  so every run's log keeps its 25 slowest tests, and `pytest -q -n 4` is the local command (docs/usage.md,
  CONTRIBUTING.md, GEMINI.md, the dev loop's test gate). pytest-cov combines the workers' coverage before
  `--cov-fail-under` applies: 95 % branch coverage, as serial. On the Windows PC, `-n 4` ran the suite in 236.6 s (10357
  passed, 332 skipped) with three other agents' work beside it, against about 415 s serial. No test changed: none writes
  outside its temporary directory or opens a fixed port, and the run queue's tests use their own queue directory.
  conftest's order (native-thread tests, then ONNX, last) holds within each worker, which runs its share in collection
  order, but execnet's receiver thread runs in every worker, so a fork there (the async vector environment of
  `test_frame_stack`, `test_line_process`) is a fork of a threaded process: 20 runs of those tests under `-n 4` on Linux
  are left for the Jetson. On CI (4 workers) the Unit Tests job took 211, 225, 254, 283 and 295 s in five runs one after
  another on the branch (median 254 s, against the 260 s target and a median of 482 s before), and 288 s in a sixth run
  dispatched before them (median of all six 268.5 s); the test step took 184 to 257 s (median 235.5 s), against 445 s
  before.

- **SLAM's mapping traces a long scan's rays in three length buckets** (`feature/slam-bucketed-mapping`; a PR of
  "Profile and speed up the code, the tests and CI"). `OccupancyGrid.update` traces rays padded to the longest of their
  call, so a scan of at least 128 usable rays is now traced in 3 calls of rays of similar length; the occupied and free
  masks are unions over rays, and the rule that a hit wins over a miss runs once, after every bucket, so the map is bit
  for bit the same. A scan of fewer rays (a sonar's, the 64-beam lidar's) stays one call: there three calls cost 1.6 to
  2.3 times one on a 5 cm grid. On `SLAM-5`'s 360-ray scans of the 2.5 cm grid the traversal ran 1.47 times as fast
  (cProfile, seed 1); the grid update's median fell to 0.87 of develop's and the SLAM update's to 0.95, its p99 to 0.82
  (medians of the paired ratios of five interleaved repeats on the quiet Windows PC, seeds 1 to 3; the p99's paired
  ratios ranged from 0.64 to 1.37). Estimates, covariances and maps equal develop's bit for bit on `SLAM-5` seeds 1 to
  3, the exact loop golden and the online-map parity tests. `test_only_a_far_ray_is_traced_a_cell_further` now joins
  every traversal call. The Jetson's `SLAM-5`, `FMAP-2` and one-core `EXPL-2` step-time runs are not made yet.

- **Scan matching patches its distance field instead of rebuilding it** (`feature/slam-incremental-field`; a PR of
  "Profile and speed up the code, the tests and CI"). `DistanceField.updated(before, after)`
  (`rl_navigation.mapping.fields`) recomputes only the cells within the field's reach of a changed cell, in tiles of 2R
  by 2R cells each read R cells beyond it, and copies the rest; the result is a new read-only field, bit for bit
  `DistanceField.from_occupied` of the new mask, and the old field is never written. `ScanMatchingSlam` uses it after
  its first field. Above 256 changed cells (`PATCH_MAX_FLIPS`), or tiles covering more than 30 % of the grid
  (`PATCH_MAX_SHARE`), it rebuilds the whole field. On `SLAM-5`'s 2.5 cm matching grid (280 by 280 cells, reach 8; seeds
  1 to 3, 1,792 field updates) a scan changed a median of 9 cells (p90 18, at most 201) and the tiles covered a median
  8.5 % of the grid; the field took 0.6 to 0.7 ms patched against 1.5 to 1.6 ms rebuilt (medians of two runs), and the
  whole SLAM update fell against develop's in six interleaved repeats on the Windows PC: the median of the six paired
  median ratios 0.78 (0.70 to 0.96), the ratio of the medians 0.88, the ratio of the p99s 0.69, on a noisy machine
  (develop's medians 4.5 to 7.1 ms). Estimates, covariances and maps are bit for bit develop's on six runs (the two
  golden cases, 3a, `SLAM-5` seeds 1 and 2, a 5 cm map). The Jetson's `SLAM-5` and `FMAP-2` runs are not made yet (the
  plan's test of the saving); `test_scan_slam_golden.py` fails its exact mode (`SCAN_SLAM_GOLDEN_EXACT=1`) on the
  Windows PC on develop as on this branch, by at most 9e-16, since it was recorded on the Jetson, so it is judged exact
  there.

### Fixed

- **The run queue's cancel on Windows waits for the job's wrapper** (`fix/run-queue-cancel-wait`; the first PR of
  "Profile and speed up the code, the tests and CI"). A process leaves its Job Object's active count as it starts
  to exit, before its handle is signalled, so `cancel` could read the group empty, mark the job cancelled and free
  its slot while the wrapper still ran; under load `test_cancel_right_after_the_job_starts_stops_it` failed once
  (2026-12-31). The Windows `group_alive` now also counts the wrapper while it is still the job's (its pid and
  recorded start time) and alive, so `cancel` kills the wrapper and waits for it. POSIX is unchanged: there the
  wrapper leads the job's process group, which was already counted. A new Windows test makes the Job Object
  always read empty and checks that `cancel` still leaves the wrapper dead; the flaky test and the new one
  passed 35 runs each under load.

## 2026-12-31

### Changed

- **Assistants run the manual viewer steps themselves** (`chore/assistant-viewer-steps`). The `dev-loop` skill's
  new "Manual rows you run yourself" says which parts of a `TESTING.md` row an assistant runs before handing it
  over. Headless steps are always theirs. The virtual robot's viewer steps run on a machine with a display, with the
  key presses and voice as scripts (`--keys`, `--voice`) and `--seconds`, through
  `.claude/skills/dev-loop/scripts/timed_run.py`. That script stamps each output line with the wall time beside the
  robot's virtual time, so pacing is read from the transcript, and at its timeout it stops the whole process tree
  (on Windows a venv's `python.exe` is a launcher). Left to a person: how a run looks, MuJoCo's own panel buttons and
  real hardware. Run this way on Windows: the viewer steps of `VR-7` (41.10 s of the robot's time in 41.10 s of wall
  time), `VR-12`, `VR-13` and `VR-15`, each as expected; the maintainer ran `VR-7`'s and `VR-18`'s. Two new roadmap
  items: "Profile and speed up the code, the tests and CI", which holds the first timings, and "A live microphone
  for the virtual robot, on Windows too".
- **SLAM's map is the 2.5 cm grid** (`feature/map-wall-fine-slam`; PR 3 of 3 of "The map draws walls a cell too
  thick"). `ScanMatchSettings` defaults to `resolution=0.025` and `match_subdivision=1`, where they were 0.05 and 2: the
  grid the front end has matched on since 2026-12-17 is now the map itself, so every pose is as before and the update
  maps one grid instead of two. The planner still plans on its 5 cm view of it (PR 2, `planning_resolution_for`;
  `SlamController` builds its box on that resolution) and maps are still scored on the 5 cm grid by area (PR 1). A saved
  map from the virtual robot is 280 by 280 cells at 0.025 m (format 1 unchanged; `MAX_CELLS`, 2048 squared, is 51 m
  at 2.5 cm); `scripts/exploration_figures.py` stops the frontiers figure at step 41, and the three exploration
  figures were remade. **Tuning results** (Windows; a frozen copy of `develop` at a0ed204 against this branch):
  `E-slam` reached coverage 0.99 on 191 of the 200 tuning layouts 12000 to 12199 against 176 (15 gained, none
  dropped), with `seen_not_free` averaging 0.00224 against 0.00500, no collision and no lost run, but its least
  clearance fell from 0.164 to 0.123 m; `E-truepose` 194 against 188; `E-oracle` identical on 200 of 200; `E-big` 179
  against 147 (37 gained, 5 dropped); `E-edge` 10 of 12 against 12 (cases 6 and 7 fall below 0.99). The virtual robot's
  tuning rooms 10000 to 10047 reached 0.99 in 47 of 48 against 44, `seen_not_free` 0.00249 against 0.00468, with no
  contact. `FMAP-1` on tuning seeds 1 to 50: RMSE 16.2 mm against 17.7 (360 beams), 12.9 against 14.6 (64 beams) and
  14.1 against 15.5 (30 % dropout), none lost; on the 10 m rows the excess over the true pose rose, +2.5 to +2.8 mm
  (360 beams) and +3.7 to +6.2 mm with a NEES ratio of 2.08 to 2.57 (64 beams, lost 10 to 8), inside the registered
  bounds (+11.4 mm and 3.68). `E-slam`'s tour is longer: median 11.35 to 11.98 m, its time ratio to `E-oracle` 1.423
  to 1.456 (the gate is 1.472). Step time on a contended Windows machine: `E-slam`'s mean 10.89 ms against 9.79
  (pooled 10-step p99 31.3 against 23.1 ms, worst step 361 against 156 ms), the paired 10-step p99 ratio 1.067;
  `E-truepose` 7.32 against 4.12 ms and `E-big` 31.7 against 26.9 ms. The planner's view (`subcell_gaps` and
  `block_view`) adds about 0.86 ms a step and mapping one grid instead of two saves about 1.0 ms, yet the step is
  about 1.1 ms slower in all. Seed 1's virtual exploration (`VR-5`) ends at 54.6 s against 41.4 s. **Judged runs**
  (2027-01-01, frozen clone of 017be6a, with the gates the maintainer registered that day; TESTING.md `EXPL-2`,
  `VR-6`, `FMAP-1`): `EXPL-2` on layouts 86000 to 86499 passes 10 of 12 gates: 500 of 500 complete, no collision,
  least clearance 0.131 m (bound 0.11), 486 layouts at coverage 0.99 (bound 467; develop 454), `seen_not_free` mean
  0.0023 against develop's 0.0049; the time ratio to `E-oracle` fails at 1.5643, as written down, and the distance
  ratio fails at 1.5025 against 1.461, which was not expected (develop's `E-slam` on the same layouts 1.4214; the
  branch's tour longer on 279 of 500, median ratio 1.012). `VR-6` on rooms 92000 to 92099 passes 4 of 4 (coverage
  0.99 in 95 of 100, at the bound; pose RMSE p95 38.3 mm). `FMAP-1` on seeds 451 to 500 passes every gate of `360`,
  `64`, `drop30` and `big360`; `big64` fails its NEES ratio (6.71 against 3.68), as written down, and passes its
  excess (+10.4 mm against +11.4). `docs/benchmarks/exploration_results.md` and `virtual_exploration_results.md` are
  the judged runs' reports. The Jetson timings are not run. Tests 10352 passed, 332 skipped.
- **The planner's 5 cm view of a finer map** (`feature/map-wall-planning-view`; PR 2 of 3 of "The map draws walls a
  cell too thick"). `OccupancyMap` takes a `planning_resolution`: on a grid k times finer the planner plans on blocks
  of k by k cells (`rl_navigation.planning.block_view`: a block is observed if any cell is, with its largest
  log-odds), and `rl_navigation.planning.from_subcells` blocks a planning cell whose centre comes within the
  inflation of an obstacle cell's own fine square, so the configuration space follows the finer walls.
  `SlamNavigator` and `MapNavigator` plan at `PLANNING_RESOLUTION` (5 cm) on any grid that nests in it
  (`planning_resolution_for`), and `SlamNavigator.build` refuses an arena that is not whole planning cells. On a
  5 cm grid today's stencil still runs (k = 1; `from_subcells` matches it bit for bit at k = 1 over the inflations
  tested), so nothing changes on `develop` until PR 3 moves SLAM's map to 2.5 cm. Tests 10345 passed, 332 skipped,
  and 1 run-queue cancel test failed under the suite's load and passes alone; 21 of 21 mutations killed.
- **Maps scored on the 5 cm grid by area** (`feature/map-wall-thickness`; PR 1 of 3 of "The map draws walls a cell
  too thick"). Every desk scorer now scores a map against the true map on one 5 cm grid,
  `rl_navigation.mapping.evaluation.SCORE_RESOLUTION`, whatever the map's own resolution: a map k times finer is
  scored by area (`subdivision` gives k and refuses a grid that does not nest in the 5 cm one, `refine` splits a mask
  k by k), so the coverage region and every map figure stay comparable when PR 3 moves SLAM's map to 2.5 cm.
  `OccupancyMap.grid_window_state` reads the SLAM grid itself, beside `window_state` for the planner (the same cells
  until PR 2), and the scorers, `scripts/exploration_figures.py` and the recording inset read it.
  `score_scan_slam` rebuilds its map at `SCORE_RESOLUTION`, so `SLAM-4`'s registered map gates keep measuring a 5 cm
  map. `map_scores` refuses a region that is not on the arena's frame. No figure changes on `develop`, where every
  map is 5 cm; tests 10227 passed, 332 skipped, and 21 of 22 mutations killed (the survivor checks the frame on rows
  only, which the region's construction makes near-equivalent).

## 2026-12-25

### Added

- **Audio out, the core** (`feature/audio-out`; PR 1 of 3 of "Audio out"). A runtime step plays a sound with
  `Outputs(sound=clip)` and cuts it with `Outputs(sound=Silence())`; `None` leaves the current one alone. The runner's
  `rl_hardware.runtime.SoundPlayer` advances it each tick and cuts it however the run ends, and every way a sound ends
  closes its window in `HardwareBundle.sound_log` (`rl_hardware.audio.speaker.SoundLog`, a 500 ms tail by default),
  which PR 2's echo gate will read. A speaker's failure is counted in `RunReport.sound_failures` and warned about once,
  never ending the run or halting the robot; a speaker still playing 1 s past its clip is stopped and counted. The
  arbiter merges `sound` (the later source wins); the executive's SAFE state drops it. `rl_hardware.audio.clips` makes
  clips from samples, from WAV files (resampled to the speaker's rate at load) and from tones; `Speaker.play` refuses
  a clip at another rate. `HardwareBundle` gains `speaker`, `microphone` and `sound_log`, and the virtual robot's bundle
  holds a recording `FakeSpeaker`. No new dependency; no real speaker backend yet (the roadmap item
  stays open; packages/rl-hardware/CHANGELOG.md).
- **Audio out, the echo gate** (`feature/audio-echo-gate`; PR 2 of 3 of "Audio out"). The voice listener no longer
  acts on the robot's own sounds: given `own_sound=bundle.sound_log.covers`, a final transcript that is not a stop,
  whose words ended while the robot was sounding or within the sound log's 500 ms tail, is posted as `Heard` with no
  intent and the reason "heard while the robot was playing a sound" (`rl_hardware.voice.listener.OWN_SOUND`). The gate
  judges the transcript's `speech_end_ns`, not when the recogniser returned it (0.7 to 1.0 s later with Vosk), and
  falls back to its `timestamp_ns`. A stop word always counts, so a robot phrase that holds one halts it; without
  `own_sound` nothing is gated. The virtual robot's `--voice` passes its bundle's log; a voice-script line has no
  speech end, so it is judged at its time. Manual check `TESTING.md` `VR-17`. No real speaker backend yet (PR 3).
- **Following a simulated person** (`feature/camera-perception`; PR 1 of 4 of "Camera perception"). A camera's
  sightings are plain data: `rl_hardware.perception.detection.Detection` (label, bearing, range, capture time,
  confidence), read through a `DetectionReader` in `HardwareBundle.detectors` into `Sensors.detections`.
  `rl_hardware.runtime.follow` tracks one target in the robot's odometry frame, placing each sighting with the pose at
  its capture time, and follows it with a P law that never reverses: `FollowingStep` wraps a SLAM session, a map
  session or an idle body, and `FollowTask` ends "no target seen", "target lost" (3 s unseen) or "camera stopped",
  the robot stopped and the task list going on, or at a 600 s cap (the maintainer's decisions, 2026-12-25: follow
  distance 1 m, never nearer than 0.6 m, top speed 0.3 m/s). On the virtual robot, `--follow --person X,Y` walks a
  person along a route, seen by a simulated camera (62° field of view, 6 m, 10 fps, 100 ms latency, noise and
  dropouts, walls blocking the view) on its own seeded stream; `person` and `person_` are reserved names in a robot
  model. On the fixed seed the robot stayed within [0.6, 1.85] m on 100 % of 248 ticks (mean 1.04 m, closest
  0.78 m); over seeds 0 to 19, alone and over SLAM, 40 of 40 runs stayed in that band on every tick, with no contact
  and SLAM never lost (an assistant's run, not a benchmark). `--explore --follow` usually ended "no target seen" (the
  roadmap item, Open) until the entry below. Manual check `TESTING.md` `VR-18`. No new dependency; no real camera yet.
- **The simulated person waits for the follow** (`feature/follow-walk-start`; a follow-up to "Following a simulated
  person", the maintainer's decision, 2026-12-25). The virtual robot's person now starts walking 2 s after the follow
  task starts, not 2 s into the run (`rl_hardware.virtual.person.WalkingPerson.start_walking`, set once, and
  `StartsTheWalk`, the task wrapper that sets it), so after `--explore` the robot finds a person whose route starts
  in view: `--explore --follow --seed 2 --person 2.6,0.8 --person 2.4,2.6` explored to 30.7 s, then kept the person
  within [0.6, 1.85] m on 100 % of 292 ticks (mean 1.01 m, closest 0.92 m); the old timing ends "no target seen" on
  that route. A person out of view when the follow starts is still never seen, since the follow does not search (the
  roadmap item, Open). `--follow` alone is unchanged. Simulation only; nothing changes on a real robot.
- **Audio out, the real speaker; the item completes** (`feature/audio-aplay`; PR 3 of 3 of "Audio out", after the core
  and the echo gate above). `rl_hardware.audio.aplay_speaker.AplaySpeaker` plays on Linux through `aplay`, mirroring the
  `arecord` microphone with no new dependency (the maintainer's decision, 2026-12-25: `aplay` only): one `aplay` process
  a clip, fed through a non-blocking pipe, so `play` and `stop` never wait on the device; opening plays 10 ms of
  silence, so a missing or busy device fails before the run, and a device that cannot play the clip's rate and would
  play at another ("rate is not accurate", a `hw:` device) is refused, so use `plughw:CARD,DEV`; a cut kills the process
  and waits at most 20 ms. `poll()` reports playing while an `aplay` it cut is unreaped, one that could not be killed
  included: the runner's `SoundPlayer` keeps the sound log open while a stopped speaker still plays, so the echo gate
  covers it, and counts one failure if it still plays 1 s after the cut; at 4 such processes `play()` refuses rather
  than start more. The ALSA helpers both devices share moved to `rl_hardware.audio.alsa`, and a device name must now be
  a standard ALSA one (`default`, `sysdefault`, `hw`, `plughw`, `dmix`, `dsnoop` or `front`, with plain arguments such
  as `plughw:CARD=Device,DEV=0`), for the microphone too: ALSA's `file` and `tee` plugins run a command or write a file
  named in a device string, so a custom `.asoundrc` name is refused (security review, 2026-12-25). A robot passes its
  speaker as `HardwareBundle(speaker=AplaySpeaker(...))`; nothing in the library assembles a real robot. Manual check
  `TESTING.md` `AUD-1`, not run yet: nothing has played on a real speaker. "Audio out" leaves the roadmap; its
  follow-ups (running `AUD-1`, `list_playback_devices()`, a cut `aplay` that never ends, custom device names) are "Audio
  out follow-ups".
- **Learning pages for the robot** (`feature/learn-robot`; PR A of three). A new section of the learning track,
  `docs/learn/robot/`, after the navigation track: [the virtual robot](docs/learn/robot/virtual-robot.md), [the runtime
  and the arbiter](docs/learn/robot/runtime.md), [stopping](docs/learn/robot/stopping.md), [behaviour: places, routes
  and tasks](docs/learn/robot/behaviour.md) and [voice](docs/learn/robot/voice.md), with the echo gate. They teach the
  why, the trade-offs and the dated lessons, and link `docs/usage.md` and ARCHITECTURE.md for commands and orders. Two
  new GIFs, made from `--record` runs in `virtual_explore.gif`'s format (427x240, a frame shown for 333 ms; these two in
  real time, every 10th frame, where the explore clip runs at twice it; the maintainer's decision, 2026-12-25):
  `virtual_arbiter.gif` (`VR-12`'s explore run: voice, the keys and the explorer share the drive; 439,494 B) and
  `virtual_route.gif` (a saved map's `dock`, then "robot go home"; 320,570 B); the media now take 4,754,067 B of the 6
  MiB budget. `docs/learn/README.md` gains the section, the `virtual` extra and seven glossary terms (tick, robot step,
  arbiter, lease, task, leg, echo gate). The `dev-loop`, `doc-sync` and `pr-reviewer` skills now make a learning page,
  and a video where there is something to watch, part of every new capability's own PR (the maintainer's decision,
  2026-12-25). Pages on sound and on following come in their own PRs.
- **The learning page on following** (`feature/learn-following`; PR B2 of the robot learning pages, after the entry
  above). [Following a person](docs/learn/robot/following.md): detections as plain data, the tracker in the odometry
  frame, latency compensation, the gates, the follow law and its lag, the endings, and what is simulation only. A new
  GIF, `virtual_follow.gif` (`VR-18`'s first command recorded, every 15th frame, 1.5 times real time; 356,128 B); the
  media now take 5,110,195 B of the 6 MiB budget. The learning path, `docs/navigation.md`, GEMINI.md and doc-sync's
  table name the page.
- **The learning page on sound** (`feature/learn-sound`; PR B1 of the robot learning pages, the last, after the
  entries above). [Sound](docs/learn/robot/sound.md): clips made before the run, the speaker seam and its fake, the
  player advanced once a tick, one `aplay` process per clip with a non-blocking pipe and bounded cuts, ALSA device names
  as configuration, and the sound log the echo gate reads, with a sequence diagram; no video, since sound cannot be
  shown. The real speaker is still untested on hardware (`AUD-1`). The learning path, the glossary's echo gate, voice's
  closing note and doc-sync's table name the page, and `VR-17` no longer says there is no speaker backend.

### Changed

- **`rl-core` 0.3.2, `rl-navigation` 0.3.2, `rl-challenges` 0.3.2 and `rl-hardware` 0.3.0: versions, notes and install
  URLs** (`chore/release-2026-12-25`; the maintainer's choice of versions and of all four). `rl-core` 0.3.2 names the
  program a `JsonLineProcess` cannot start on Windows too; `rl-navigation` 0.3.2 adds saved maps and the localize loop
  on them (`SavedMap`, `MapNavigator`, `GoalDrive`, `reanchor`); `rl-challenges` 0.3.2 adds Reacher-v5; `rl-hardware`
  0.3.0 brings the command arbiter, voice through it, maps across sessions, audio out and following a simulated person.
  `rl-hardware` now requires `rl-navigation~=0.3.2`, so `rl-navigation` is released first; `rl-ros` is not released:
  its `~=0.3.0` admits 0.3.2. Reacher's checkpoint, `seed1-reacher-sac.pt`, goes up with `rl-challenges` 0.3.2 if it
  is attached to the draft before it is published.
- **The explorer's small pockets: closed with the diagnosis** (`feature/explorer-pockets`; roadmap item "The explorer
  leaves small pockets never seen", added 2026-12-17). The cause is the map's 5 cm wall quantisation, not a frontier
  threshold: a cell a ray hits is mapped wholly occupied and the planner inflates from the cell's square, so a neck
  with 0.126 to 0.175 m of true clearance at its centre closes on the map. By the end of a run the pocket behind it
  has a frontier only for the last resort's search at the robot's radius alone, which refuses an unknown region under
  `last_resort_area` (1.5 m²); the frontiers bordering the pockets were found 8 to 62 times during exploration and
  chosen up to 15 times, receding into the neck.
  - **Where the misses are** (tuning layouts 12000 to 12099, develop 6cfcf9b): `E-truepose` reaches coverage 0.99 on
    91 and `E-slam` on 87 (85 when the item was written). On the 9 true-pose misses, 1498 of the 1755 uncovered cells
    (85.4 %) were never seen: 965 in 12 pockets reachable only at the radius, 527 in 2 not reachable even at it, 6 in
    view gaps. On 12038, 12061, 12084 and 12091 more than 1 % of the region is mapped occupied on `E-slam` (84 to 181
    cells, against 17 to 45 on the true pose), so `E-slam` cannot pass 96 of 100 by seeing pockets: those walls are
    the grid's quantisation plus SLAM's pose error.
  - **Lowering the area** (tuning only, not judged): at 1.0 or 0.75 m² `E-slam` gains one layout (12015), and
    `E-truepose` one and five, with an `E-slam` time ratio to `E-oracle` of 1.434 and 1.499 (`EXPL-2`'s bound is 1.472,
    and the judged base sits about 0.09 above the tuning base); at 0.75 the unknown regions behind the pockets of 12080
    and 12085 (0.70 to 0.77 m²) straddle the threshold, so a few cells of map noise decide. At 0.5 m² or below it gains
    4 to 7 layouts but collides on 12011 in a squeeze (least clearance 0.100 m). The other variants probed either
    collided (the area counted only where passable, +4 to +7 on `E-slam`; nearby radius-only frontiers taken first
    within 1.5 m, -1), gained at most one layout (radius-only frontiers within 2 m with a small area, +1; gain without
    the unknown next to occupied cells, none), or gained 3 or 4 on `E-slam` at a time ratio of 1.50 to 1.55 (the same
    with an extent rule; nearby radius-only frontiers taken first within 2 m).
  - **Looking into a pocket from outside also failed**: driving to a reachable pose that sees into it, in the last
    resort only, gained 4 on `E-slam` (12008, 12015, 12080, 12085) but collided 4 times (least clearance 0.101 m outside
    a squeeze) at a time ratio of 1.85; only about 60 % of the pockets' cells are visible from a reachable pose even in
    an idealised count, and the ray cast cannot tell a pocket from an obstacle's inside.
  - **The virtual robot** (tuning rooms 10000 to 10047): 44 of 48 reach 0.99, and 1918 of the 2142 uncovered cells
    (90 %) are mapped occupied, not unseen; turning the runtime's last resort on changes no run. `VR-6`'s judged rooms
    were not diagnosed.
  - **The maintainer's decisions** (2026-12-25): close the item with the diagnosis, radius-only pockets staying a known
    limit; `VR-6`'s miss, wall blur on the tuning rooms, moves to the new roadmap item "The map draws walls a cell too
    thick"; the runtime's last resort stays off.
  - **Landed**: `exploration_comparison.map_scores` splits what coverage misses into `never_seen` and `seen_not_free`,
    shares of the region that add up to one minus coverage, reported only as a column of both exploration reports
    (records written before load with the split as NaN; packages/rl-navigation/CHANGELOG.md).
  - **Not run**: no judged run; `last_resort_area` and the explorer's tour are unchanged, and layouts 12100 to 12199,
    86000 to 86499 and 87000 to 87499 stay unread.

## 2026-12-24

### Added

- **Tasks by voice and named places on the virtual robot** (`feature/voice-tasks`; PR 6 of 6, which completes the
  "Behaviour layer": a task executive under the command arbiter, routes on a saved map, one SLAM session with legs,
  Reset and exploring again, and now tasks by voice). With `--explore` or `--map` and `--voice FILE`, "robot go to
  <place>", "robot go home" (or "go to start") and "robot explore" (or "explore again") replace the running task, the
  rest of the list following it; a stop still wins, a task heard under voice's stop or a failed leg's halt waiting
  there until "robot resume" (or Home for the halt). The phrases are commands only when a task list listens
  (`VoiceSettings(places=...)`), so the robot's `listen` grammar is unchanged; a place name no one gave is no command.
  The executive's `event_tasks` functions now return an order, `Append`, `Replace` or `Refused` (recorded as a
  `Refusal`, printed as `explore refused exploring again: an exploration is running or waiting`, so Insert during an
  exploration is now recorded, not dropped); `Executive.replace` reports the running task `REPLACED` and inserts the
  new one in the next slot; the function per event type decides, and the executive knows nothing of priority.
  `runtime.explore.explore_order` and `slam_leg`, `runtime.localize.go_to_order`, `virtual.voice.voice_tasks`; voice's
  source records a task as `task  handed to the task list`. Place names voice can take are words of the letters a to
  z, with no stop word, `unk`, `home` or `start`, none two alike (`voice.settings.place_name_problem`); command words
  and the wake word may name a place. `--place NAME=X,Y[,THETA]` now works with `--explore` alone, for `--go-to NAME`
  and voice; `NAME=here` still needs `--save-map`, and a `--place` voice cannot take is refused with `--voice` (exit
  2), a saved map's left out of voice with a note. A voice script's last phrase holds a headless `--explore` or `--map`
  run open to the tick after it is acted on (a `--map` run now waits for a key script's last key too); the closing
  line is the last go-to that started, and exit 0 means every go-to not replaced reached its place. The maintainer's
  decisions (2026-12-24): a voice task replaces the running one; the phrases go to a place, go home and explore (no
  "remember"); places from the command line; the virtual robot only. Seed 1, headless, `--place desk=4.3,3.95 --go-to
  desk` with "robot explore" at 10 s (refused: exploring), "robot go to garage" at 11 s (no command) and "robot go
  home" at 12 s: the exploration replaced at 12.0 s (120 steps), the start reached at 18.20 s (63 steps), the desk at
  22.10 s (39 steps), 0.19 m from it by the true pose, exit 0; with "robot go to desk" at 45 s and no `--go-to`, the
  exploration completes at 41.10 s (412 steps) and the desk is reached at 51.00 s (61 steps), 0.07 m from it; on room
  10008's saved map, "robot go home" at 5 s replaces the leg to `dock` and reaches the start at 10.70 s (58 steps),
  0.04 m from it, and "robot explore" is refused (`no SLAM session: explore needs --explore`). `TESTING.md` `VR-16`
  (its viewer step run by the maintainer on 2026-12-25, with the same task lines at the same times). Left open,
  moved from the roadmap item to the items they belong to: the drive's return after a reflex (the sonar reflex,
  "Hardware and ROS 2"), an e-stop's own hold (the same follow-ups), and a bound on the `Inbox` once events have
  priorities ("Hardware and ROS 2").
- **Reset and exploring again** (`feature/slam-reset`; PR 5b of the "Behaviour layer", which completes PR 5). With
  `--explore`, the viewer's Reset tells SLAM the robot stands at its start pose again
  (`rl_hardware.runtime.events.AtStart`, posted from `VirtualRobot.on_reset`): the session re-anchors there
  (`ScanMatchingSlam.reanchor`, `SlamNavigator.reanchor`: the map kept, a lost robot found again with a fresh lost
  count, the plan redone) and drops the travel from before; the exploration or leg running goes on from the start,
  and once the executive's list has ended an exploration is added and starts at once on the map so far. The new Insert
  key (`ExploreAgain`) adds an exploration without moving the robot, after the rest, unless one is running or waiting.
  Neither lifts a halt. The executive gains `append`, `remaining` and `event_tasks` (an event's type to what it adds;
  `runtime.explore.exploring_events`), and an ended list runs again from an appended task; `SlamSession.explore` is now
  acted on in the session's next step, after its events, so a Reset and an exploration on one tick explore from the
  start. Key scripts gain `reset` and `explore`, and a headless `--explore` run with a key script ends no earlier
  than the tick after its last key; its closing line gives the latest exploration's own end (VR-12's explore run now
  prints 41.1 s, where it printed the run's end, 41.5 s). A map is not saved once SLAM has lost the robot, even after a
  Reset found it again (`SlamSession.lost_once`), and a route's closing distance is where the route stopped, not where
  the keys drove on to. Seed 1, headless: a Reset at 45 s, after the exploration completed at 41.10 s
  (412 steps), explores again and completes at 45.20 s in 3 steps; a Reset at 20 s carries the exploration on to
  44.40 s (445 steps); on room 10008 a Reset at 56 s, during the first leg, still reaches the centre (61.10 s) and the
  start (66.90 s, 0.04 m from it by the true pose). `TESTING.md` `VR-15`. Voice's phrase for exploring again waits
  for PR 6.
- **One SLAM session: explore, then go to poses and back to the start** (`feature/slam-session`; PR 5a of the
  "Behaviour layer"). `--explore` now runs one SLAM for the whole run (`rl_hardware.runtime.explore.SlamSession`): it
  explores first, then keeps mapping and tracking the robot, through the drive's stop, the keys' driving and halted
  ticks alike (`SteeringStep(perceive=)` hands a halted tick's scan to SLAM, as `SlamNavigator.perceive(halted=True)`,
  after which the pose-jump replan measures from the pose last commanded from, so motion while halted adds up).
  `--explore --go-to X,Y[,THETA] ... --go-to start` then drives to each pose in turn on the map SLAM has built, as tasks
  after the exploration's
  (`slam_legs`, `GoToTask` over the session's `goals`), arriving within 0.2 m of SLAM's estimate (`go_to(goal_radius=)`
  on `GoalDrive` and `SlamNavigator`); `start` is the room's start pose and is reserved as a place name. A timed-out
  exploration still runs the legs (`TaskResult.goes_on`), a lost one skips them and asks for `(0, 0)` without a halt;
  a leg fails when the map refuses its pose at its start, when SLAM loses the robot, after 300 s of running time, or
  when no path is found for longer than a rescan turn (32 steps), and a failed leg halts the drive and skips the rest
  (exit 5): the halt is now each task's (`Task.halt_on_failure`), not the executive's. `--place NAME=here` is SLAM's
  pose when the map is saved, so the stale-`here` refusal and the roll-out to rest (`REST_SPEED`, `roll_out`,
  `at_rest`, `travel_since_rest`, `rest_pose`, `HERE_STALE_TRAVEL`, `ROLL_OUT_LIMIT`) are removed;
  `virtual.explore.exploring_step` is now `exploring_session`. The maintainer's decisions (2026-12-24): SLAM for the
  whole run; a failed exploration asks for `(0, 0)`, no halt; a timed-out one still runs the legs; in PR 5b, the
  viewer's Reset re-anchors SLAM and carries exploring on when it had ended, and a continue command does the same
  without moving the robot. Measured on ten rooms (seeds 10000 to 10009, each explored, then sent to a free place near
  its middle and back to the start in the same session): 10 of 10 explored, 20 of 20 legs reached, every run ending
  0.04 to 0.06 m from the start by the simulator's pose. `VR-5`'s and `VR-10`'s outputs are unchanged; `VR-12`'s
  exploration, whose second of voice's stop SLAM now maps, ends at 41.5 s after 401 steps (was 39.1 s, 380). `VR-14`
  in TESTING.md, the explore-and-go route (its viewer step not run yet).
- **The task executive, and routes on a saved map** (`feature/task-executive`; PR 4 of the "Behaviour layer").
  `rl_hardware.runtime.executive.Executive` runs a list of tasks in order over one body, the step that drives, stepped
  once every tick; each task is a goal over it (`start`, `poll`, `abandon`) with a timeout on running time, the ticks
  that start with the drive not halted, so a stop pauses the task and its timeout and the resume carries on. Each task's
  end is printed as `<t> s <source> task <n> of <count> (<name>) <end>: <reason>`. `--explore` runs as one task
  (`runtime.explore.ExploreTask`, a backstop timeout of twice the explorer's budget), printing `explore task 1 of 1
  (room) succeeded: complete (412 steps)` before its usual line; a timed-out or lost exploration still ends asking for
  `(0, 0)`, as before. `--go-to` is repeatable: `--map FILE.npz --go-to A --go-to B` is a route on one localization
  (`runtime.localize.MapSession`, its legs `GoToTask`), every place checked before the robot moves (a refused place
  exits with 5 at once). A leg that ends lost, without a path or after 300 s of running time (`GO_TO_TIMEOUT_NS`,
  replacing the 3000-step `GO_TO_MAX_STEPS`) halts the drive once, held as the go-to's stop until the keys' Home or
  voice's resume, and the rest of the route is skipped. `GoTo`, `go_to_step` and `virtual.localize.Timed` are removed.
  The maintainer's decisions (2026-12-24): the executive plus routes in this PR; the halt for go-to legs only,
  exploring's safe state left to PR 5; a stop pauses the running task. Measured on ten rooms (seeds 10000 to 10009, each
  explored and saved with `dock=here`, then the route dock, a point near the room's centre, dock): every leg of all 10
  reached its place (30 of 30), the last ending 0.03 to 0.13 m from dock by the simulator's pose. `VR-10`'s two sessions
  are unchanged but for the task lines (`5.20 s go_to task 1 of 1 (dock) succeeded: reached (53 steps)`, 0.07 m).
  `VR-13` in TESTING.md, a route and a failed leg's halt (its viewer step not run yet).
- **Voice on the virtual robot's command line, `--voice FILE`** (`feature/virtual-voice`; PR 3c of the "Behaviour
  layer", which completes PR 3, voice behind the arbiter). `python -m rl_hardware.virtual --voice FILE` plays a voice
  script, one phrase per line as `<seconds> <phrase> [@confidence] [@partial]`, through a scripted recogniser and the
  real `VoiceListener` and `VoiceSource`, so voice shares the robot with the keys and the explorer or a go-to through
  the command arbiter, in every mode but `--check-model` (the viewer, `--headless`, `--keys`, `--demo`, `--record`,
  `--explore`, `--save-map`, `--map --go-to`). A phrase is heard at the first 20 ms frame that ends at or after its time
  and acted on at the next 100 ms tick; a stop halts the drive within its frame. Voice's lines are `listen`'s, shared
  through the new portable `rl_hardware.voice.lines`, and `listen` prints what it printed. The maintainer's decisions
  (2026-12-23): `--voice FILE`; `--headless` with `--explore` or `--map` and `--voice` needs `--seconds`, and a note is
  printed before a run whose script ends with voice's stop holding (only voice lifts it); the sources go keys, voice,
  then the task, so voice wins a same-tick tie with the keys; and a listener error ends a virtual run, closed and
  halted, as an exception to "a run with the keys goes on after a listener error", since in the one-thread wait voice's
  errors cannot be told from the world's (physics, a recording). A silent script prints byte for byte what no `--voice`
  prints (`--demo`, and seed 1's `--explore`) while voice hears every frame; seed 1's `--explore` with `VR-12`'s scripts
  ends `exploration complete at 39.1 s (380 steps)`. `virtual.cli._drive` is now the one caller of `run_arbitrated`, and
  a caller's source may not be named `voice`. A script is refused (exit status 2) with a phrase that would be acted on
  after the run's last tick (one in the last 100 ms before `--seconds`) or a line that repeats an option. `VR-12` in
  TESTING.md (its viewer steps not run yet).

## 2026-12-23

### Changed

- **Voice drives only through the command arbiter; `VoiceDispatcher` is removed** (`feature/voice-listen-runtime`; PR
  3b-2 of the "Behaviour layer"; breaking, rl-hardware 0.3.0). `python -m rl_hardware.voice listen` now runs on
  `run_robot` at a 50 ms tick, with voice as `VoiceSource` at user priority in an `ArbiterStep` and `VoiceListener` on
  its own thread (`start_listening`), so only the runner commands the drive. It prints voice's lines, the arbiter's
  decisions, a reopened microphone and the duties, and at the end the ticks, the longest tick and the overruns. With
  `--drive` it starts on voice's own stop (`voice stop accepted: halted`), which only "robot resume" lifts. The run ends
  when the listener's thread does (the maintainer's decision, 2026-12-23), and the listener's error then ends the tool:
  a microphone failure exits 1 as before, Ctrl-C 130. A drive watchdog under 100 ms (two ticks) is refused in a dry run
  too, and a listener that will not end exits 1. A hung recogniser stops the wheels within 200 to 400 ms of the hang in
  the tests' fakes (234 to 266 ms measured). Breaking: `rl_hardware.voice.dispatcher` (`VoiceDispatcher` and its
  `listen`) is removed, `VoiceSettings` and `MAX_LEASE_NS` move to `rl_hardware.voice.settings`, and `Action` and
  `VoiceEvent` to `rl_hardware.voice.events`; the migration is in `packages/rl-hardware/CHANGELOG.md`. `VOICE-1` is
  retired for `VOICE-1b`. Not run here: `VOICE-4`, `VOICE-5` and the Linux-only microphone tests.
- **Stops and the drive between sources at the same priority** (`feature/arbiter-runtime-fixes`; PR 3a of the "Behaviour
  layer", the runtime's part before voice goes behind the arbiter). The runner reads the sensors, then the drive's halt
  latch, then drains the `Inbox`, so a source that halts the drive itself and posts its stop first (as voice will) has
  the stop arrive on the halt's tick: a keys Home on that tick no longer lifts it as a halt nobody ordered, which a
  probe showed letting the explorer drive 100 ms after a spoken stop. A halt first seen on a stop's tick belongs to that
  stop. At equal priority a source that lost the drive to a peer's new command needs a new command of its own to take it
  back, so a voice move's leftover lease no longer drives again after the keys let go; a bystander that never held the
  drive, and a holder that changed its command on the tick it lost, keep their claim. A stop repeated while it holds and
  the drive is halted is recorded once; `rl_hardware.runtime.arbiter.decision_line` formats the arbiter's lines. The
  maintainer's decisions, 2026-12-23. Seed 1's `--explore` and the `--demo` print the same lines as before.
- **The plain viewer runs on the robot runtime behind the command arbiter** (`feature/plain-viewer-runtime`; PR 2 of
  the "Behaviour layer"). `python -m rl_hardware.virtual` without `--explore` now runs the viewer's keys as the
  arbiter's user source through `run_virtual` on `SimHardware` at the runtime's 100 ms tick
  (`rl_hardware.virtual.cli.run_arbitrated`), the path `--explore` and the robot already take, and prints the
  arbiter's decisions. On purpose (the maintainer's decisions, 2026-12-23): End blinks the LED and no longer stops
  the robot; a sonar line comes every 300 ms, the first at 0.20 s; keys are read at the next tick (within about
  150 ms); a timed run ends halted up to 100 ms before `--seconds` and the world runs on to it, so a recording has
  `--seconds` times `--fps` frames (up to 3 more frames for `--explore --seconds`); a `--drive-config` whose watchdog
  is under 200 ms is refused in every mode (`rl_hardware.runtime.check_watchdog`, two ticks). Breaking:
  `rl_hardware.virtual.cli.Teleop`, `cli.run` and `SONAR_PERIOD_NS` are removed. The demo's timeline moves by at most
  20 ms and it ends 5.2 mm from where it did (Windows); seed 1's `--explore` still ends
  `exploration complete at 41.4 s (412 steps)`.

### Added

- **Voice through the command arbiter, beside the dispatcher** (`feature/voice-listener`; PR 3b-1 of the "Behaviour
  layer", additive: `VoiceDispatcher` stays until 3b-2). `rl_hardware.voice.listener.VoiceListener` turns transcripts
  into typed events (`VoiceHalt`, `VoiceFault`, `Heard`, `Listened`, `ListenFailed`) posted to the runner's `Inbox`, and
  halts the drive itself on a stop word after posting it, so the stop never waits for a tick; `start_listening` runs it
  on a daemon thread that owns the microphone, with a watch thread beside it, and `listening_world` and
  `listening_clock` listen in the runner's wait on the virtual robot and in tests. `VoiceSource` is a runtime step that
  owns voice's lease, resume and light and asks the arbiter for the drive at user priority. The maintainer's rule for
  voice failures (2026-12-23): a spoken stop is voice's hold, which the keys cannot lift; a failure (recognition more
  than 250 ms behind, lost audio, no frame done within 250 ms, a listener error) halts once and is held as the drive's,
  so the keys' Home lifts it; a run of failures halts once, and the listener counts as recovered only after 1 s of
  frames heard whole and in time; a resume or move heard while it fails or recovers has no intent; voice's own "robot
  resume" lifts a failure halt once voice has recovered; a failure that starts while the keys drive halts them once; a
  `ListenFailed` does not end the run (a run with voice alone passes `until=lambda: not listening.alive`). A recogniser
  that hangs during a forward lease at 0.2 m/s on the virtual robot moves it 0.073 m after the hang, within the computed
  0.070 m (250 ms stale, one 50 ms tick, the ramp at the test robot's 2 m/s²) plus a 5 mm margin. `VOICE-1b` in
  TESTING.md.
- **Maps across sessions, PR 3: named places and the two-session check** (`feature/named-places`; PR 4 of 4, which
  completes "Maps and named places across sessions"). `--explore --save-map FILE --place NAME=X,Y[,THETA]`, or
  `NAME=here`, saves named places in the map's frame with the map, each checked before the file is written: a place off
  the map, unobserved, occupied, too close for the footprint or with no path from where the robot stands is refused with
  exit status 4 and no file. `here` is where the robot came to rest after exploring; it is refused as stale once either
  wheel has turned more than 0.05 m since rest, or rolled more than 0.20 m from the end of the exploration to rest
  (`ROLL_OUT_LIMIT`, the drive's stopping distance plus 0.05 m: the dev team's bound, for the maintainer to confirm).
  `--map FILE --go-to NAME` localizes with `MapNavigator` behind the arbiter in a second session and drives to the place
  (`rl_hardware.runtime.localize.go_to_step`, `rl_hardware.virtual.localize`): exit status 0 when it is reached, 5 when
  lost, refused or with no path, 2 for an unknown name; `--start-error DX,DY,DTHETA` tells it a start that far wrong.
  The settings the navigation steps share moved to `rl_hardware.runtime.navigation`. On rooms 10000 to 10009, each
  saving `dock=here` and going back to it in a second session: 10 of 10 reached, 0.04 to 0.14 m from the place, with no
  contact; 10 of 10 wrong rooms (the next seed) lost with 0.0 m moved; 9 of 9 1 m start errors lost before moving. With
  no keys pressed, no room of 10000 to 10047 had its `here` refused as stale, and of 65 maps 3 had it refused at save
  time on Windows (10018, 10020 and 10021: too close or no path; where a long exploration ends differs between
  machines). `tests/test_virtual_places.py` runs the two-session check on room 10008 in CI's Virtual Robot job. The
  maintainer's decisions (2026-12-22, amended 2026-12-23): the lost check is accepted when, from the true start on rooms
  10000 to 10047 with noise independent of the mapping run, it reports no false lost and no contact; every wrong-room
  start is lost before any motion over 0.05 m; every 1 m start error is lost, or settles within 0.1 m of the true pose,
  before any motion over 0.05 m; a kidnap is lost within 10 updates; a `here` the map cannot reach is reported at save
  time; and the navigation-task modules in `rl_hardware/runtime` may import `rl_navigation.autonomy`, `planning` and
  `mapping.saved_map`. Left open: `SlamNavigator.go_to` refuses an unobserved goal, which a navigate mode on SLAM may
  need (the "Behaviour layer").

- **Maps across sessions, PR 2b: the localize mode** (`feature/map-navigator`; PR 3 of 4 of "Maps and named places
  across sessions"). `rl_navigation.autonomy.MapNavigator` runs MCL on a `FrozenGridMap` of a `SavedMap` and drives
  with the same `GoalDrive` as `SlamNavigator`, planning with the cells no scan reached blocked (`OccupancyMap`'s new
  `unknown_blocked`). Its `LocalizationCheck` trusts the estimate only while the scan agrees with the map: the robot
  stands still until 3 updates in a row explain at least 95 % of the scan's beams, is lost if that has not happened
  within 50 updates, and is lost once driving after 5 updates in a row under 85 % or an estimate jump past the
  follower's window plus 0.3 m; lost is latched. `GoalDrive` and `SlamNavigator` gain `go_to` (with
  `place_problem`, which refuses a place off the map, unobserved, occupied or too close for the footprint) and
  `status`; `LostDetector` moves to `autonomy.lost`, with its old import paths kept. The maintainer's acceptance rule
  (2026-12-22, amended 2026-12-23) holds on the virtual robot, rooms 10000 to 10047 with noise independent of the
  mapping run: from the true start no false lost and no contact in 48 runs (142 of 144 goals reached; two "here"
  goals were unreachable or too close on the saved map); a wrong room lost in 48 of 48 at the 50th update with
  0.0 m moved; a start told 1 m wrong lost in 46 of 47 without moving, and in room 10039 settled 0.068 m from the
  true pose with 0.0 m moved, which the amended rule accepts (the check cannot tell a recovered pose from a
  look-alike, so a symmetric room is not covered). In the navigation simulator a kidnapped robot was lost within 5
  updates in 48 of 48, and on 20 10 m layouts 79 of 80 goals were reached with no lost and no collision.

### Fixed

- **CI's Virtual Robot job runs every test that needs MuJoCo** (`fix/ci-virtual-tests`). The job named four test
  files, so `tests/test_virtual_explore.py`, `tests/test_virtual_save_map.py`, `tests/test_runtime_sim.py` and
  `tests/test_evaluate_virtual_explorer.py`, whose tests need MuJoCo and skip in Unit Tests, had never run in CI. It
  now runs `tests/test_virtual_*.py`, `tests/test_runtime_sim.py` and `tests/test_evaluate_virtual_explorer.py`, and
  `test_ci_policy.test_the_virtual_robot_job_runs_every_test_file_that_needs_mujoco` fails if a test file that
  imports `needs_mujoco` is left out. The job stays a non-required check.

## 2026-12-22

### Added

- **Maps across sessions, PR 1: map persistence** (`feature/saved-maps`; PR 1 of 4 of "Maps and named places across
  sessions"). `rl_navigation.mapping.SavedMap` saves a SLAM grid to a `.npz` file and loads it in a later session.
  Format version 1 holds the log-odds, the observed mask, the resolution, origin and log-odds model, the planning box,
  named places and a JSON meta. Any other file is refused as a `MapFileError`, and nothing is unpickled or inflated
  past its cap (2048 x 2048 cells, 1000 places; a member compressed other than stored or deflated is refused
  unopened, since bzip2 and lzma inflate past any cap before Python trims them). A save never overwrites an existing
  file unless asked to. `python -m rl_hardware.virtual --explore --save-map FILE.npz` saves the explored map; a run
  that lost the robot saves none and exits with 4. Seed 1, headless: `exploration complete at 41.4 s`, a 140 x 140
  grid at 0.05 m in a 5.3 kB file. `OccupancyGrid` takes an `observed` mask, `grid_window` moves to `mapping.grid`,
  and `OccupancyMap` gains `box`.
- **The command arbiter; the arrow keys drive during `--explore`** (`feature/command-arbiter`; PR 1 of the
  "Behaviour layer"). `rl_hardware.runtime.arbiter.ArbiterStep` puts several step sources on one drive with the
  priority stop > reflex > user > autonomy. A stop wins on its tick and holds until its own source or a higher one
  resumes (the maintainer's decision, 2026-12-22); a refused resume still withdraws its own source's stop, so two
  stops of one rank are lifted one by one. A halt the arbiter did not order, even on the tick of a source's stop,
  holds as the drive's own, ranked as autonomy. A source holds the drive while it keeps asking for it; at equal
  priority the drive changes hands only when a source starts asking or changes its command; every refusal is
  recorded with its reason. In `--explore` the keys (`rl_hardware.virtual.keys.KeySource`, user) take the drive from
  the explorer and hand it back at zero (the maintainer's decision, 2026-12-22), and who has the drive is printed as
  it changes. `--keys` works with `--explore`; with `--headless` it needs `--seconds`. Seed 1 still ends
  `exploration complete at 41.4 s (412 steps)`; with a 4 s takeover by the keys it ends at 49.6 s (493 steps) without
  touching the room (one seed). The maintainer ran the viewer part of `VR-5` on Windows on 2026-12-22.
- **The robot runtime's step contract and runners** (`feature/robot-runtime`; PR 1 of 3 of "Robot runtime").
  `rl_hardware.runtime` gives a robot one clock-free step, `step(now_ns, sensors) -> outputs`, that runs unchanged on
  the virtual robot and on the robot. `Sensors` carries a new scan, wheel travel, the range finders read this tick,
  the drive's halt latch and `events` posted from other threads through a thread-safe `Inbox`; `Outputs` carries halt,
  resume and a command, applied in that order (a halt wins over a resume in the same tick), and lights and actuators
  by name. `HardwareBundle` holds the drive and whatever else a robot has: an output for a part it lacks is dropped,
  counted and warned about once. `PatternPlayer` advances an LED pattern each tick without blocking or a thread, on
  the schedule `Led.play` keeps (`Pattern.step_at`, now shared by both). `run_virtual` runs on a `VirtualClock`
  world and `run_robot` on the wall clock under `MOTOR_SIGNALS` (Ctrl-Z ends the run rather than suspending it):
  deadlines stay on a start-anchored grid, a late tick is reported and the missed deadlines skipped, never run twice,
  and on every exit the drive is halted and every light goes dark (the maintainer's decisions, 2026-12-22).
  `Reader` moved from `rl_hardware.virtual.explore` and `LightsLike` from `rl_hardware.voice.dispatcher` (both
  still import them). The runtime core loads no SLAM, planner or virtual robot (`tests/test_import_footprint.py`).
  The robot's run is `TESTING.md` `RT-1`, not run yet. `SimHardware` and `ExploreStep` are PR 2.
- **The robot runtime's exploring step and the virtual robot as its hardware** (`feature/robot-runtime-sim`; PR 2 of
  3 of "Robot runtime"). `rl_hardware.runtime.explore.ExploreStep` explores with `SlamExplorer` built from a
  configured start pose and arena size, not the simulator's truth, and steps it on its own 100 ms grid whatever the
  runner's period: on the first new scan at or after each grid time, with the wheels' travel since its last step
  (halted ticks included); it does not step while the drive is halted, asks for a stop after 300 ms without a scan
  (`scan_timeout`'s value in `rl_ros`) and refuses a watchdog under 200 ms. `rl_hardware.virtual.hardware.SimHardware`
  builds the virtual robot and its `HardwareBundle` from the robot's own `DriveParams` (required, so the drive ramps
  at the robot's `max_accel`), and `VirtualRobot(clock=)` takes a `PacedClock`. On layout seed 10007 (one seed) the
  virtual robot explores to `complete` under `run_virtual` at a `max_accel` of 0.25 m/s² without touching the room
  (`tests/test_runtime_sim.py`); a constant-command step under `run_robot` on the robot's clock ends at the same pose
  as under `run_virtual`. `runtime/explore.py` joins `virtual/explore.py` as the modules of `rl_hardware` that may
  import `rl_navigation.autonomy` and `planning` (the maintainer's decision, 2026-12-22). `--explore` moves onto it in
  PR 3.
- **The run queue on Windows** (`feature/run-queue-windows`, stacked on `feature/windows-simulators`; completes
  "Windows development"). `.claude/skills/experiment-runner/scripts/run_queue.py` runs on Windows with the standard
  library only: `LockFileEx` locks, process identity by `OpenProcess`, `WaitForSingleObject` and `GetProcessTimes`,
  and a named Job Object per job (`Local\rl-queue-<id>`) as its process group, kept open by the worker, the wrapper
  and the job's own process (a job's name vanishes with its last handle even while members run); the worker and the
  wrapper start on the base interpreter, since a venv's `python.exe` is a launcher that wraps its child in a job of
  its own. On both platforms records are read under the queue lock, a record Windows holds busy is retried and never
  quarantined, and job ids are made under the lock after the newest one (Windows' clock ticks every 2 to 15 ms, so
  two submits in one tick could start out of order). A cancel on Windows is a hard stop with no grace period, the
  queue serves one logon session, and its records rely on the profile folder's permissions (the maintainer's
  decisions, 2026-12-22). `tests/test_run_queue.py` runs on Windows (87 passed, 5 skipped
  there; the POSIX-signal tests marked) and on CI's Linux runner as before.
- **Box2D and MuJoCo in the Windows setup, and worktree venvs on Windows** (`feature/windows-simulators`; the first of
  two pull requests of "Windows development"). `.\setup.ps1` installs the extras of `setup.sh`'s cpu profile but the
  Linux-only `voice`: `box2d` and `mujoco` (`rl-challenges`) and `virtual` (`rl-hardware`). It builds `box2d-py` from
  source with `swig` and the MSVC C++ build tools: where `vswhere` finds no C++ toolset it goes on without Box2D and
  says so in its summary, and with a toolset a failed build stops it (the maintainer's decision, 2026-12-22).
  `tests/test_setup_scripts.py` fails if the two scripts' extras part. `scripts/worktree_venv.sh` finds a Windows
  venv's `Scripts/python.exe`, compares paths in the form `git worktree list` prints, and names a main `.venv` with no
  setuptools; its functions are tested through Git Bash (`tests/test_worktree_venv.py`, `TESTING.md` `ENV-10`).
  Measured on the maintainer's Windows 11 PC: `box2d-py` builds in 14 s; a fresh `.\setup.ps1` took 87 s; the full
  suite went from 8,481 passed and 609 skipped to 8,719 passed and 389 skipped, 0 failed (with this PR's 18 new tests).

### Changed

- **Maps across sessions, PR 2a: `GoalDrive`** (`feature/goal-drive`; a pure refactor before PR 2b's localize mode).
  The command half of `SlamNavigator` (the `Navigator`, the replan after a pose jump and the arrival latch) moves
  into `rl_navigation.autonomy.GoalDrive` (`autonomy.driving`), so a loop on another estimate, such as a localizer
  on a loaded map, can reuse it; `LostDetector.record(ok)` gives the lost rule an update's outcome. `SlamNavigator`'s
  public API is unchanged. A characterisation test, committed first, pins every command of `SlamExplorer` on three
  tuning layouts and of `SlamNavigator` on two (`tests/data/slam_navigation_characterisation.npz`, at rtol 1e-12);
  the refactor reproduces them bit for bit on Windows, and seed 1's `--explore --headless` still ends
  `exploration complete at 41.4 s (412 steps)`.
- **`--explore` runs on the robot runtime; `Explorer` is gone** (`feature/robot-runtime-explore`; PR 3 of 3,
  completes "Robot runtime"). `python -m rl_hardware.virtual --explore` and `evaluate_virtual_explorer.py` run
  `ExploreStep` on `SimHardware` with `run_virtual`, told the room's start pose and size rather than the robot's true
  pose, so the virtual robot explores with the step a robot runs. As planned, a late step is skipped to the 100 ms
  grid rather than caught up, the viewer's keys reach the step through an `Inbox` as `Sensors.events`
  (`rl_hardware.virtual.explore.KeyedStep`), and the robot drives on while the LED blinks (it stopped for the
  pattern). Each tick reads one sonar in turn, and a sonar line is printed once all have been read (every 300 ms).
  Seed 1 now ends `exploration complete at 41.4 s (412 steps)` (was 37.0 s, 368 steps; `TESTING.md` `VR-5`). On the
  tuning rooms 10000 to 10047 (one run each, against `develop` at f6b638e): 48 of 48 complete and no contact with
  both, coverage 0.99 in 44 against 45 (rooms cross the line both ways), pose RMSE mean 17.2 mm against 17.8 and p95
  33.4 mm against 30.9 (worse in 23 rooms, better in 25). The evaluator now scores each step against the true pose
  at its scan (`ScanPoses`): the runner reads a sonar between the scan and the step, and scoring the pose at the step
  read 2.8 mm worse on average. `VR-6`'s judged numbers were measured on `Explorer` and are not rerun. `Explorer`,
  `explorer_for`, `slam_steering` and `CommandSource` are removed; `slam_map` moved to
  `rl_hardware.runtime.explore`, so `rl_hardware.virtual.explore` no longer imports `rl_navigation.autonomy` or
  `planning` and `runtime/explore.py` is the one exception to that boundary. The explore clip
  (`docs/images/virtual_explore.gif`) is remade from the new run. `VR-7` (a paced explore in the viewer) is new, not
  run yet.

### Fixed

- **The virtual robot's viewer Reset** (`fix/viewer-reset`). Simulation -> Reset in `python -m rl_hardware.virtual`
  put the robot at the room's corner, where the model's base sits, and zeroed its wheel angles, a false backward
  roll for the encoders. `VirtualRobot` now makes its start pose the model's own (`model.qpos0`) and keeps its wheel
  angles across a reset, so the robot is set down at its start and drives on. In `--explore` SLAM is not told of the
  jump: a headless probe (seed 1, a reset at 5, 15 and 30 s) ended `exploration complete` at 6.1, 18.6 and 30.5 s,
  against 41.4 s without one, on a wrong map; `VR-5` records it as a known limit.

## 2026-12-21

### Fixed

- **The test suite passes on Windows, and the tools it covers run there** (`fix/windows-test-suite`, stacked on
  `fix/windows-signals`). Measured on Windows 11, Python 3.12.10, one run from PowerShell: 111 failed, 8,365 passed
  before; 0 failed, 8,481 passed, 609 skipped after. Production fixes: `train.py`, `record.py` and
  `scripts/make_doc_media.py` render headless with SDL's `dummy` driver on Windows (`train.HEADLESS_VIDEO_DRIVER`;
  SDL there has no `offscreen`);
  `compare_planner.py`, `compare_explorer.py` and `evaluate_virtual_explorer.py` record the load average through one
  `run_provenance.load_average()`, `unknown` where the platform has none (Windows had `AttributeError`);
  `benchmark.py`'s default report path uses the platform's separator; `scripts/check_doc_sources.py` names paths with
  `/` everywhere; `scripts/check_doc_links.py --python-blocks` reads Ruff's Windows paths (it found nothing there);
  `JsonLineProcess` names a program it cannot run; the test-crafter's `mutation_check.py` applies a mutation of
  several lines to a CRLF file (it left such files unchanged, so their mutations "survived"); and mypy checks the code
  as Linux code on every machine (`platform = "linux"`), as CI does. Tests: symlink tests skip where symlinks cannot
  be made (`needs_symlinks`: Windows without Developer Mode), the release `publish` tests run Git Bash by its path (a
  bare `bash` is System32's WSL launcher), the plots use Agg (`MPLBACKEND` in `tests/conftest.py`; Tk failed
  intermittently), four copies of a file-listing helper are `files_under` in `tests/helpers.py`, and
  `test_drive.py`'s hung-write test waits for the hung tick's own write (it failed about 1 run in 3 on Windows).
  Redirected output on Windows needs `PYTHONUTF8=1` for reports with `≥` (docs/usage.md, Windows); the three
  comparison scripts and `robustness.py` now write a `--report` file before printing the report, so the file is
  saved even when the printing fails.
- **`rl_hardware.linux_gpio` and the voice and virtual-robot launchers import on Windows** (`fix/windows-signals`).
  `MOTOR_SIGNALS` and `exit_on_signals`' default read SIGHUP, SIGQUIT, SIGTSTP, SIGTTIN and SIGTTOU at import, so
  every module importing `linux_gpio` failed on Windows, and 18 test files could not be collected there (17 through
  `linux_gpio` or a signal named at collection, and `test_arecord_microphone.py`, which imported its
  `needs_audio_device` marker only off Windows). The lists now hold the signals the platform has, Windows' SIGBREAK
  (Ctrl-Break) included; on POSIX they are unchanged, and the new `EXIT_SIGNALS` names the default.
  `MonotonicClock.sleep_ns` now sleeps until its own clock has moved on by the duration: on Windows with Python 3.12
  that clock ticks every 15.6 ms, and a 20 ms sleep read 15.6 ms. Tests that send SIGHUP or use `os.kill` on their
  own process skip on Windows (`needs_posix_signals` in `tests/helpers.py`, which replaces two local `POSIX`
  markers), and the guardian's tests share `needs_linux_guardian`. The full suite on Windows (one run each): `develop`
  18 files not collected, 157 failed, 7,547 passed; this branch none, 111 failed, 8,365 passed. The 111 have other
  causes (pygame's `offscreen` driver, `os.getloadavg`, `\` in paths, symlinks, timing), fixed separately.

### Changed

- **`rl-navigation` 0.3.1 and `rl-hardware` 0.2.0: versions, notes and install URLs**
  (`chore/release-rl-navigation-0.3.1`; the maintainer's choice of versions). `rl-navigation` 0.3.1 makes the 2.5 cm
  matching grid and the 0.999999 match gate the defaults; `rl-hardware` 0.2.0 adds `--explore` on the virtual robot and
  fixes its wheel slip. `rl-hardware` now requires `rl-navigation~=0.3.1` (its encoders call `WheelOdometry.noisy`), so
  `rl-navigation` is released first. `rl-ros` is not released: its `~=0.3.0` admits 0.3.1.
- **Exploration and planning reports rerun with the 0.999999 match gate** (`docs/gate-report-reruns`; the maintainer's
  decision, 2026-12-20). Frozen worktree of 39e1741, clean.
  - `EXPL-2`, judged on layouts 85000 to 85499, never read before (`docs/benchmarks/exploration_results.md`): 9 of 10
    gates pass, as on layouts 83000 to 83499. `E-slam` 500 of 500, no collision, no premature stop, least clearance
    0.143 m outside a squeeze and 0.115 m inside, coverage median 0.9953 (5th percentile 0.9871), occupied precision
    mean 0.9990, distance ratio to `E-oracle` 1.4397 (bound 1.461); the time ratio fails at 1.4906 against 1.472, with
    `E-truepose` at 1.5121. `E-big` (reported only) 500 of 500, no collision, none lost (496 with one collision and
    three lost on 83000 to 83499), mean position RMSE 37.3 mm. One core (`E-slam`, layouts 85000 to 85099, alone on
    the machine): sliding 10-step p99 46.54 ms, worst step 102.0 ms.
  - `PLAN-7` SLAM rows, rerun on layouts 70000 to 70499 (read by the judged run of 2026-12-03, so not a fresh
    judgement; `docs/benchmarks/planning_results.md`), now with the 2.5 cm grid and the new gate: S3c and S4 fail,
    every other gate passes. Position RMSE mean 22.1 to 12.6 mm (`S-slam-c`) and 22.4 to 13.0 mm (`S-slam-d`), 95th
    percentile 32.6 to 26.0 and 33.8 to 26.3 mm, so S5d now passes. S3c 1.031 as before. S4 fails: one core's sliding
    10-step p99 35.36 and 36.33 ms against 22 ms (18.85 and 20.22 ms with the 5 cm grid). The gate adds no work per
    step, so the 2.5 cm grid is the likely cost, not isolated by a run; a new item under the roadmap's Planning
    follow-ups. The discrete row's pose-error tail item is closed.
  - `VR-6` (`docs/benchmarks/virtual_exploration_results.md`) is not rerun: its rooms 90000 to 90099 and 91000 to 91099
    are not run again.

## 2026-12-20

### Added

- **The Reacher-v5 challenge** (`feature/mujoco-reacher`; roadmap "MuJoCo Tasks (Tier 3)", its first arm). Gymnasium's
  MuJoCo two-joint arm brings its fingertip to a target drawn anew each episode: 10 observations, two torques in
  [-1, 1], 50-step episodes that nothing ends early, a reward that charges the distance and the squared torques. New
  package `rl_reacher` in `rl-challenges` (the `mujoco` extra; no new dependency), with random, SAC and TD3 configs:
  NumPy 64x64, rl-zoo's MuJoCo defaults, 150,000 steps. Solved at a 100-episode training average of -5, not
  Gymnasium's -3.75 (the maintainer's decision, fixed before any run): the training average includes exploration,
  which a scripted arm shows costs about 1.4 (-3.58 to -5.00). On seeds 3 to 7 (1 and 2 were a pilot) neither agent
  solves: final training averages -6.08 to -5.40 (SAC) and -6.08 to -5.41 (TD3); greedy evaluation -4.85 to -3.94 and
  -4.96 to -3.79, all at -5 or better, against -11.5 for an arm left still and -42.6 for random torques
  (`docs/benchmarks/reacher_results.md`). `tests/test_mujoco_challenges.py` gains a step-limit table, since Reacher's
  episodes are 50 steps and not 1000.

### Fixed

- **Scan-matching SLAM no longer refuses right matches on long runs** (`fix/slam-match-gate`). The default
  `ScanMatchSettings.gate_quantile` is 0.999999 (was 0.999). The gate is tested at every update, about 1,200 times on a
  10 m layout, so 0.999 refused right matches now and then: after an unusually large odometry heading step the match
  corrected the heading and the gate refused it, the scan was mapped at odometry's heading, and later matches failed
  against the smeared map until `LostDetector` halted the robot. On layouts 81000 to 81499 (`E-big`, read before) 80 of
  500 runs had a refused match, the first one had the better heading than odometry in 76, and 6 runs were lost.
  Confirmed on layouts 84000 to 84499, never read before, criteria written before the runs, old and new gate on the same
  layouts: lost 12 to 0, runs over 0.2 m pose RMSE 4 to 0, coverage under 0.93 7 to 0, coverage of 0.99 342 to 354, RMSE
  p95 81.3 to 77.5 mm, one collision with both (84347, which no gate decision touched). On `E-slam`'s tuning layouts
  12000 to 12199 lost 1 to 0 and RMSE p95 38.4 to 34.5 mm; `SLAM-4` rows c and big64 (tuning seeds 1 to 50) unchanged in
  failures (0 and 1) and lockouts (0). Reported: a heading slip of 0.2 rad that odometry does not see fails 23 of 30
  runs against 28 (0.1 rad: 1 and 1; 0.4 rad: 30 and 30). Tests that pin the 2026-11 recordings keep 0.999
  (`tests.helpers.SCAN_MATCH_3A`). The exploration and planning reports were rerun with it (2026-12-21).

## 2026-12-19

### Changed

- **`rl-core` and `rl-challenges` 0.3.1: versions, notes and install URLs** (`chore/release-0.3.1`). Both only add to
  0.3.0 (the maintainer's choice of version). `rl-challenges` now requires `rl-core~=0.3.1`, since its Taxi needs
  `rl-core`'s action masks, so `rl-core` is released first. The seed-1 checkpoints of the InvertedPendulum,
  InvertedDoublePendulum, Taxi, Hopper and HalfCheetah clips go up with the `rl-challenges` release (`TESTING.md`
  `CI-13`). `rl-navigation`, `rl-hardware` and `rl-ros` are not released.
- **"SLAM accuracy on the virtual robot" is closed with two gates missed** (`docs/slam-media-refresh`; the maintainer's
  decision). The 2.5 cm matching grid (2026-12-16 to 2026-12-18) brought the pose RMSE p95 from 47.2 to 28.4 mm and
  coverage of 0.99 from 89 to 94 of 100 rooms, without meeting the item's criterion. The misses, accepted and not moved:
  `VR-6`'s coverage, 94 of 100 against the 95 registered, and `EXPL-2`'s time ratio to `E-oracle`, 1.4847 against 1.472
  (1.5178 on the true pose). What is left moves to the roadmap item "The explorer leaves small pockets never seen".
- **The exploration images and pages show SLAM's 2.5 cm matching grid** (`docs/slam-media-refresh`). The clip of the
  virtual robot exploring room 1 (`docs/images/virtual_explore.gif`) and the three figures of layout 12000
  (`docs/images/exploration_{frontiers,map,coverage}.png`) are made again with the default of 2026-12-17: room 1 now
  ends at 37.0 s (368 steps; 38.1 s and 379 before). `README.md`, `docs/usage.md` and
  `docs/learn/navigation/exploration.md` now give the judged runs of 2026-12-18 (`EXPL-2` 9 of 10 gates, `VR-6` 3 of 4).

## 2026-12-18

### Added

- **Hopper-v5, the third MuJoCo challenge** (`feature/mujoco-hopper`). The challenge `hopper` (package `rl_hopper`)
  wraps Gymnasium's one-legged hopper (11 observations, three torques in [-1, 1], 1000-step episodes ended early by a
  fall), with `configs/hopper_{sac,td3,default}.yaml`. SAC and TD3 take rl-zoo's Hopper settings (1,000,000 steps,
  10,000 warm-up steps; SAC 256×256, TD3 400×300) and train on the PyTorch backend: in NumPy one SAC gradient step at
  that size takes about 92 ms on the Jetson's CPU, about 26 h a seed (the maintainer's decision). The solve threshold
  is 3800, Gymnasium's `reward_threshold`, as a 100-episode training average, and the configs save every 500 episodes,
  since each checkpoint holds the replay buffer, about 209 MB once full (both the maintainer's decisions). The mujoco
  extra already covered it: no new dependency. `tests/test_invertedpendulum.py` became
  `tests/test_mujoco_challenges.py`, whose tests run on every MuJoCo challenge its tables list. Hopper renders through
  the model's `track` camera, which follows it: Gymnasium 1.4 renders `rgb_array` through a free camera that ignores
  its `trackbodyid`, and the hopper left the picture.
  - Seeds 1 to 5 (`docs/benchmarks/hopper_results.md`): neither SAC nor TD3 reaches 3800 within 1,000,000 steps on any
    seed. Final 100-episode training averages: SAC 2443.2 to 3313.1, TD3 2501.4 to 3487.0; greedy evaluation (10
    episodes) SAC 1180.9 to 3408.9, TD3 826.3 to 3620.8; the random agent 14.9 to 27.7. The prediction written before
    the runs, a greedy evaluation above 1000 on every seed, held on 9 of 10 (TD3 seed 5: 826.3, against a training
    average of 2794.0). 2.5 to 3.3 hours a seed on the GPU, three runs at once.
  - Trained clip on the learn page (`docs/images/hopper_sac.gif`, recipe in `scripts/doc_media.json`): SAC seed 1,
    retrained 2026-12-18 with `train.py` (final 100-episode training average 3313.09, as the benchmark's seed 1). Over
    20 greedy episodes (reset seeds 0 to 19) it scores 3390.68 to 3428.92, every one 1000 steps (clip: seed 4, the
    middle one). `VID-17` played 3 episodes at 3415.0 on average. The checkpoint is not committed: the recipe names
    its release asset, `seed1-hopper-sac.pt`, not yet uploaded.
- **HalfCheetah-v5, the fourth MuJoCo challenge** (`feature/mujoco-halfcheetah`, stacked on `feature/mujoco-hopper`).
  The challenge `halfcheetah` (package `rl_halfcheetah`) wraps Gymnasium's two-legged cheetah (17 observations, six
  torques in [-1, 1], 1000-step episodes that nothing ends early), with `configs/halfcheetah_{sac,td3,default}.yaml`.
  SAC and TD3 take Hopper's settings, which are rl-zoo's own for HalfCheetah, on the PyTorch backend; the solve
  threshold is 4800, Gymnasium's `reward_threshold`, the random baseline runs 100,000 steps (one 100-episode window),
  and the configs save every 500 episodes, as each checkpoint holds about 330 MB of replay buffer (the maintainer's
  decisions). It renders through the model's `track` camera, as Hopper does.
  - Seeds 1 to 5 (`docs/benchmarks/halfcheetah_results.md`): SAC and TD3 solve and hold on 5 of 5, reaching 4800 at
    142,000 to 171,000 steps (SAC) and 135,000 to 174,000 (TD3). Final 100-episode training averages: SAC 8281.7 to
    11282.5, TD3 6571.4 to 10013.0; greedy evaluation (10 episodes) SAC 8888.9 to 11099.6, TD3 7022.5 to 10960.8; the
    random agent -308.9 to -242.3. The prediction written before the runs, both well above the random agent on every
    seed, held on all 10. About 3.2 to 3.3 hours a seed on the GPU, three runs at once.
  - Trained clip on the learn page (`docs/images/halfcheetah_sac.gif`, recipe in `scripts/doc_media.json`): SAC seed
    1, retrained 2026-12-18 with `train.py` (final 100-episode training average 9628.26, as the benchmark's seed 1).
    Over 20 greedy episodes (reset seeds 0 to 19) it scores 10038.58 to 10413.93, every one 1000 steps (clip: seed 3,
    the middle one, its first 10 s). `VID-18` played 3 episodes at 10261.8 on average. The checkpoint is not
    committed: the recipe names its release asset, `seed1-halfcheetah-sac.pt`, not yet uploaded.

### Changed

- SLAM accuracy on the virtual robot, PR 3 of 3: the judged runs of the 2.5 cm matching grid (PR 2, 2026-12-17),
  registered by the maintainer on 2026-12-17 and played once from a frozen copy of 2cfde9e, gates unchanged
  (`feature/virtual-slam-accuracy-judged`). Neither passes in full; the roadmap item stays open.
  - `VR-6`, rooms 91000 to 91099 (`docs/benchmarks/virtual_exploration_results.md`): 3 of 4 gates pass. No contact, 100
    of 100 complete, pose RMSE p95 28.4 mm (47.2 mm on 90000 to 90099 with the 5 cm grid); coverage of 0.99 in 94 of 100
    against the 95 registered (89 before): FAIL by one room. Mean position RMSE 16.8 mm against 31.2; the median
    evaluation step 52.6 ms against 33.1.
  - `EXPL-2`, layouts 83000 to 83499 (`docs/benchmarks/exploration_results.md`): 9 of 10 gates pass. `E-slam` 500 of 500
    complete, no collision, no premature stop, coverage median 0.9953 and 5th percentile 0.9855, occupied precision mean
    0.9991, distance ratio to `E-oracle` 1.4521 (bound 1.461); the time ratio fails at 1.4847 against 1.472. The
    explorer on the true pose is at 1.5178 and `E-slam` against it at 1.000, so the miss is the explorer's tour, not
    SLAM.
  - `E-big` (10 x 10 m, reported only): 496 of 500 against 500 of 500 before; one collision outside a squeeze (83499,
    least clearance 0.132 m), three lost (83065, 83233, 83433) and one premature stop with SLAM drifting (83298,
    position RMSE 0.61 m). The mean position RMSE fell from 50.2 to 40.9 mm.
  - `EXPL-2`'s step time on one core (`E-slam`, layouts 83000 to 83099, alone on the machine): 100 of 100 complete, no
    premature stop, sliding 10-step p99 48.82 ms, worst step 106.4 ms, median evaluation step 47.74 ms, against 29.52,
    91.3 and 29.41 ms on layouts 81000 to 81099 with the 5 cm grid.

## 2026-12-17

### Changed

- **SLAM accuracy on the virtual robot, PR 2 of 3: the scan matcher works on a 2.5 cm grid by default**
  (`feature/virtual-slam-accuracy-default`). `ScanMatchSettings` now defaults to `match_subdivision` 2 and `point_std`
  0.021 m (was 1 and 0.033 m); `max_distance` stays 0.15 m. Tuned on tuning layouts and seeds only, one run each:
  - **Explorer, 2D layouts 12000 to 12099:** coverage 0.99 on 85 layouts against 77 (the true pose: 91), pose RMSE
    14.7 mm median and 35.5 mm p95 against 28.9 and 42.3, no lost run.
  - **Explorer, virtual robot, layouts 10000 to 10047:** coverage 0.99 on 45 of 48 against 37 (the true pose: 47),
    pose RMSE p95 30.8 mm against 44.4. The registered share is 95 of 100, so the judged run (PR 3) may still miss it.
  - **EXPL-2's guards on the 2D layouts, computed as its gates are:** coverage median 0.9948 (gate 0.9932), mean
    coverage 0.0022 below the true pose (at most 0.0037) and least clearance 0.171 m pass. Coverage p5 is 0.9780 against
    the gate's 0.9808 (the 5 cm grid: 0.9815), and the occupied precision mean 0.99682 is under 0.9970, as the 5 cm
    grid's 0.99684 is; the lowest occupied precision fell from 0.777 to 0.724. So the judged EXPL-2 rerun (PR 3) is at
    risk on those two gates. On `E-big` (10 layouts) and `E-edge` (12 arenas) 17 of 22 reach coverage 0.99, as with the
    5 cm grid, at pose RMSE p95 83.3 mm against 106.4.
  - **The arms not taken:** k = 3 reached 80 to 83 at twice the step time. `max_distance` 0.10 lowered the 2D p95 to
    30.2 mm against 36.0, but on `SLAM-4`'s 64-beam 10 m arena (seeds 1 to 50) it raised the failures from 2 to 4 and
    lowered the occupied precision from 0.977 to 0.967. `point_std`
    is set by `SCAN-1`'s NEES band (2.5 to 3.5): 3.04 at 2.1 cm, 3.35 at 2 cm and about 1.2 at the old 3.3 cm.
  - **Reruns on the registered seeds** (reports, not new judgments; `TESTING.md`): `SCAN-1` row (a) passes every gate,
    error median 3.7 mm and p95 7.8 mm against 8.4 and 16.8, NEES 2.96. `SLAM-4` row (a) ATE 8.6 mm mean against
    10.0; big64 on seeds 251 to 300 has 7 failures and precision 0.941, outside its gates, as is the 5 cm grid on the
    same seeds (9 and 0.932). `FMAP-1` passes on every row but big64, which fails its excess and ratio gates as it did
    when judged (+15.0 mm and 8.11 against +20.6 mm and 9.98).
  - **Cost:** `SLAM-5`'s update takes 27.2 ms median and 32.9 ms p99 alone on the Jetson against 9.6 and 13.0 (judged
    2026-11-22). Its
    bounds were re-registered by the maintainer for the finer grid (2026-12-16) at 30 and 40 ms. The basin row of
    `SCAN-1` (priors 10 cm off), a report only, converges less often: 0.908 against 0.922.

  `tests/test_scan_matching.py`'s remaining matcher tests now name the 3a settings, as PR 1's pinned tests do.
  `PLAN-7` is not rerun: `docs/benchmarks/planning_results.md` and `TESTING.md` mark its figures as the 5 cm grid's
  (the maintainer's decision). The explorer's unseen pockets, most of what keeps the true pose at 91 of 100, are a new
  roadmap item.

## 2026-12-16

### Added

- **Taxi-v4, a challenge with action masks** (`feature/taxi-masked-challenge`, PR 1 of 2 of "A masked challenge
  (Taxi-v4)"). The challenge `taxi` (package `rl_taxi`) wraps Gymnasium's Taxi-v4, whose environment reports
  `info["action_mask"]`, and observes it as a 500-entry one-hot of its state. `environment.action_mask: false` hides the
  mask, so `configs/taxi_{default,dqn,ppo}.yaml` each have an `_unmasked` twin that differs in that setting and its
  output directories only (a test keeps them in step). The solve threshold is 7 (a 100-episode training average; the
  maintainer's decision), not Gymnasium's registered 8: on today's map the best possible average over the 300 start
  states is 7.93, so a perfect agent's 100-episode average falls below 8 in 60% of windows and never below 7.
  Gymnasium's comment "optimum = 8.46" is left over from gym's Taxi-v2 map: recomputed with that map patched in, the
  optimum is 8.46; the wall added in 2019 makes the gap. An optimal policy that takes a random action 1% of the time
  averages 7.83 with the mask and 7.54 without it, so DQN's exploration ends at 1%. The mask leaves 2.78 legal actions
  per state on average, of 6. A random agent (300 episodes) averages -188 +/- 37 with the mask and -765 +/- 101
  without it. Taxi needs Gymnasium 1.3 or later, and an older one gets an error naming the upgrade; the new
  `toy-text` extra of rl-challenges (pygame-ce) draws its frames. `rl_core.utils` exports `check_bool`. Learning is
  not yet measured: PPO and DQN, masked and unmasked, on seeds 1 to 5 follow in PR 2 (TESTING.md `TR-42`, `TR-43`,
  `BM-16`, `VID-16`).
- **Taxi-v4 measured: the action mask is the difference** (`docs/taxi-results`, PR 2 of 2 of "A masked challenge
  (Taxi-v4)", which it completes). Seeds 1 to 5 with the committed configs, a 100-episode training average of 7 to
  solve. With the mask (`docs/benchmarks/taxi_results.md`): DQN (`taxi_dqn.yaml`, 200,000 steps) solves and holds on 5
  of 5, at 20,985 to 52,673 steps (episodes 389 to 832), final averages 7.30 to 8.11 against the optimum's 7.93, greedy
  evaluation 6.2 to 9.1 over 10 episodes; PPO (`taxi_ppo.yaml`, 500,000 steps) solves and holds on 3 of 5, at 241,433 to
  322,976 steps, and seeds 1 and 2 end at -113.19 (delivering in 44% of episodes) and -7.05 (in all). Without the mask
  (`docs/benchmarks/taxi_unmasked_results.md`): DQN solves on 0 of 5, final averages -205.85 to -62.10, one seed never
  delivering; PPO on 0 of 5, every seed at -200.18 to -200.72 in training, no delivery in its last 100 episodes and a
  few illegal actions (2 to 8 per 100 episodes), and at -200.0 in greedy evaluation. Random: -187.7 in evaluation with
  the mask, -764.9 without. Each agent and seed ran as its own `benchmark.py --seeds <seed>` run; the two reports gather
  them through `benchmark.py`'s own summary and have no learning-curve plot. A diagnostic run of seeds 1 and 2 for
  1,000,000 steps with `anneal_steps` 1,000,000 (scratch, not a committed config) solved both, at 235,573 and 233,524
  steps, and held: inside the committed budget, so the slower learning-rate and clip decay is the likely difference; the
  config is unchanged (`docs/roadmap.md`). Clips on the learn page: the trained DQN (`docs/images/taxi_dqn.gif`;
  `taxi_dqn.yaml` on seed 1, final 100-episode average 8.11, whose final checkpoint delivers by the shortest route in
  each of 20 greedy episodes from reset seeds 0 to 19, returns 5 to 14; the clip is reset seed 4, return 8, nearest
  their median) and the masked random agent (`docs/images/taxi_random.gif`). Clip recipes take `hold`, the clip frames
  each rendered frame is shown for, since Taxi renders 4 frames a second. The checkpoint's release asset,
  `seed1-taxi-dqn.pt`, is not yet uploaded.

- **SLAM accuracy on the virtual robot, PR 1 of 3: a finer matching grid, off by default**
  (`feature/virtual-slam-accuracy`). `ScanMatchSettings.match_subdivision` (an integer k, default 1) has
  `ScanMatchingSlam` match each scan against a second grid of cells `resolution / k` (`matching_resolution`), mapped
  from the same scans at the same poses, whose cells nest k x k in the map's (`ScanMatchingSlam.matching_grid`). The map
  that the planner, the explorer and the coverage read stays the 5 cm grid. The cause it addresses, from probes on 2D
  tuning layouts 12000 to 12099 (100 layouts per arm): a 5 cm map puts each wall at its cell's centre, up to 2.5 cm off,
  and the pose follows. Matching on the true walls removed the drift (RMSE p95 21 mm against 42 mm; at 1 cm, 4.4 mm),
  and a 2.5 cm grid SLAM builds itself halved the median error (14.8 mm against 28.9 mm) and raised the layouts reaching
  coverage 0.99 from 77 to 85 (the true pose: 91), at a cost: the lowest occupied precision fell from 0.777 to 0.717
  and the median step took 34.4 ms against 14.8. Thinning the walls (a field from cells held above a log-odds
  threshold) or clearing cells faster (miss probability 0.40), alone or together, made the pose tail worse (p95 52 to
  94 mm over those five arms). `field_reach`
  is now `max_distance + matching_resolution sqrt 2`, and `SCAN-1` builds its true-pose map at the matching resolution,
  so it measures the matcher SLAM uses (the maintainer's choice, 2026-12-16). At k = 1 nothing changes: the recorded 3a
  front end still matches bit for bit. The recorded and seeded tests (`tests/test_scan_slam_golden.py`, the seed-26
  lockout in `tests/test_scan_evaluation.py`, `tests/test_scan_matching.py`'s settings) now name 3a's matching
  settings (`tests.helpers.SCAN_MATCH_3A`), so the tuned default of PR 2 does not change what they pin. A closed-form
  test: walls a quarter cell into their cells pull the match 12.5 mm per axis on 5 cm cells and 0 at k = 2.

### Changed

- **Taxi PPO decays its learning rate over twice its budget** (`fix/taxi-ppo-anneal`; the maintainer's decision).
  `configs/taxi_ppo.yaml` and its unmasked twin set `anneal_steps: 1000000` with `total_steps` still 500,000, so the
  learning rate and clip end the run at half their start instead of 0; the only committed PPO config whose decay does
  not end with its budget (`tests/test_committed_configs.py` lists it). Seeds 1 to 5 with the mask: solves and holds on
  5 of 5, at 200,129 to 235,573 steps, final 100-episode averages 7.58 to 8.36, greedy evaluation 6.2 to 9.1 over 10
  episodes (with the decay over 500,000: 3 of 5). Without the mask: still 0 of 5, no delivery in the last 100 episodes
  or in greedy evaluation (-200 on every seed), training averages -243.47 to -200.18 (`docs/benchmarks/taxi_results.md`,
  `docs/benchmarks/taxi_unmasked_results.md`). Closes the roadmap item "Taxi PPO's anneal".
- **Stacked pull requests are linked as a GitHub stack** (`chore/dev-loop-gh-stack`). `dev-loop` now says to join a
  PR opened on another PR's branch into a stack with `gh stack link <bottom PR> ... <top PR>` as soon as it is open
  (the maintainer's decision); #346 and #347 were the first.
- **Claude commits and pushes; the maintainer reviews and merges** (`chore/dev-loop-gh-stack`; the maintainer's
  decision). Once a change passes every gate, the assistant commits it, signed with the maintainer's key through the
  shared ssh-agent, pushes it and opens the PR; the maintainer's third touchpoint is the review and merge, not the
  commit. `.claude/settings.json` no longer denies `git commit` (it allows `git add` and `git commit -m`), and
  `CLAUDE.md`, `docs/ai-assistants.md` and the `dev-loop`, `pr-reviewer` and `release` skills say so. Merging, pushes
  to `develop` and everything the maintainer decides (hyperparameters, thresholds, published numbers, dependencies,
  `.github/`) stay theirs.

### Fixed

- **`scripts/make_doc_media.py` clips respect an action mask** (`docs/taxi-results`). Where the environment reports
  `info["action_mask"]`, the played episode chooses among the legal actions, as `record.py` and the trainer do; it
  called `select_action` without the mask, so a masked agent's clip could show actions it never takes.

## 2026-12-15

### Added

- **The virtual robot's exploration can be judged, and its recordings show SLAM's map**
  (`feature/virtual-explore-evaluation`, lidar PR 3 of 3, which completes the simulated lidar of "Motor driving").
  `evaluate_virtual_explorer.py` explores seeded rooms (`exploration_comparison.layout_case`) with the virtual robot as
  `--explore --headless` does, ends a room at its first touch (`VirtualRobot.room_contacts()`, every 10 ms) and scores
  it as `compare_explorer.py` scores its rows, with the gates the maintainer registered on 2026-12-14 in its report: no
  contact, at least 97 of 100 complete, coverage of at least 0.99 in at least 95, pose RMSE 95th percentile at most 60
  mm (TESTING.md `VR-6`, on rooms 90000 to 90099). With `--explore`, `--record`'s map inset draws SLAM's map under the
  true path and pose; docs/usage.md shows it in a clip of room 1 (`docs/images/virtual_explore.gif`). **The judged run
  fails one gate** (`docs/benchmarks/virtual_exploration_results.md`): played once from a frozen copy of 8afea77 on
  rooms 90000 to 90099, read for the first time, it explored all 100 to the end with no contact and a pose RMSE p95 of
  47.2 mm, but reached coverage of 0.99 in 89 of 100 against the 95 registered (median 0.995, worst 0.978). A diagnosis
  on the tuning rooms 10000 to 10047 puts it on SLAM's pose drift, which draws walls about a cell thicker: 11 of 48
  below 0.99 on SLAM against 1 of 48 with the map built at the true pose, and 3113 cells left uncovered against 1394, of
  which 2861 against 1208 were seen and drawn occupied, nearly all within one cell of a true wall. The maintainer kept
  the gate (2026-12-15); it moves to the new roadmap item "SLAM accuracy on the virtual robot", to be judged on fresh
  rooms. `merge_jobs` gives a merged run one Seeds line, and `render_report` leaves out its paragraph on the reference
  rows when the report has none of them.
- **InvertedDoublePendulum-v5, the second MuJoCo challenge** (`feature/mujoco-inverted-double-pendulum`). The
  challenge `inverteddoublependulum` joins InvertedPendulum in `rl_invertedpendulum`, with
  `configs/inverteddoublependulum_{sac,td3,default}.yaml`: InvertedPendulum's settings with 300,000 steps and solve
  threshold 9100 (a 100-episode training average). TD3 smooths its target actions with noise 0.1, not 0.2 (the
  maintainer's decision): a `training-doctor` diagnosis found that with 0.2 its critic learns the value of a policy
  that falls (Q 250 to 550 against a true value of about 933), and with 0.1 it tracks the true value (790 to 877).
  - Seeds 1 to 5 (`docs/benchmarks/inverteddoublependulum_results.md`): SAC solves and holds on 5 of 5, at 122,606 to
    140,905 steps; TD3 solves on 5 of 5, at 120,904 to 285,684, and holds on 4 of 5 (seed 1 falls back to 8482.8).
    Greedy evaluation (10 episodes) scores 9350.5 to 9359.8 on all 10 runs; the random agent scores 50.3 +/- 5.5.
  - Trained clips on the learn page (`docs/images/invertedpendulum_sac.gif` and `inverteddoublependulum_sac.gif`,
    recipes in `scripts/doc_media.json`): SAC seed 1 of each committed config, retrained 2026-12-15, final 100-episode
    training averages 1000 and 9350.28. Over 20 greedy episodes (reset seeds 0 to 19) the single pendulum scores 1000
    on all 20 (clip: seed 0) and the double 9357.31 to 9358.74 (clip: seed 8, the middle one). `VID-14` and `VID-15`
    played 3 episodes each at 1000 and 9358.3 on average. The checkpoints are not committed: each recipe names its
    release asset, `seed1-invertedpendulum-sac.pt` and `seed1-inverteddoublependulum-sac.pt`, not yet uploaded.

## 2026-12-14

### Added

- **The virtual robot explores on its own lidar** (`feature/virtual-lidar`, lidar PR 2 of 3).
  `python -m rl_hardware.virtual --explore` hands the drive to SLAM and the frontier explorer (`SlamExplorer`), which
  get the wheel encoders' travel and a lidar scan every 100 ms of virtual time and drive to the room's frontiers until
  none is left; in the viewer, `--headless` or `--record`. `rl_hardware.virtual.sensors` adds `VirtualLidar` (the
  360-beam robot lidar read in the 2D room from the base's true pose) and `VirtualEncoders` (the physics' wheel travel
  since the last read, with the drive odometry's noise through the new `WheelOdometry.noisy`, which `read` now uses,
  bit for bit as before). `rl_hardware.virtual.explore.Explorer` holds the drive, the clock and the two readers, never
  the robot: it plans for the model's footprint, with no last resort frontier, caps the speed so the drive can stop
  within 0.15 m (`sqrt(2 max_accel 0.15)`), waits while halted and stops the wheels when the exploration ends.
  `--explore` refuses the key scripts and a watchdog under 200 ms. It is the one module of `rl_hardware` allowed
  `rl_navigation.autonomy` and `planning` (the maintainer's decision), imported only for `--explore`.
  - Tested on one tuning layout of the plan (10007, robot seed 10007): explored to completion with no contact at a
    `max_accel` of 1.0 and of 0.25 m/s^2. Not yet judged: the evaluation over 100 fresh layouts is lidar PR 3.

- **Action masks, part 1 of 2** (`feature/action-masks`). An environment that reports `info["action_mask"]` (one entry
  per action, 1 where legal, from every `reset()` and `step()`; `rl_core.environments.ACTION_MASK_KEY`) has the agent
  choose among the legal actions only, in training and in evaluation. The random agent, REINFORCE, Actor-Critic and PPO
  act and learn over the legal actions (illegal logits are -inf: probability and gradient exactly 0); PPO keeps the
  masks in its rollout and its checkpoint. Every other agent refuses a mask with a ValueError; the DQN family follows in
  part 2. `InferencePolicy.act` and the export's verification rollout take a mask; the exported JSON, C and ONNX files
  do not change. A mask is refused when it has the wrong length, holds values other than 0 and 1, appears on only some
  steps of an episode, or allows no action anywhere but on a terminated step. Without a mask every number is the same
  bit for bit: no golden file changed.
  - Checked by finite-difference gradient checks for masked PPO, REINFORCE and Actor-Critic, and at test scale on a
    bandit whose best arm is illegal (3 seeds, 3 agents). Not verified: learning on a real masked environment; no
    challenge here reports masks yet.
- **Action masks, part 2 of 2: the DQN family** (`feature/action-masks-dqn`). DQN, double DQN, dueling DQN and
  dueling-double DQN take the best legal Q-value when acting greedily and draw uniformly among the legal actions when
  exploring. The target's max, and double DQN's online argmax, look only at the next state's legal actions, which the
  replay buffer stores with each transition (`ReplayBuffer(mask_width=...)`) and the checkpoint keeps. DDPG, TD3 and
  SAC still refuse a mask. This completes the roadmap item: every discrete agent now acts and learns with masks.
  Without a mask every number is the same bit for bit: no golden file changed, and an all-legal mask trains exactly as
  no mask.
  - Checked by hand-worked targets for plain and double DQN, a test that inflates illegal Q-values to 1e9 in all four
    variants and finds the targets and actions unchanged, and a 5,000-step CartPole smoke run (1 seed; not evidence
    of learning). Not verified: learning on a real masked environment, now the roadmap's Taxi-v4 item.
- **InvertedPendulum-v5, the first MuJoCo challenge** (`feature/mujoco-inverted-pendulum`). A new challenge,
  `rl_invertedpendulum` in `rl-challenges`, with `configs/invertedpendulum_{sac,td3,default}.yaml` (rl-zoo's MuJoCo
  settings with Stable-Baselines3's defaults, 64x64 NumPy networks, 150,000 steps, solve threshold 950 over 100
  episodes). MuJoCo comes from `rl-challenges`' new optional `mujoco` extra, which `./setup.sh` installs; without it
  the challenge says which extra to install. `imageio` is pinned at 2.38.1 in `requirements-lock.txt`. CI installs no
  MuJoCo for the unit tests, so those tests skip there.
  - Seeds 1 to 5 (`docs/benchmarks/invertedpendulum_results.md`): SAC solves and holds on 5 of 5, at 120,859 to 128,026
    steps; TD3 on 4 of 5, at 120,521 to 124,801. TD3 seed 5 peaks at a 915.6 training average and does not solve.
    Greedy evaluation (10 episodes) scores 1000 on all 10 runs; the random agent scores 5.0 +/- 0.8. Solves cluster
    late because the 100-episode rule needs about 95,000 steps of full episodes after the policy first balances
    (about 27,000 to 31,000 steps). A recorded video of a trained policy (TESTING.md `VID-14`) came on 2026-12-15.
- **A simulator run as a child process** (`feature/json-line-process`). `rl_core.environments.JsonLineProcess` starts
  a program and exchanges one line of JSON for one line, for an environment whose simulator is written in another
  language. Every wait has a deadline, also with a program that has stopped reading; a late answer is never taken for
  the next request's; errors carry the exit code and the program's last output. The program is ended by a close, an
  error, Ctrl-C, a dropped object or a normal interpreter exit (on POSIX with the programs it started). If Python
  itself is killed, only a program that quits at the end of its input ends. No new dependency.
  `docs/external-challenges.md` has a section with a worked example.
  - Checked by hand on the Jetson against a headless 3D game built in Godot: the same seeds and actions gave the same
    answers in two processes, and killing the game gave the error and a clean restart. Written for Windows too, not run
    there.
- **Training environments stepped in threads** (`feature/threaded-env-pool`). `training.env_pool: threaded` resets and
  steps the `training.num_envs` environments at the same time, one thread each, for an environment whose step waits on
  another process (a simulator run as a child process). The default, `inline`, is unchanged.
  - On the Jetson, PPO on that same game, 6,144 steps from 3 copies of it: 245 and 246 steps/s threaded, 89 and 87
    inline, and 132 with one copy. With 3 copies, every run gave the same episode rewards and the same final
    weights, with either pool. This measures speed only: every run is far too short to show learning.
  - Either pool gives the same numbers bit for bit, checkpoints included, and a run may resume with the other. The one
    exception is a caller's `np.errstate`, which does not reach the steps.
  - It helps only where `step` waits or releases the GIL. `configs/pendulum_actor_critic.yaml` (8 environments, 3 runs
    each, no evaluation or checkpoints) trains at about 5,300 steps/s inline and 2,200 threaded; with a 5 ms sleep
    added to every step, 184 and 893.
  - An environment's error ends the run once the others have finished their step, and is logged at once while they are
    waited for. Ctrl-C waits for the steps in progress too, and a second one stops waiting. The threads end with
    training, except one whose step never returns: the process may then need another Ctrl-C to exit, so such a step
    needs a timeout of its own.
  - Environments are built and closed in the main thread but reset and stepped in a pool thread that ends before
    `env.close()`, so state bound to a thread may break (`docs/usage.md`, Several training environments).
- **The `rl_<game>` challenge** (Phase 9; `docs/game-challenge-complete` closes the item). One headless encounter of a
  3D game as a Gymnasium environment and a challenge that `train.py` and `benchmark.py` find by its entry point. It
  lives in the game's own project with its protocol, its fake game and its tests (the maintainer's decision), and is
  built on the two entries above.
  - On the Jetson, two PPO runs of 9,216 steps from the same config and seed, each training on three games at once, gave
    the same metrics and the same final weights, and a run whose games were killed on the way finished.
  - It shows that training works, not that an enemy has learned to fight: the game carries out two of the seven tactics
    so far, and the committed config's full 100,000 steps have not been run.

### Changed

- **The 0.3.0 and first 0.1.0 releases are ready to tag** (`chore/release-0.3.0`): `rl-core`, `rl-navigation` and
  `rl-challenges` 0.3.0, `rl-hardware` and `rl-ros` 0.1.0. The five package CHANGELOG sections are dated 2026-12-14
  and become the releases' notes; the install commands in `docs/releasing.md`, `docs/external-challenges.md`,
  `docs/navigation.md` and the package READMEs name these versions, and their URLs work once the releases are
  published. Order: `rl-core`, then `rl-navigation` and `rl-challenges`, then `rl-hardware` and `rl-ros`, each step
  after the one before is published.

### Fixed

- **The virtual robot's wheels hold the ground** (`fix/virtual-wheel-slip`). The inertia of a wheel of the MuJoCo
  model was tiny beside `timestep * kv`, so in each step the floor's push moved the robot while the wheel hardly
  responded. The robot ran ahead of its wheels whenever the drive ramped or reversed, and their angles were useless as
  odometry. The wheel joints of the packaged model and of the test model now
  have an `armature` (the motor's and gears' inertia) of 0.0005 kg m^2, a plausible value, not a measured one.
  - Worst slip in 0.1 s over ramps and reversals: 8.4 and 10.0 mm (packaged model, accelerations 0.25 and 1.0 m/s^2)
    and 1.3 and 4.8 mm (test model) before, under 1 mm in all four now; a test holds them there.
  - `--check-model` prints a note when a model's wheel joint has no armature; `docs/external-robot-model.md` and the
    robot model contract say why to add one.
- **The `listen --drive` tests no longer depend on the machine's timing** (`fix/voice-drive-test-stalls`). They ran
  the tool in real time, and a pause of the whole process (a garbage collection of the full suite takes about 0.5 s)
  made the loop halt, as it should once it is 0.25 s behind. The Ctrl-C test failed twice in full runs: one failure
  fits such a pause, the other was never reproduced. `rl_hardware.voice.cli.main` now takes `start_drive`, how the
  drive ticks, by default its own control thread as before. Most tests tick it on a virtual clock in one thread, as
  the virtual robot does: exact, and 47 tests in 6 s instead of about 30. Those that need the control thread (a
  Ctrl-C, a failed or hung motor write, a lost guardian) run in real time on `PauseSkippingClock`
  (`tests/voice_doubles.py`), which leaves such pauses out, and two tests stall the process on the monotonic clock:
  the loop halts, and the robot drives again only after "robot resume". With the process frozen for 0.4 s about once a
  second, every run of the file passed, against 1 to 5 failures per run before. The tests of an exit also pass where
  the shell ignores its signal (`nohup`, `$(...)`).

## 2026-12-13

### Added

- **JSON weights export** (`feature/csharp-weights-export`), for a game's C# helper. `python export.py --format json`
  writes a discrete policy's layers and normalisation as one versioned JSON file, with up to 72 test cases inside;
  `docs/json-weights.md` is the whole contract. No compiler, no new package. Continuous policies are refused.
  - The normalisation is specified in float64: with an observation entry held at 0.7 over 2,000 training observations, a
    float32 one is 8.8 times the tolerance off and float64 0.05 (an untrained PPO, 24 inputs, 7 actions). The C header
    and the ONNX model had that fault; fixed the same day, below.
  - CartPole PPO and DQN and LunarLander DQN checkpoints pass, the worst output error 0.083 of the tolerance, no action
    mismatch (`TESTING.md` `EXP-3`). A C# reader written from the specification alone passes every case of those three
    files and of two untrained policies, 328 in all, on .NET 8. No trained policy that normalises has been exported.
  - The roadmap's `rl_<game>` challenge is no longer blocked: the game has released its arena, player bot and step
    protocol.
- **Voice commands, PR 2d: the motor guardian** (`feature/motor-guardian`). The MOTORplate has no failsafe, so a
  SIGKILL, the out-of-memory killer, a SIGSTOP or a crash in native code left the motors of `listen --drive` running.
  `rl_hardware.motor_guardian` is a second process that stops them: the drive tells it of every motor write over a
  pipe, and it resets the plate and sends the STOPs when the pipe ends without a clean close, or kills the program
  first when it gives no sign for 0.5 s between the first motor write and the release of every channel; if it cannot
  stop the motors, it says to cut the motor supply after 1 s and tries on for 30 s.
  Always on with `--drive`, with no switch to turn it off, and not used by `motorplate_cli spin` (the maintainer's
  decisions, 2026-12-13); without a guardian nothing is driven. `motorplate_cli stop` now tries for 2 s while the plate
  is held. No new dependency. In real processes on the Jetson, on a plate that is a folder, with Vosk decoding
  synthetic clips: the longest gap between beats was 53 ms, 64 ms with 8 busy processes on the 6 cores, and the STOPs
  came 26 and 99 ms after a `kill -9` (one run each). Not run on the real plate (`VOICE-5`).
- **The virtual robot drives with the robot's own settings file** (`feature/virtual-drive-config`). `python -m
  rl_hardware.virtual --drive-config ROBOT.toml` loads the TOML of `rl_hardware.drive_config` in the viewer, headless
  and for `--record`; a bad file exits 2 naming the key, before the display is looked for. The virtual wheels are wired
  as the file says (`believed_wheels`: each side's inversion, dead zone and gain), so the drive's inversion code runs
  in the simulation too. Before, the example file of docs/usage.md made `VirtualRobot` spin on the spot when told to
  drive straight, and without its inversion drive at 0.24 m/s for 0.2 commanded. `VirtualRobot(motor=...)` became
  `wheels=(left, right)`, two `WheelTruth`, which can also emulate a motor wired against its settings; the default
  robot's path is bit for bit the same. The keys' speed stops at the file's `max_wheel_speed`. A time of 0 in the file
  is now refused by its own key (`period_ms`, not `period_ns`). Not simulated: a wheel's breakaway, which is refused.

### Fixed

- **C header and ONNX exports of a policy whose observation entry hardly changed in training**
  (`fix/export-normalisation-precision`). Such an entry's scale falls towards 1e-4, which magnified the rounding of its
  float32 mean past the tolerance, so `export.py` refused the policy (`--verify-episodes 0` wrote it unchecked). Both
  formats now hold each mean as two float32 values, subtracted in turn, and stay in float32 throughout. A C header that
  normalises no longer compiles with `-ffast-math` or `-Ofast`, which undo it (11 times the tolerance, measured).
  - Worst output error as a share of the tolerance, before and after (an untrained PPO, seed 3, 24 inputs, 64 hidden
    units, two entries held at a constant, 2,000 training observations, 500 checked): 8.75 to 0.077 in C and 8.77 to
    0.053 in ONNX at 0.7. A constant of 123.456 failed even after 100,000 observations (ONNX 3.1 to 0.083).
  - Re-export a normalising policy that was exported with `--verify-episodes 0`.

- **The frontier explorer no longer stops at a gap its map draws too narrow** (`fix/explorer-early-stops`). It reported
  `"complete"` with most of the arena unseen on judged layouts 81087 and 81151 (and 80409 on the true pose): the only
  way out of the start was a real opening (0.34 to 0.41 m, the robot 0.20 m) that came out a cell too narrow once the
  map had filled the walls' cells and the navigator had added half a cell, or a target banned for staying open after
  arrival. Before `"complete"` the explorer now tries a last resort, once: such bans are forgiven, and a second search
  at the robot's radius alone finds gaps with at least 1.5 m² of unknown space behind them
  (`ExplorerParams.last_resort_area`). On by default in the library and the simulation, off in the ROS 2 explore mode
  (`last_resort`), and not used by `E-oracle`.
  - Before and after (develop 579c69b against this branch; layouts already read, so a regression check, not a judged
    run; `TESTING.md` `EXPL-2`). Layouts 81000 to 81499: premature stops 2 to 0 on `E-slam` and on `E-truepose`; 81087
    from 0.331 to 0.993 coverage and 81151 from 0.048 to 0.978 on `E-slam`. Layouts 80000 to 80499: 0 to 0 and 1 to 0.
    No collision in any run, no layout lost more than 0.01 coverage, and `E-oracle` is identical on the 700 layouts
    played.
  - Clearance, centre to obstacle, limits set by the maintainer: at least 0.14 m outside a squeeze (`E-slam` least
    0.143 m) and 0.11 m inside (least 0.118 m, on the stress run). `E-truepose`, which the limit does not cover, came to
    0.108 m; the robot's radius is 0.10 m.
  - **One check fixed before the run fails**: `E-slam`'s median time ratio to `E-oracle` on 81000 to 81499 went from
    1.4706 to 1.4781, over the 1.472 bound (the distance ratio, 1.4304, passes its 1.461). Four layouts drive to gaps
    that hide mostly the inside of obstacles and gain no coverage; total steps rise 0.5 %. The maintainer accepted the
    miss and kept 1.5 m² (2026-12-13) rather than fit the area to layouts already seen.
  - The first version hit a wall in 14 of 400 stress runs (the area limit lowered to 0.05 m², so that most runs
    squeeze): a wider margin level planned through its own escape bubble and cut a jamb's corner, and the explorer kept
    a target the map had closed. `Navigator` now leaves those levels out during a squeeze and the explorer drops such a
    target; the rerun has 0 collisions in 400, 278 of them squeezing, which still allows about 1 % per squeezing run.
  - Still open: large arena 12158 (`E-big`) stops at 0.897 coverage with and without the fix (the roadmap's "Frontier
    exploration follow-ups"). The published judged report stays the one of abdfe13; no judged run on fresh layouts has
    been made with this change, and the time gate could fail there.

## 2026-12-12

### Added

- **Voice commands, PR 2c-2: `listen --drive`, the real motors** (`feature/voice-drive`). The listen loop of the dry
  run on the MOTORplate, at the address and channels of the drive settings. It starts halted and moves only after
  "robot resume"; it refuses `--wav`, a confidence under 0.6, stop words without "stop", a watchdog outside 100 to 300
  ms and a period over 50 ms (the maintainer's decisions, 2026-12-12); a drive whose control thread died ends the run
  with its cause; and every way out closes the motor board before the microphone, which can take 2.5 s. `listen()` now
  halts again after a frame that lost audio, so a "resume" heard in that frame does not release the halt. The plate's
  opening moved out of `motorplate_cli` into `rl_hardware.orin_nano_motorplate`. After SIGKILL or a native crash the
  motors keep running: a guardian process is next. Tested on the simulated plate, not on the real one (`VOICE-5`).

### Fixed

- **Motors stop on Ctrl-Z, on a second Ctrl-C and behind a hung write** (`fix/motor-stop-on-exit`), found by the
  safety review of `listen --drive`, on simulated boards. The MOTORplate has no failsafe, and three ways out left its
  motors at their last speed. (1) Ctrl-Z suspended `motorplate_cli spin`, watchdog and all, and Ctrl-\ killed it: it
  now takes `MOTOR_SIGNALS` and exits with the motor stopped. (2) A second Ctrl-C during `MotorPlate.close()` skipped
  the remaining STOPs, and no later close sent them: the plate's and the drive's close now run every step, the
  interrupted one again (`rl_hardware.closing`), and a signal within 1 s of another is dropped, as two sent together
  could skip the close altogether. (3) A hung motor write made the drive's `halt()` and `close()` wait for ever, so
  the plate's close was never reached: they now raise `MotorError` after 0.5 s, and the motors stop after about 1.5 s.
  SIGKILL, SIGSTOP, a crash in native code and signals outside `MOTOR_SIGNALS` still leave them running. Not run on
  the real plate (`MOT-2`).

### Changed

- **The judged exploration run, rerun after the ghost fix: 10 of 10 gates pass** (`feature/exploration-rerun`, the
  maintainer's decision of 2026-12-11). `TESTING.md` `EXPL-2` played once from a frozen worktree of abdfe13 on fresh
  layouts 81000 to 81499, with the gates registered on 2026-12-09 unchanged; `docs/benchmarks/exploration_results.md`
  is regenerated (the 47caffb report is in its history). `E-slam` 500 of 500, no collision, no timeout, 2 premature
  stops, least clearance 0.143 m, coverage median 0.9941 (5th percentile 0.9852), occupied precision mean 0.9987,
  coverage 0.0028 below `E-truepose`, distance and time ratios to `E-oracle` 1.429 and 1.4706 against bounds of 1.461
  and 1.472.
  - The time gate passes by 0.0014, and `E-truepose` (not gated) is at 1.486; with different layouts and commits, the
    pass does not measure the ghost fix, and the roadmap's ratio-gate follow-up stands.
  - The premature stops (81087 and 81151) happen on `E-truepose` as well and identically on the commit before the fix;
    they join the roadmap's premature-stop follow-up with judged layout 80409.
  - `E-big` (reported only) 500 of 500; one core, layouts 81000 to 81099: sliding 10-step p99 29.52 ms, worst step
    91.3 ms.

## 2026-12-11

### Added

- **CI: a Virtual Robot job** (`ci/virtual-robot-job`). A separate job in `ci.yml` installs `rl-hardware[virtual]`
  (MuJoCo) and OSMesa and runs the virtual robot's tests with software rendering (`MUJOCO_GL=osmesa`), which the Unit
  Tests job skips. It is not a required check (maintainer's decision, 2026-12-11).
  `test_the_virtual_robot_job_has_mujoco_and_rendering` fails in that job if MuJoCo or rendering is missing, so its
  tests cannot silently all skip.

- **Voice commands, PR 2b: speech recognition with Vosk, and the voice tool** (`feature/voice-vosk`).
  `rl_hardware.voice.vosk_recognizer.VoskRecognizer` puts Vosk (offline, on the CPU, restricted to the grammar's words
  plus `[unk]`) behind `SpeechRecognizer`; `open_vosk(model_dir, settings)` loads a model from a path only (never the
  network), refuses any rate but 16 kHz and any grammar word the model lacks. Partials pass on when they change, a
  final's confidence is its lowest word confidence, empty finals report nothing, and `Transcript.speech_end_ns` gives
  when speech ended. A new `voice` extra (`vosk>=0.3.45`, Linux only; `setup.sh` adds it on Linux; CI does not install
  it, and its tests run where `RL_VOSK_MODEL` points at a model). Stop words are configurable
  (`VoiceSettings(stop_words=...)`), and one rule (`VoiceSettings.intent_of`) decides what the dispatcher acts on.
  `python -m rl_hardware.voice devices | transcribe | listen`: `transcribe` scores recorded clips (recognised share,
  false accepts, stray stops, delay, speed, memory); `listen` is a dry run on the real `DifferentialDrive` over a fake
  motor board (`--drive-config` required, `--drive` refused until PR 2c), and reopens the microphone after lost audio.
  On synthetic clips on the Jetson: 12 of 12 commands, no false accepts, one stray stop; a final 0.7-0.9 s after speech
  ends, a partial "stop" usually within about 240 ms; 6% of real time on one core, 184 MB. A voice stop is not instant,
  and the physical stop and the drive's watchdog stay the safety path. `TESTING.md` `VOICE-3` (recognition and stray
  halts with the motors running) and `VOICE-4` (live latency), for the maintainer.

- **Voice commands, PR 2a: a real microphone through `arecord`, WAV clips and resampling**
  (`feature/voice-arecord-wav`). `rl_hardware.audio.arecord_microphone.ArecordMicrophone` runs ALSA's `arecord` as a
  child process (an argument list, no shell, `LC_ALL=C`, a leading `-` and relative `PATH` entries refused) and reads
  exact frames with a timeout. Capture times come from a lower bound on the stream's start that may rise only 200 ppm,
  and only on reads with less than one period waiting, so frames look at most one period fresher than they are: a reader
  5% slower than real time halts the loop for lag at 4.65 s, before any overrun. arecord's `overrun!!!` lines become
  `dropped`, placed after all audio already buffered (audio from before the gap keeps its true age), and a wrong-rate
  device is refused. A dead or hung `arecord` raises `MicrophoneError`, which halts the loop; closing it terminates,
  kills and reaps the process. `list_capture_devices()`. `rl_hardware.audio.wav` (`read_wav`, `write_wav`, `play_wav`)
  and `rl_hardware.audio.resample` (windowed sinc, about 100 dB down from 8 kHz). `TESTING.md` `VOICE-2` (arecord probed
  on the board; clips and motor noise with a USB microphone still to record). No new dependency. Next: Vosk (2b), the
  real drive (2c).

- **The virtual robot loads an external robot model, PR 2: `--check-model`, a room sized to the robot, and a page
  for downstream projects** (`feature/virtual-robot-model-cli`). `python -m rl_hardware.virtual --check-model
  [--robot-xml F]` prints the wheel radius, wheel base, wheel scales, footprint radius, each sonar's pins and mount and
  each LED's pin, and runs nothing; a refused model lists every problem and exits 3 (`MODEL_REFUSED_EXIT`; argparse
  keeps 2) on every path, with no traceback. `RobotGeometry.footprint_radius` (NumPy-only `footprint_radius`) is how
  far the robot's colliding geoms reach; with `--robot-xml` the room keeps that clear at the start (`cli.room`), and a
  footprint the 5 x 5 m room cannot hold is refused naming it (a model left in millimetres). Without `--robot-xml`
  the packaged robot keeps the default room, so every seed's room and the `--demo` room are unchanged.
  `docs/external-robot-model.md` walks a downstream project from a CAD export to driving its model; `TESTING.md`
  `VR-3` (run from the editable install; not yet from built wheels). The roadmap item is complete; `--drive-config`
  is a new proposed item.

- **Voice commands, PR 1b: a virtual microphone on the virtual robot, with motor noise**
  (`feature/virtual-microphone-1b`). `rl_hardware.audio.virtual_microphone.VirtualMicrophone` implements `Microphone` on
  any clock: clips are placed on a timeline (overlaps add), a read sleeps the clock until its last sample is captured
  (on the virtual robot that steps the physics), sample times are exact integers, and a reader more than `buffer_ns`
  behind loses the oldest audio and is told how many samples (`dropped`). `MotorNoise` adds a hum per wheel that follows
  its speed (harmonics below Nyquist only) and a hiss that grows with speed, silent at rest; its gains are placeholders
  until real motors are recorded. `rl_hardware.audio.pcm` (NumPy): `to_pcm` rounds and saturates like an ADC, counts
  what fell outside full scale and refuses NaN; `tone`, `white_noise` and `mix`. `VirtualRobot.wheel_rim_speeds()` and
  `spawn_rng()` (the sonars' random streams are unchanged, tested on their generator state). On the virtual robot a
  scripted "robot forward" drives it and a partial "stop" at confidence 0.3 halts it within 20 ms; a recogniser slower
  than real time halts the loop for lag (`TESTING.md` `VOICE-1`). PR 2 adds a real recogniser and a microphone backend.

- **Voice commands, PR 1a: the microphone interface, the intent grammar and a stop that does not depend on the
  model** (`feature/microphone-interface`). `rl_hardware.audio.microphone` defines the `Microphone` protocol: blocking
  reads of 16-bit PCM `AudioFrame`s, each with its capture time on a clock. `rl_hardware.voice` turns a recogniser's
  `Transcript`s (the `SpeechRecognizer` seam; `ScriptedRecognizer` for tests) into `Stop`, `Resume`, `Move` and
  `Lights` intents with `parse_intent`, from a fixed grammar behind a wake word. `VoiceDispatcher` applies them to a
  drive and a light, and `listen` runs one step of the loop. A stop word halts at once, partial or final, at any
  confidence, with or without the wake word; a move needs a final transcript at `min_confidence`, the wake word and
  an exact phrase. A move or turn is leased (3 s at most, `MAX_LEASE_NS`). The loop halts on lag over 250 ms, lost
  audio, a microphone or recogniser error, or a frame on another clock. A resume releases only voice's own halt:
  `DifferentialDrive.halt()` now returns whether the call set the latch. Standard library only; no recogniser yet.
  `rl_hardware.values` holds the number checks that the drive, LED, motor plate and drive config repeated. PR 1b
  adds a virtual microphone with motor noise on the virtual robot; PR 2 a real recogniser (the maintainer's choice of
  model).

### Fixed

- **The explorer blacklists ghosts: targets against a surface that vanish on approach and reopen from afar**
  (`fix/frontier-reopen`). From afar, lidar rays grazing a surface leave its cells free and a target 0 to 0.034 m
  from it reads reachable; up close the cells read occupied, the target falls in the inflation band and its cluster
  drops out of the search while its cell is still a frontier cell; driving away, it reopens and outscores the real
  frontier, so the robot shuttled between the two until the timeout (tuning layout 12120 on SLAM: 62 switches,
  2499 steps; judged layouts 80486 on SLAM, 80017 and 80126 on the true pose: timeouts with 69 to 76 switches, none
  blacklisted). `FrontierExplorer` now counts a *vanishing* (a target not expired, its cell still a frontier cell,
  with no frontier found continuing it) against the nearest place within `match_radius`, and at
  `ExplorerParams.vanish_limit` (new, default 2) blacklists the disk around the target and its whole cluster as last
  chosen, again at every later vanishing there. A target explored away or outscored is never counted.
  - Replayed: 12120 `E-slam` completes in 504 steps with 14 switches; 80486 `E-slam`, 80017 and 80126 `E-truepose`
    complete in 340, 516 and 289 steps, one blacklisting each.
  - Tuning A/B on layouts 12000 to 12199 (`TESTING.md` `EXPL-1`, frozen copies of `origin/develop` ea6fd79 and the
    fix; tuning, not judged): `E-slam` and `E-truepose` 200 of 200 on both, no premature stop, coverage median,
    5th percentile and least unchanged (0.993, 0.983, 0.912 and 0.997, 0.986, 0.914), median distance and time
    unchanged (11.4 m, 28.5 s and 11.4 m, 28.1 s), mean distance 12.47 to 12.10 m and 12.16 to 11.85 m;
    blacklistings 7 to 28 and 5 to 29, of which 3 and 6 runs changed, every one shorter (12120 on SLAM 83.7 to
    18.6 m, 12082 on the true pose 48.0 to 16.3 m) with coverage within 0.0011; no layout lost more than 0.01 of
    coverage. `E-oracle` and `E-edge` play exactly as before.
  - `docs/benchmarks/exploration_results.md` stays the judged record of commit 47caffb's explorer; its rerun on fresh
    layouts, and a mapping fix for the grazing rays themselves, are roadmap follow-ups.

## 2026-12-10

### Added

- **Hardware and ROS 2, PR 2: the ROS 2 Jazzy navigator and sim bridge nodes** (`feature/ros2-nodes`).
  `rl_ros.nodes.navigator` runs `NavigatorCore` on `/scan` and `/odom` and publishes `/cmd_vel`, the SLAM map, pose,
  plan, status and TF `map -> odom`; `rl_ros.nodes.sim_bridge` runs the simulator on a seeded layout as the robot; the
  ament package `ros2/rl_ros_bringup` holds `sim.launch.py`, the parameter files and an RViz configuration. rclpy comes
  from ROS 2's apt packages, never pip. Receipt times and the watchdog run on a steady clock (with `use_sim_time` the
  watchdog froze when a replayed bag ended, leaving the last command standing); a one-shot timer publishes the zero
  command exactly `scan_timeout` after the last stepped scan (`NavigatorCore.watchdog_deadline()`); Ctrl-C and
  SIGTERM publish a zero before the node exits; `map -> odom` resumes after the ROS clock jumps back. Integer
  parameters (`v_max:=1`) are read as floats, and a missing `start_pose` or `arena_size` exits with status 2 and one
  line naming it. The base driver must still stop on its own when `/cmd_vel` stops: a killed or hung navigator sends
  no zero (`docs/navigation.md`).
  - Run headless on the Jetson Orin Nano with Jazzy from apt (`TESTING.md` `ROS-1` to `ROS-3`; one layout, single
    runs, not a benchmark): layout 12000 explored to `complete` 15.4 to 15.6 s after `exploring` in 4 runs (a fifth
    run's status echo joined late and is not counted); `/scan` at 10.00 Hz, `/cmd_vel` at 9.96 to 10.08 Hz, step
    median 16 to 24 ms, worst 49 to 69 ms, no scan dropped; navigate mode `reached` its goal 8.4 s after it was sent,
    the true pose 0.227 m from it (the 0.2 m radius is on the SLAM estimate); killing the bridge gave a zero command
    0.22, 0.28 and 0.28 s later and no other command after it; a restarted bridge gave `lost` 1.6 s after it started; a
    replayed bag went `stale` with a zero 0.05 s after the player exited; after a `kill -9` of the navigator nothing
    more was published, and the simulated robot stopped 0.47 s after the last command on its own `cmd_timeout`.
    RViz on a display not yet opened.
  - `tests/test_ros_nodes.py` (31 tests) runs under Jazzy only (`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`; skipped in CI);
    163 ROS tests pass there. 44 mutations tried (38 in the nodes under Jazzy, 6 in the cores), all caught.
  - `rl_navigation.sim.streams` defines the seeded runs' `LAYOUT_STREAM`, `WORLD_STREAM` and `ENCODER_STREAM` and
    `episode_rngs` once (they were written in the exploration and planning comparisons, and the bridge would have been
    a third copy).

- **The virtual robot loads an external robot model, PR 1: the model contract and its checks**
  (`feature/virtual-robot-model-file`). A downstream project passes its own MuJoCo model (`robot_xml=`,
  `--robot-xml`), meshes from a CAD export included, and gets the emulated motors, sonars and LEDs on it. The
  contract is written once, in `rl_hardware.virtual.world`'s docstring; `RobotModelError` lists every problem per
  stage. Refused: mesh or non-cylinder/sphere wheels, a wheel body without exactly one hinge, a wheel motor that is
  not a velocity actuator on its joint or has gear 0, wheels not welded to the base, swapped or unequal wheels, wheels
  off one axle or a geom off its hinge axis, and arena names. Wheel direction and speed follow the model's axis and
  gear (`RobotGeometry.wheel_scale`), and `params=None` takes the model's wheel base. A second test model (an OBJ
  shell, nested wheels, both axes reversed, gears -2 and 1, one sonar, two LEDs) runs the driving, sonar and LED
  tests beside the packaged one. CI does not install the `virtual` extra (the maintainer's decision, 2026-12-10): its
  NumPy-only checks run there, the MuJoCo tests run locally. PR 2 adds `--check-model`, a room sized to the robot and
  a worked page for downstream projects.

## 2026-12-09

### Added

- **Hardware and ROS 2, PR 1: the navigation nodes' logic without ROS, in a new distribution `rl-ros`**
  (`feature/ros2-navigator-node`). `rl_ros.navigator_core.NavigatorCore` runs `SlamNavigator` (navigate to a goal in
  `map`) or `SlamExplorer` (explore) on scans and odometry and gives a velocity command, the map, the pose and
  `map -> odom`; `rl_ros.sim_robot.SimRobot` is the 2D simulator as the robot; `rl_ros.convert` and `rl_ros.messages`
  carry the ROS message shapes. Nothing imports rclpy: the ROS 2 Jazzy nodes, launch file and `TESTING.md` rows are
  PR 2. Each scan is paired with the odometry pose interpolated at its stamp (about 1 s of odometry kept); the
  command is zero once `scan_timeout` (0.3 s) has passed since the last scan it stepped (received with its
  odometry), and `SimRobot` stops after
  `cmd_timeout` (0.5 s) without a command; an odometry jump beyond `v_max` times the time elapsed plus 0.05 m is
  `lost`, latched; navigate mode reports `reached` within 0.2 m of the goal on its own estimate.
  - In closed loop on layout 12000 (one seed), the cores give the same commands as the exploration comparison's
    `E-slam` loop to 9.7e-13 over the whole episode, both complete in 157 steps; on a small layout (seed 8) a
    float32-rounded scan still explores to completion (172 steps), and navigate mode reaches its goal in 28 steps,
    the true pose 0.171 m from it. Correctness checks on single episodes, not a benchmark.
  - rl-navigation: `SlamNavigatorParams.goal_radius` (opt-in, default None, so judged results are unchanged) and
    `rl_navigation.planning.tuned_params`, the tuned navigator and follower settings built once.
  - CI's `Packages` job also runs the four `tests/test_ros_*.py` files (127 tests) from the rl-ros wheel on NumPy 1.26,
    ROS 2 Jazzy's; they pass on Ubuntu's apt NumPy 1.26.4. 38 mutations tried, all caught.

- **Frontier exploration, PR 3: the judged run, the teaching page and its figures; the item is complete**
  (`feature/frontier-results`). The robot maps an unknown arena with no goal: `SlamExplorer` runs SLAM, picks a
  reachable frontier on that step's map and drives there through the `Navigator` until none is left (PRs 1a to 2,
  2026-12-08). The maintainer registered ten gates on `E-slam` from the tuning run before layouts 80000 to 80499 were
  read; the judged run (`TESTING.md` `EXPL-2`, frozen clone of 47caffb; `docs/benchmarks/exploration_results.md`) passes
  8 of 10: 499 of 500 complete (one timeout), no collision, no premature stop, least clearance 0.158 m, coverage median
  0.9938 (p5 0.9849), occupied precision mean 0.9980, coverage 0.0017 below `E-truepose` on average. The median distance
  and time ratios to `E-oracle` **fail** at 1.493 and 1.533 against 1.461 and 1.472. SLAM is not the cause (`E-slam`
  drives 1.008 times as far as the same explorer on the true pose, which is at 1.458 and 1.506 against `E-oracle`); the
  tuning median's own 95 % interval (1.309 to 1.491 in distance) held the bound, which the rule simulated without that
  error; why the explorer drives about 1.5 times the true map's tour is not tested. Reported only: surface recall mean
  0.718; `E-big` (10 × 10 m) 497 of 500 (tuning, layouts 12000 to 12199: 199 of 200, coverage median 0.992); step time
  on one core, sliding 10-step p99 22.61 ms, worst 69.3 ms. New: the teaching page
  `docs/learn/navigation/exploration.md` and three figures (`scripts/exploration_figures.py` through
  `make_doc_media.py`, layout 12000). The follow-ups (frontiers reopening on round obstacles, whose signature the three
  timeouts share; walls closing narrow passages; ratio gates and the 1.5 times tour; a rooms-and-doors generator; a
  learned policy) are a new roadmap item.

## 2026-12-08

### Added

- **Frontier exploration, PR 2: the evaluation tool and the tuning run** (`feature/frontier-evaluation`).
  `compare_explorer.py` runs the explorer on seeded layouts and reports, per row, completion, the share of the reachable
  free space mapped, map precision and recall, distance, time, clearance and step times, and pairs the rows layout by
  layout. The rows: `E-slam` (the product, on its own SLAM), `E-truepose` (the same explorer on the true pose, the
  reference for map quality), `E-oracle` (the true map's frontiers, the reference for distance and time) and `E-edge`
  (hand-built arenas: a 0.5 m corridor, a 0.6 m door, a room behind a 0.15 m gap, lidar dropout). It writes only where
  it is told and refuses records of mixed provenance. Tuning on layouts 12000 to 12199 (`TESTING.md` `EXPL-1`, not
  judged): `E-slam` completed 200 of 200 with no collision, coverage median 0.9935 (p5 0.983), occupied precision mean
  0.998, median distance and time ratios to `E-truepose` 1.010 and 1.009 (slower on 105 of 197 layouts, sign test p
  0.20) and to `E-oracle` 1.400 and 1.407. The claim written before the run that wall-surface recall would reach 0.95
  failed: 0.715 on SLAM against 0.976 on the true pose, so pose error costs it; it is reported, not gated. The 10 × 10 m
  row's tuning is in PR 3's entry.
  - Fixed on the way: a target blacklisted while the robot stood in an obstacle's inflation band was kept and banned
    again every 32 steps until the timeout (81 bans on one layout); it is now dropped. An episode's step count no
    longer includes the final call that drives nothing.
  - `run_provenance.mixed` is shared by `compare_planner.py` and `compare_explorer.py`; `sliding_means` moved to
    `rl_navigation.estimation.averages` (its `period` is now required), beside a new `mcnemar_p`;
    `mapping.evaluation.dilate` and `score_cells` are public.

- **Frontier exploration, PR 1b: the explorer** (`feature/frontier-explorer`). `rl_navigation.autonomy.SlamExplorer`
  maps an unknown arena with no goal: each step it runs SLAM, lets `rl_navigation.planning.FrontierExplorer` choose a
  frontier on the step's own map, and drives there through the `Navigator`, on the step the target is chosen. The
  explorer re-evaluates once a second, and at once when its target closes or is reached; it keeps its target unless
  another frontier scores more than 25 % more, so it does not swing between two equal ones; it blacklists, for the rest
  of the run, a target still open 5 steps after arrival (a frontier that never closes), one past its time budget (2 d /
  v_max + 10 s), and one the navigator finds no path to for a whole turn (32 steps). It stops, with zero commands for
  good, when 3 evaluations in a row find nothing reachable (an evaluation off the map, or in an obstacle's inflation
  band while a target is kept, does not count); also on a 3000-step timeout or when SLAM is lost. In the end-to-end test
  (one seeded 3 × 3 m layout, 3 obstacles) it completes in 172 steps with the whole reachable space mapped and no
  collision. 44 mutations, all caught. The evaluation on fresh layouts is PR 2.
  - `Navigator.retarget(goal | None)` replaces the plan and keeps its counters; a navigator with no goal commands zero.
    `SlamNavigator.step` is now `perceive()` then `command()`, with the same behaviour, and its goal is optional.

- **Frontier exploration, PR 1a: finding reachable frontiers** (`feature/frontier-exploration`).
  `rl_navigation.planning.frontiers.find_frontiers` reads the planner's window of the SLAM grid and returns the
  frontiers the robot can reach, each with a target cell, its distance, the unknown area near it and a score
  (area × e^(−λ · distance)). Unknown pockets smaller than the robot (fewer than 13 cells at 5 cm, the gaps between
  the lidar's beams near its 4 m range) count as seen and passable; frontier cells are grouped into 8-connected
  clusters, kept when they span at least the robot's diameter; a cluster is reachable only through space already seen
  free, on the navigator's own grid at its smallest inflation: a mapped gap passes only when a cell centre lies more
  than the robot's radius plus half a cell from both sides, 7 cells (0.35 m) at 5 cm for a 0.1 m radius. When the
  robot stands in an obstacle's inflation band, the search starts from the navigator's escape bubble, so it does not
  see an explored arena that is not. 33 mutations of the new rules, all caught. Not yet driven:
  the explorer that uses it is PR 1b.
  - `rl_navigation.sim.flood_distances` (ring distances; `connected` shares its ring step),
    `planning.grid.escape_bubble`, `cell_distances` and `base_inflation` (the navigator's escape helpers, now
    shared), `OccupancyMap.window_state()`. `connected` and `flood_distances` read an integer grid as booleans and
    refuse a start or goal outside the grid, which before wrapped round.

- **Motor driving: rehearsing the calibration on a simulated plate** (`feature/motorplate-simulate`). Every
  `motorplate_cli` command takes `--simulate`: the real driver runs on `rl_hardware.motorplate_sim.SimulatedPlate`
  (the plate simulated at its pins, with two simulated wheels on channels 2 and 3), touching no pin or SPI device, so
  `MOT-1` and `MOT-2` can be rehearsed on any machine (`TESTING.md` `MOT-0`). It prints `SIMULATED` first, runs in real
  time (`rl_hardware.fake_gpio.PacedClock`) unless `--fast`, prints after each `spin` the count a person would make
  (a quarter turn, give or take, from a printed `--seed`), and presses Ctrl-C itself in `spin --breakaway`.
  `drive_calibration --compare-simulated` puts each fitted dead zone and top speed beside the truth.
  - `rl_hardware.wheel_model`: `MotorModel` (moved from the virtual robot, still importable there) and `WheelTruth`,
    a wheel per sign of duty with its inversion and breakaway (static friction, with hysteresis).
  - `rl_hardware.drive_config.drive_settings` is now the one rule from per-wheel values to the `[drive]` lines, used
    by the fit and the truth alike.
  - **Corrected**: the wheels may be on any two channels. PR 3b-1 refused wheels on different pairs, reading the
    pi-plates library's `(speed * 5) >> 3` on M1 and M2 as five eighths of the power; the library takes 0 to 100 %
    on every motor, so it is that pair's full power on a coarser PWM. M3 and M4 are recommended; `MOT-2` checks it.
  - A teaching page, [Motors](docs/learn/navigation/motors.md), with two figures drawn from the simulation by
    `scripts/motor_figures.py` (`make_doc_media.py`'s new `motor` recipe; the figures' shared look moved to
    `scripts/figure_style.py`, the sonar images unchanged byte for byte).
  - 23 tests in three new files and more in the tool, calibration, settings, clock and media tests; a whole `MOT-2`
    rehearsed through the tool finds each dead zone within its interval and each top speed within 5 %; 27
    mutations, all caught. Not yet run by the maintainer.

- **Motor driving, PR 3b-1: spinning the lifted wheels and fitting the drive** (`feature/motorplate-spin`).
  `python -m rl_hardware.motorplate_cli spin` runs one motor at a duty for a set time while you count wheel
  revolutions (`--yes-wheels-lifted` is required; it ramps up, settles, then says when to start and stop counting), or
  with `--breakaway` steps the duty up until Ctrl-C says the wheel turned. `python -m rl_hardware.drive_calibration
  --spins <csv> --wheel-diameter <m>` fits each wheel and direction (wheel speed against duty, by least squares, with
  95% intervals) and prints the `[drive]` settings: dead zones, gains, `max_wheel_speed` and inversion
  (`TESTING.md` `MOT-2`).
  - `DriveParams` takes a dead zone per wheel (`left_dead_zone`, `right_dead_zone`; unset means `dead_zone`).
  - `rl_hardware.drive_config` reads a robot's drive settings from a TOML file (`[drive]`, `[odometry]`,
    `[motorplate]`) and refuses an unknown key, a wrong type or range, a watchdog no longer than the period, and
    left and right channels that are the same.
  - The straight-line fit and its intervals moved from the sonar calibration to `rl_hardware.line_fit`, shared by
    both. The tools' argument checks moved to `rl_hardware.cli_args`.
  - 55 tests in four new files and 35 more in the drive, tool and convention tests; 34 mutations, all caught. Not
    yet run on the robot; the floor runs (`drive`, `MOT-3`) are PR 3b-2.

- **Motor driving, PR 3a: the Pi-Plates MOTORplate driver** (`feature/motorplate-driver`). `rl_hardware.motorplate`
  drives the plate's four DC motors as a `MotorBoard`, so `DifferentialDrive` runs on it unchanged; the protocol is
  that of the pi-plates library 11.0 (FRAME on header pin 22, SPI0 chip select 1, four-byte commands with the
  library's rates and waits). `rl_hardware.spi` is an SPI interface beside the GPIO one, and `rl_hardware.linux_spi`
  its spidev backend with the standard library alone (no new dependency or extra).
  - Opening checks that the plate answers at its jumpered address, then resets it, which stops every motor at once.
    The plate's own acceleration is always 0 (the drive ramps, and the plate ignores a speed change while it ramps);
    every write while running is sent as a SPEED and every 0 as a STOP, so a lost SPEED or STOP is corrected on the
    next tick (a lost CONFIG or START is not; `MOT-2` checks whether the plate takes a CONFIG while running).
    One lock per operation keeps frames whole; closing stops all four motors whatever fails.
  - The plate has no failsafe: after `kill -9` its motors keep their last speed. `python -m
    rl_hardware.motorplate_cli stop` resets it and stops them; `probe` reads its ID and revisions without driving a
    motor (`TESTING.md` `MOT-1`, with the motor supply off).
  - `rl_hardware.motorplate_device` simulates the plate at its pins, and the tests run the driver and the drive on
    it: 104 tests, and 52 mutations of the driver, the simulated plate, the spidev backend and the tool, all caught.
    Not yet run on the robot.

- **Headless Godot on the Jetson (probe)** (`docs/godot-probe`): Godot 4.7.2 with .NET (the official linux arm64
  mono build, with the .NET 8.0.428 SDK, both unpacked under a scratch folder, nothing installed system-wide or into
  `.venv`) runs headless on this aarch64 machine and builds its C# project headless. On a 2D stand-in arena (the
  game's arena is not on this machine: 1 player bot and 4 enemies as `CharacterBody2D`, 2 ray casts and a scripted
  decision each per tick), the editor binary with a Debug C# build reached 2,090 to 2,220 ticks a second in one
  process and 7,818 in total with 4 processes in parallel, starting in 0.6 s and holding about 205 MB each. A
  stdin and stdout line protocol costs about 30 µs a round trip, against about 450 µs of game work a tick; with a
  decision every 6 ticks, 4 processes gave 1,396 decisions a second. Settled: the game trains on the Jetson, not
  on a Windows machine across the network. The game is 3D with more agents, so expect several times the cost per
  tick; measure its real arena before the `rl_<game>` challenge's runs. Training and policy inference were not
  measured.

## 2026-12-07

### Added

- **Motor driving, PR 1 of 3: the motor interface and a differential drive** (`feature/motor-driving`).
  `rl_hardware.motors` is the interface a motor board implements (`MotorBoard`, `MotorChannel`: a signed duty in
  [-1, 1] per channel); `rl_hardware.fake_motors.FakeMotorBoard` records every duty and refuses a held channel, a duty
  outside [-1, 1] or NaN. `rl_hardware.drive.DifferentialDrive` turns the navigation stack's `(v, omega)` into two
  duties with `WheelOdometry`'s kinematics, the model the simulator and the estimators use.
  - A command beyond `max_wheel_speed` is scaled down on both wheels together, keeping the arc; the wheels ramp by at
    most `max_accel` with one shared fraction, so they arrive on the same tick (from rest the arc is kept), and a
    reversal stops at exactly 0 first; then each side's gain, the dead zone, a clamp to [-1, 1] and the side's
    inversion.
  - Safety: `halt()` writes 0 at once and ignores commands until `resume()`; a watchdog writes 0 on the first tick
    `watchdog_ns` after the last command (not latched); `start()` ticks on a daemon thread so the watchdog runs when the
    command source stalls; one lock, so a halt cannot be overwritten by a tick in flight; `close()`, a `with` block and
    an exit hook write 0 and release both channels whatever fails. The watchdog is in-process: after `SIGKILL` or a
    crash it is the board's failsafe, to be measured in PR 3.
  - No new dependency. PR 2 is a virtual robot in MuJoCo that these drivers run on unchanged; PR 3 the Pi-Plates
    MOTORplate backend.
  - Tests: `tests/test_motors.py`, `tests/test_drive.py` (the thread tests stable under full CPU load, 6 of 6 runs);
    25 mutations, all killed.

- **Motor driving, PR 2 of 3: a virtual robot in MuJoCo** (`feature/motor-virtual-robot`). `rl_hardware.virtual`
  runs the robot's drivers unchanged on a simulated two-wheeled base: the motor board, the HC-SR04 sonars and the LEDs
  are emulated behind the interfaces they use on the robot, in a navigation simulator room built in MuJoCo.
  - One `VirtualClock` is the master: the physics step (2 ms), the drive's tick and any repeating action are clock
    actions, and a blocking driver call (`HcSr04.measure()`, `Led.play()`) advances the world, so the drive keeps
    ticking and the watchdog keeps watching during a ping, as on the robot. A sonar hears the 2D arena from the MuJoCo
    site's pose at its trigger.
  - `python -m rl_hardware.virtual --seed N` opens MuJoCo's viewer: Up/Down and Left/Right nudge the speed and turn
    rate, Enter halts, Home resumes, End blinks the LED; sonar ranges print every 250 ms. `--headless --seconds N`
    runs without a window. `--robot-xml` takes another model with the same named elements.
  - Measured on the packaged base: a straight run follows the drive's own ramped speeds within `v·tau` + 1 mm
    (tau about 1.5 ms), the wheels roll without slip at a steady speed (under 0.5 %), a turn loses about 2 % of its
    heading to wheel scrub. The viewer was run on a virtual screen (Xvfb) with keys sent by `xdotool` (TESTING.md
    `VR-1`); that run found two exit bugs, fixed: drivers closed after the robot's chip had released their lines, and
    leaving before MuJoCo's render thread had stopped, which hung or crashed the process (3 of 3 closes while driving
    before, 0 of 10 after). The camera follows the robot; Ctrl-C exits with 130.
  - New optional dependency (the maintainer's decision, 2026-12-07): rl-hardware's `virtual` extra, `mujoco>=4.1`,
    pinned with what it pulls in; `./setup.sh` installs it, CI does not (`needs_mujoco`).
  - Tests: `tests/test_virtual_robot.py` (61), an import scan and a footprint test without MuJoCo; 31 mutations, all
    killed.

- **Virtual robot recording: `--record`, key scripts and `--demo`** (`feature/virtual-robot-record`, stacked on
  `feature/motor-virtual-robot`). `python -m rl_hardware.virtual --record out.mp4 --seconds N` renders the virtual
  robot offscreen (no display; EGL on Linux unless `MUJOCO_GL` is set) to a new H.264 MP4: a camera following the
  robot, MuJoCo's text overlay with the time, wheel speeds, halt, LED and latest sonar line, the current key caption,
  and a map of the room with the robot's path. Frame k is at exactly k / fps virtual seconds.
  - `--keys FILE` presses keys at set times (`<seconds> <key>[*<count>] ... [# caption]`, refused naming the line)
    through the queue the viewer's keyboard feeds, so a scripted halt drops motion keys as a pressed one does; it
    works with the viewer, `--headless` and `--record`. `--demo` plays the packaged `demo.keys` (seed 3, 19.5 s).
  - The demo recorded at 1280 x 720, 30 fps (585 frames) in 6.6 s on the Jetson Orin Nano, a 0.3 MB MP4.
  - The MP4 writer moved to `rl_navigation.video` and pushes frames one at a time (`VideoWriter`), so a recording is
    never held in memory; `localization_video` is unchanged. `rl_hardware` may now import `rl_navigation.video`
    (a test pins the three modules it may use), and its `virtual` extra adds `imageio-ffmpeg>=0.4.0`, already pinned.
  - 59 tests in two new files (key scripts, frame times at 30 and 24 fps, the inset, the overlay and its state text,
    the refusals: an existing output, odd or tiny sizes, a non-positive or non-finite duration or rate, a malformed or
    late key) and import and packaging checks; 44 mutations, all caught.

### Changed

- **README front page: a clip and three headline numbers first** (`docs/readme-headline`, stacked on the motor PR).
  The README opens with the TD3 navigation clip and three measured results, each linked to its report: 499 of 500 fresh
  layouts reached by the A\* navigator driving on its own lidar SLAM pose and map, with no collision (TESTING.md
  `PLAN-7`); 96 % of evaluation rooms reached by TD3 after 100,000 steps (100 greedy episodes on each of 5 seeds); and
  CartPole-v1 solved by PPO on 5 of 5 seeds within 200,000 steps, all 5 holding. The caveats moved, unchanged, to a new
  "Status and limits" section, which adds that the SLAM-driven navigator misses two of its registered gates.

## 2026-12-03

### Added

- **Navigation without ground truth, PR 3 of 3: judged, completing the item** (`feature/nogt-judged`, stacked on PR 2).
  The navigator steered on the scan-matching SLAM front end's own pose and map, with nothing in the loop reading the
  simulator, judged once on fresh layouts 70000 to 70499 from a frozen clean checkout of `052090d` against gates S1 to
  S6 the maintainer registered on 2026-12-03 from the tuning, before those layouts were read (TESTING.md `PLAN-7`;
  `docs/benchmarks/planning_results.md`, "SLAM rows").
  - `S-slam-c` and `S-slam-d` each reach 499 of 500 (both time out on 70087, which the true-pose rows reach; McNemar
    p 1.0), with no collision, none lost and no undetected divergence; least clearance 0.187 and 0.178 m; position
    RMSE 22.1 and 22.4 mm on average; one loop step 18.9 and 20.2 ms sliding p99 alone on one Jetson core, worst step
    48 ms (gate 22 and 100 ms). S1, S2, S4 and S6 pass on both rows, S3d and S5c pass.
  - **Two gates fail**, recorded as failed with no retune and no gate change (the maintainer's decision, after FMAP-1
    and PLAN-5): S3c, the continuous row's median time to goal 1.031 times the true pose's (6.7 against 6.5 s; bound
    1.016; per layout the median ratio is 1.000, SLAM about 0.16 s slower on average); S5d, the discrete row's p95 of
    per-episode position RMSE 33.84 mm against 33.0. Both, layout 70087, relocalisation after a halt and a
    grid-alignment question from the noisy-start row become roadmap follow-ups.
  - Reported only: `S-slam-c-noisy`, starting 5 cm and 0.05 rad off with the goal in that frame, 499 of 500, 11.0 mm.

- **LEDs on the GPIO header, completing "GPIO pins and LED lights"** (`feature/gpio-led-layer`, stacked on the
  `gpiod` backend; PR 2 of the item). `rl_hardware.led.Led` drives an LED on any output line, active-high or
  active-low: on, off, toggle, and `Pattern` blinks (`Pattern.blink(hz, duty, repeat)`) played against absolute
  deadlines on the clock it is given, so they do not drift; a step a stall made late is skipped, not replayed, keeping
  the phase. `start()` and `stop()` play on a daemon thread; `close()` and leaving a `with` block always leave the LED
  dark and the line released, and report a pattern error without hiding the exception already propagating.
  `python -m rl_hardware.gpio_cli blink --pin N --hz H` blinks one, after checking the board and that no other
  process holds the line; Ctrl-C, SIGTERM and SIGHUP leave it dark.
  - The item's code is complete. Its wired rows (TESTING.md `GPIO-2` to `GPIO-5`: the blink rate on a real LED, kernel
    edge timing on a loopback, release on exit and a busy line) are written and not yet run; they move to the first
    wiring session, in "Sonar sensor library (HC-SR04)" (the maintainer's decision). Brightness through the PWM pins is
    its own item, "LED brightness (PWM)", blocked on the pinmux.
  - Tests: `tests/test_led.py`, the CLI tests on a virtual clock (stable under CPU load, 6 of 6 loaded runs); 40
    mutations, all killed.

- **The Jetson's GPIO header from Python: a pin map and a `gpiod` backend** (`feature/gpio-pin-map-backend`, stacked on
  the `rl-hardware` move; PR 1 of "GPIO pins and LED lights"). `rl_hardware.linux_gpio.GpiodChip` implements the
  existing `GpioChip` interface over the kernel's GPIO character device with libgpiod's binding, `gpiod` 2.6, the new
  `rl-hardware[gpio]` extra (not installed by CI). Edges carry kernel timestamps on CLOCK_MONOTONIC.
  - `rl_hardware.pin_map` (`Pin`, `PinMap`) and `orin_nano_pins` name each header pin three ways (header number,
    board name, kernel line name) for the Jetson Orin Nano and NX header: 22 GPIO pins, cross-checked against this
    board's line names, and the non-GPIO pins refused with the reason. `python -m rl_hardware.gpio_cli list` prints
    them with whether each line is free, without requesting any.
  - Safety: lines are inputs unless asked; a line another process holds raises `LineBusyError` naming its holder; an
    output is set back to an input before release, every line is released on close, on an exception and at exit,
    and `exit_on_signals()` (opt-in) lets SIGTERM and SIGHUP unwind the same way. What the kernel leaves on a pin
    after SIGKILL is a measured `TESTING.md` row, not assumed.
  - Tests: one contract suite runs over the fake chip, a stub of `gpiod` built from the probed behaviour, and, with
    `RL_GPIO_HARDWARE=1`, the real chip; 23 mutations, all killed. The read-only checks passed on the robot; the
    wired ones (`GPIO-3` to `GPIO-5`) are not run yet.

- **Navigation without ground truth, PR 2 of 3: SLAM rows in the planning comparison, tuned**
  (`feature/nogt-slam-rows`, stacked on PR 1). `compare_planner.py` plays `S-slam-c` and `S-slam-d`: the navigator
  driven on the scan-matching SLAM front end's own pose and map through `SlamController`, which reads only the lidar
  scan and an encoder reading drawn from the executed command, never the simulator's state (a blind test swaps every
  truth source for one that fails when read). Beside them, reported only, `S-slam-c-noisy` starts from a pose 5 cm and
  0.05 rad off, with the goal and arena given in that start frame.
  - The report adds lost, pose-error and undetected-divergence columns (a position error over 0.15 m before any halt)
    and a section pairing each S row with `L-true-c` or `L-true-d` on the same layouts. `Gate` gains a reference row
    and a time-ratio bound, and each family its own speed bounds; P and L reports are unchanged byte for byte.
  - **Breaking** for code outside the repository that implements the `Controller` protocol: `reset(env, *, seed)`, and
    the `estimated_pose` and `halted` properties.
  - **Fixed**: `Navigator` raised `IndexError` when the robot had passed its path's end and a new map put that last
    point in the inflation band; it now replans (found by the tuning run).
  - **Tuning** (layouts 10000 to 10199, TESTING.md `PLAN-7`; not a judgment): `S-slam-c` and `S-slam-d` reach 199 of
    200 each (only 10042, the known cell-inflation gap), with no collision, none lost and no undetected divergence;
    position RMSE 22.6 and 22.8 mm on average; median time to goal 1.000 and 1.014 times the true pose and map's; one
    loop step 13.4 and 14.8 ms median, 19.0 and 20.6 ms sliding p99, alone on one Jetson core. `S-slam-c-noisy`: 199
    of 200, 11.5 mm. The maintainer registered the S gates from these before the judged layouts were read; PR 3 judges.
  - Tests: `tests/test_slam_controller.py` and the comparison tests; 41 mutations, all killed.

- **Navigation without ground truth, PR 1 of 3: the robot-side loop** (`feature/navigation-without-ground-truth`).
  `rl_navigation.autonomy.SlamNavigator` runs one control step from plain sensor data, `step(wheel_travel, readings)`:
  the scan-matching SLAM front end's predict and update, a lost check, the planner's map refreshed from SLAM's grid, and
  the `Navigator`'s command at SLAM's pose. Nothing in it reads the simulator (an import whitelist and tests hold it).
  - It commands zero until its first scan is mapped. `LostDetector` halts the robot, latched, after 5 consecutive
    updates without an accepted match (`SlamNavigatorParams.lost_after`). An estimate more than the follower's
    projection window (lookahead plus one step at full speed, 0.20 m) from the one the navigator was last given
    replans.
  - `rl_navigation.planning.OccupancyMap` is the planner's read-only view of an occupancy grid someone else writes,
    cropped to the arena box, so the grid's edge stays the walls; `OnlineMap` is built on it, and its P and L episodes
    are unchanged (a parity test against values recorded before the change). `Navigator.invalidate()` forces a plan on
    the next command. `rl_navigation.slam.frames` holds the arena-frame helpers the SLAM desk tools shared.
  - No harness or report change yet: PR 2 adds the rows and the tuning run, PR 3 the gates and the judged run.
  - Tests: `tests/test_slam_navigator.py`, `tests/test_online_map_parity.py`; 20 mutations, all killed.

- **Frozen-map MCL, PR 3 of 3: judged on a map the SLAM front end built, completing "Localise on a frozen SLAM-built
  map with a likelihood-field measurement model"** (`feature/frozen-map-mcl-eval`, stacked on PR 2).
  `rl_navigation.slam.frozen_map_evaluation` maps a layout once with the scan-matching front end, freezes its grid
  (`FrozenGridMap`) and localizes a second pass of the same layout, with other scans and another start error, with MCL
  at `FROZEN_MAP_SETTINGS` (`model_std` 0.10 m, 16 beams, beam skip at 0.2 m), against the same filter on the truth
  rasterised on that grid's frame. A step is scored only where the true pose lies in the map's observed cells.
  - **Judged** on fresh seeds 401 to 450 against gates the maintainer registered on 2026-12-02 (TESTING.md `FMAP-1`,
    `FMAP-2`); `slam` lost of 50, RMSE excess over the true map, NEES ratio: `360` 0, +0.9 mm, 1.39, passes; `drop30`
    0, passes; `big360` (10 m arena) 11, +5.8 mm, 2.29, passes; `64` 0, -0.3 mm, 2.22, **fails** its ratio gate
    (2.0); `big64` 13, +20.6 mm, 9.98, **fails** its error and ratio gates (+11.4 mm, 3.68), on a map whose mean ATE
    is 65 mm, three times big360's. The true-map filter lost no run on any row. The update takes 9.6 ms median and
    11.8 ms p99 on one Jetson core (gates 15 and 30 ms), passes. Both failures are recorded with no retune and no gate
    change (the maintainer's decision), and become roadmap follow-ups ("Loop closure and SLAM follow-ups").
  - **First run** on seeds 351 to 400, before the start fix: `big360` lost 15 of 50 and **failed** its lost gate (14),
    recorded as failed; the other three complete rows passed. `big64` stopped at seed 366, where MCL refused its start.
  - **Fixed**: a start around a given pose now draws its particles where the map is `passable`, not strictly `free`.
    On a SLAM grid a start within a cell of a mapped surface can read occupied (seed 366) or too close (seed 391,
    0.057 m from a wall); the caller says the robot is there, so the start no longer fails. A global start and
    injected particles still draw where `free`, and a start inside a mapped wall is still refused. On the true arena
    `free` and `passable` agree, so the default filter is unchanged. The fix changes start draws near a surface on
    every row, so every row was rerun on fresh seeds.
  - Tests: `tests/test_frozen_map_evaluation.py`; start tests in `tests/test_likelihood_field.py` and
    `tests/test_mcl_measurement_seam.py`.

### Changed

- **The hardware package is its own distribution, `rl-hardware`** (`refactor/rl-hardware-distribution`; PR 0 of "GPIO
  pins and LED lights"). `rl_navigation.hardware`'s eight modules moved, with their history, to `rl_hardware` in
  `packages/rl-hardware` (0.1.0, unreleased), as ARCHITECTURE.md's move trigger asked once the GPIO item would add LEDs
  and a binding extra. `rl-hardware` depends on `rl-navigation` (the sonar's simulated module and calibration import
  `sim` and `stats`), and nothing in `rl-navigation` imports it. No behaviour changes: imports read `rl_hardware.*`
  instead of `rl_navigation.hardware.*`, and no release contained the old path. `rl-hardware` is tagged after
  `rl-navigation`, whose wheel it requires (`docs/releasing.md`).

## 2026-12-02

### Added

- **Lidar rows in the planning comparison** (`feature/planning-lidar-rows`; "Planning follow-ups"). `compare_planner.py`
  plays four new rows on the robot's 360-beam lidar, `L-true-c`, `L-true-d`, `L-online-c` and `L-online-d`, beside the
  HC-SR04 `P` rows, which stay the default and whose report is unchanged byte for byte. One table, `SENSOR_PRESETS`,
  gives each sensor its environment and its map's log-odds model; gates are data per row family (`GATE_SETS`); policies
  pair only with planners on their own sensor; the report adds a median time to goal when lidar rows are played; and
  `rl_navigation.sim.ROBOT_LIDAR_BEAMS` (360) replaces the SLAM evaluation's literal. These rows are the baseline the
  proposed "Navigation without ground truth" item compares against.
  - **Judged once** on fresh layouts 60000 to 60499 (TESTING.md `PLAN-6`; `docs/benchmarks/planning_results.md`), from
    a frozen clean checkout of the branch's first commit, `83e7563` (rebased since onto develop `7948942`, which
    changes no file the planning comparison runs), against gates registered 2026-12-01 on tuning layouts 10000 to
    10199: every gate passes. L1 and L2: `L-true-c` and `L-true-d` reach 500 of 500 and play the same episodes as
    `P-true-c` and `P-true-d`. L3c and L3d (at least 98.2 % and 97.6 %, by SLAM-4's binomial rule from tuning's 199
    and 198 of 200; the maintainer's decision): `L-online-c` and `L-online-d` reach 499 of 500 each (99.8 %), with
    no collision; both fail only layout 60166, a timeout. L4 (sliding 10-step p99 at most 15 ms, every step at most
    100 ms, run alone on the Jetson): 2.33, 3.28, 10.88 and 12.67 ms, worst step 64.0 ms.
  - **Reported only:** under `PLAN-2`'s sonar-scaled noise sweep the lidar online map stalls, the discrete planner
    most: 78.8 and 17.4 % at noise 0.2, 43.4 and 1.2 % at 0.4, every failure a timeout and no collision; dropout up
    to 0.4 costs at most 0.2 points. The cause is not investigated; it is a new follow-up in "Planning follow-ups".
  - Tests: `tests/test_planning_comparison.py`, `tests/test_compare_planner.py`; 10 mutations, all killed.

## 2026-12-01

### Added

- **Frozen-map MCL, PR 2 of 3: a likelihood-field map MCL can localize on, and an optional beam skip**
  (`feature/frozen-map-mcl-model`, stacked on PR 1). `rl_navigation.mapping.likelihood_field.FrozenGridMap` freezes an
  occupancy grid (such as `ScanMatchingSlam`'s) and gives MCL each beam's residual as the distance field at the beam's
  end point, clamped at 4σ: Thrun's likelihood field, with no ray cast. Unknown cells are passable for motion and
  unexplained for the measurement; the start and injection draw only on observed free cells.
  - `MclSettings.skip_distance` (default None, off) skips a beam when too little of the settled particle weight
    explains it, with AMCL's rule (weighted by the settled particles rather than counted); when at least
    `skip_error_share` of the beams would be skipped, every beam is kept. On a map built
    by SLAM, unmapped surfaces otherwise make Augmented MCL inject particles and lose the robot: in PR 2's tuning
    (seeds 1 to 50, 360 beams, 16 used, `model_std` 0.05) the run without skip lost 1 of 50 with 314k injections, and
    with skip at 0.2 m none was lost. Tuning, not a judgment: PR 3 registers the gates and judges on fresh seeds.
  - The default filter is unchanged, bit for bit (PR 1's golden, exact); `scan_endpoints` moved to `mapping.beams`,
    and the scan-SLAM golden is exact too.
  - Tests: `tests/test_likelihood_field.py`, `tests/test_mcl_beam_skip.py`; mutations, all killed.

- **HC-SR04 simulation, PR 6 of 6: an opt-in physical sonar in the simulator, completing "HC-SR04 simulation, driver
  and calibration before wiring"** (`feature/hc-sr04-physical-sim`). `RangeSensor` gains `echo_model` (default None,
  the cone model as before) and `rl_navigation.sim` a preset, `hc_sr04_physical()`: `hc_sr04()`'s mounts, limits and
  0.01 m noise, reading the specular echoes of `sim.echoes.ping` with PR 1's `HC_SR04_MODEL`.
  - `read` draws the same standard normal and uniform per reading in the same order, so a run's generator and
    trajectory are unchanged, but they mean other things. The uniform is the amplitude jitter, so a reading is lost
    when the echo is too weak, and `dropout_prob` is ignored. The normal stays the timing noise on the physical
    range. `true_ranges` stays the cone, the estimators' measurement model, so a filter meets the mismatch a real
    sonar would give it.
  - It is a pessimistic sensor for simulation, not a calibrated one: the model's constants are placeholders and every
    surface is perfectly specular. In the plan's probe (10 seeds, placeholders), about 55 % of its readings disagreed
    with the cone model by more than 5 cm or were lost, against 2 % lost under `hc_sr04()`, and the cone-model EKF
    lost 10 of 10 runs. That probe is not a published result, and no gate was rerun.
  - `hc_sr04()`, every default, golden test and published number are unchanged; a test pins the cone sensors' reads
    and draws.
  - Tests: `tests/test_sonar_physical_sensor.py` (18 tests); 14 mutations, all killed.
  - **The item, over seven stacked PRs:** a physical model of the HC-SR04 (PR 1), a GPIO interface with a fake chip
    and the module at its pins (PR 2), a `RangeFinder` interface and the driver (PR 3), shared statistics in
    `rl_navigation.stats` (PR 4), the calibration (PR 5), figures of them in the teaching docs (below) and this
    sensor. Wiring a real sensor is now a libgpiod backend, a level shifter and one calibration run ("Sonar sensor
    library (HC-SR04)" in the roadmap, which takes the follow-ups). The filters' sonar measurement model is "Sonar
    SLAM".
- **HC-SR04 simulation: figures in the teaching docs** (`feature/hc-sr04-doc-figures`; the item stays in progress).
  Five figures in `docs/learn/navigation/sim-and-sensors.md`, drawn from the real code by
  `python scripts/make_doc_media.py docs/images/sonar_<figure>.png`, a new `sonar` kind whose drawing is in
  `scripts/sonar_figures.py` (matplotlib, rl-core's `plot` extra; quantized to 64 colours by maximum coverage, since
  median cut lost the colour of a single marker). Each caption's numbers are pinned by `tests/test_sonar_figures.py`;
  21 tests, 11 mutations killed.
  - `sonar_cone.png`: the two-way beam pattern (6 dB down at 16°, first null at 40.9°) and the tilts at which a flat
    wall answers: the main lobe's edge at 28.7° at 1 m, 16.9° at 3 m and 8.4° at 4 m; at 0.1 and 0.2 m a side lobe
    past the null answers too.
  - `sonar_sweep.png`: a sonar at (1.2, 1.4) in a 4 × 3 m room turned through 360° in 1° steps: the cylinder covers
    15.9° of axes and is heard on 36; corners on 78; 67 axes hear nothing.
  - `sonar_echoes.png`: one ping at 35°: the lidar along the axis meets the top wall at 2.79 m, whose echo is 1.6 m
    away, 55° off the axis and 19.7 dB under the threshold; the cylinder (15.6° off the axis, 2.8 dB over) and a corner
    (3.225 m, 5.3° off, 5.6 dB over) cross it; the reading is 1.570 m, the cylinder's 1.553 m plus 4 half-wavelengths.
  - `sonar_timing.png`: the trigger and echo lines over four pings at 0.5 m, 1.5 m, nothing and 3.0 m; each pulse is
    the width the driver measured, the silent one the module's 38 ms timeout.
  - `sonar_calibration.png`: a simulated sensor with scale 1.03, offset 12 mm, noise 4 mm and 5 % dropout (seed 1;
    illustrative values), 40 pings at each of 8 distances: fitted scale 1.0303 [1.0299, 1.0307], offset 11.6 mm
    [10.7, 12.4], noise 3.92 mm [3.64, 4.26], dropout 4.1 % [2.4, 6.8].

### Changed

- **Frozen-map MCL, PR 1 of 3: MCL reads a scan through per-beam residuals and moves particles through `passable`**
  (`feature/frozen-map-mcl`), so a map other than the true arena (PR 2's likelihood field on a SLAM-built grid) can
  plug into `MclLocalizer` without ray casting.
  - The map gives `beam_residuals` (`(P, M)` metres; on the true arena `z - min(z_hat, max_range)`), and the
    localizer applies the beam mixture with `MclSettings`' `model_std` and `z_rand` (`beam_log_likelihoods`), so
    `covariance_scale` stays matched to the settings it was fitted with.
  - `ParticleMap` splits into `ParticleSpace` and `BeamMeasurement`. `free` keeps its strict meaning (the start,
    injection and the EKF); the motion step and the jitter after resampling ask a new `passable`, which is `free` on
    `SensorMap`. In the plan's probes on a SLAM-built map, the strict rule used for motion blocked the true pose on
    1.8 to 5.7 % of steps and doubled the error, so PR 2's grid will make unknown cells passable: a deviation from
    the item's edge case, approved by the maintainer (2026-12-01).
  - The default filter is unchanged, bit for bit: a golden of three default runs (lidar tracking, a lidar kidnap
    with injection, HC-SR04 tracking), recorded at develop `c02d704` before the change, passes exactly on both
    `c02d704`'s source and this branch, and `EST-2`'s seed-101 trials match exactly. No published number moves.
  - Tests: `tests/test_mcl_golden.py`, `tests/test_mcl_measurement_seam.py` (10 tests); 6 mutations, all killed.

## 2026-11-30

### Added

- **HC-SR04 simulation, PR 5 of 6: the calibration** (`feature/hc-sr04-calibration`; the item stays in progress).
  `rl_navigation.hardware.calibration`, a desk tool the package does not import:
  `python -m rl_navigation.hardware.calibration --log pings.csv --report calibration.md`.
  - The log has one row per ping: the measured distance, the incidence, the air's temperature and humidity, the echo's
    width and the status. `log_pings` takes the rows from an `HcSr04` and `write_log` writes them; it takes raw pings
    (it refuses a median, scale or offset), on the fake chip with the simulated module or on a real backend; the
    calibration takes the driver, not a `RangeFinder`, since it needs each ping's width and air.
  - `calibrate` fits, at normal incidence and from ranges recomputed from each row's width and air, so the driver's
    settings do not matter:
    - dropout: the no-echo share, per distance and pooled, with Wilson 95 % intervals; no response, busy, stuck,
      overflow and too close are faults counted apart;
    - scale and offset of the response `measured = scale · d + offset`, by least squares with t intervals on n − 2
      degrees of freedom (a log at one distance is refused);
    - noise: the fit's residual sd and each distance's sd, with χ² intervals from 10 degrees of freedom, and whether
      the noise varies with distance, which one `noise_std` cannot represent.
  - The report suggests `HcSr04Settings.scale = 1 / scale` and `offset_m = −offset / scale`, and `hc_sr04()`'s
    `noise_std` and `dropout_prob`, each with its interval and readings; it edits none of them.
  - Through the real driver on the fake chip with a simulated target of known response (scale 1.012, offset −6 mm,
    noise 4 mm, dropout 5 %, three distances): with the test's seed every true value lies in its 95 % interval at 200
    and 1,000 pings a distance, and over 200 seeds (the review's check) each interval covered its true value 92.5 to
    96 % of the time; the intervals narrow as 1/√N within 20 % from 50 to 200 to 1,000; driver settings from the fit
    read a 2 m target within 2 mm.
  - The intervals assume the same noise at every distance; when the noise varies (as the report then says) the scale
    and offset intervals are too narrow, so the report warns. The scale is relative to the logged air, which the
    report shows. Malformed logs are refused with the file and line.
  - Tests: `tests/test_hcsr04_calibration.py` (37 tests; the 1/√N check passes on seeds 0 to 99); 26 mutations, all
    killed.
- **HC-SR04 simulation, PR 4 of 6: the shared statistics in `rl_navigation.stats`** (`feature/rl-navigation-stats`;
  the item stays in progress). A refactor ahead of the calibration: `chi2_quantile` (from `estimation.ekf`) and
  `wilson_interval` with `Z95` (from `planning_comparison.metrics`, and no longer re-exported by
  `planning_comparison`) move to `rl_navigation.stats`, standard library only, and every importer in `estimation`,
  `slam`, `planning_comparison` and the tests follows; values are unchanged, and the EKF, SLAM and planner-comparison
  suites pass as they were.
  - New: `t_quantile(q, dof)`, Student's t by the Cornish–Fisher expansion (Abramowitz and Stegun 26.7.5, to
    `1/dof³`): at 0.975 it is 0.74 % low at 3 degrees of freedom, 0.11 % at 5 and within 0.01 % from 10, and further
    into the tail worse at few degrees of freedom (at 0.995, 3.3 % low at 3); it refuses fewer than 3.
  - `chi2_quantile`'s range of validity is now stated and pinned against tables: upper quantiles hold from one degree
    of freedom (within 2 % at 0.975), lower ones only from about ten (at 0.025: −48 % at 2, negative at 1). The
    filters use only upper quantiles.
  - Why only these two move: `predict_pose` and `kalman_update` still have two users (`estimation`, `slam`), so their
    move trigger has not fired (ARCHITECTURE.md).
  - Tests: `tests/test_stats.py` (the moved tests, the tables, golden values of the expansion, a scan that every user
    imports the statistics from `rl_navigation.stats`, and a fresh-process check that it loads only the standard
    library); 12 mutations, all killed.
- **HC-SR04 simulation, PR 3 of 6: a range-finder interface and the driver for one sensor**
  (`feature/hc-sr04-driver`; the item stays in progress). Used by nothing existing.
  - `rl_navigation.hardware.range_finder` (standard library only): `RangeFinder`, the interface code that uses
    ranges to navigate depends on (`min_range`, `max_range`, `measure() -> Reading`, `close()`, a context manager),
    so a real sensor and a fake swap (a calibration, which needs each ping's width and the driver's settings, logs
    from the driver itself); `Reading(range_m, width_ns, status, timestamp_ns, clock_id)` and `Status` (`OK`,
    `TOO_CLOSE`, `NO_ECHO`, `NO_RESPONSE`, `BUSY`, `STUCK`, `OVERFLOW`); and `classify`, the one reading-contract
    rule: a range only for `min_range < r < max_range`, as `usable_readings` decides, else `min_range` or `max_range`.
  - `rl_navigation.hardware.fake_range_finder.FakeRangeFinder`: a scripted `RangeFinder` through `classify` (or
    scripted `Reading`s as they are, for a consumer's fault handling), for testing consumers without a chip.
  - `rl_navigation.hardware.hcsr04`: `HcSr04`, a `RangeFinder` written against `hardware.gpio`, so it runs on the
    fake chip with the simulated module and, unchanged, on a real GPIO backend. `HcSr04Settings`: the trigger and
    echo offsets, `hc_sr04()`'s limits (0.02 to 4.0 m), a 50 ms echo timeout (past the module's 38 ms), 100 ms
    before a line high is "stuck", the datasheet's 60 ms between attempts, the air's temperature and humidity, a
    calibration `scale` and `offset_m`, and `median_of` pings per reading; non-finite values are refused.
  - `HcSr04` holds its lines from construction to `close()` (also on an exception) and refuses a clock other than
    the chip's timestamp clock. Each ping drains stale edges, drops the trigger even if interrupted, ignores edges
    stamped before the trigger and a fall before the rise, and judges its deadlines by the edges' timestamps, so a
    reader that runs late still reads them. A busy or stuck line is not triggered and counts as an attempt. Range is
    `scale · c(T, RH) · width / 2 + offset`, never the datasheet's 340 m/s or "µs / 58". A median counts a lost ping
    as `max_range` and, when lost, reports the most serious status among its pings (`STUCK`, `OVERFLOW`,
    `NO_RESPONSE`, `NO_ECHO`, then `BUSY`). An overflow keeps no width; measuring after `close()` raises.
  - On the fake: a target from 0.03 to 3.95 m reads within 1 mm from −10 to 40 °C; a driver 1 °C off reads 5.5 mm
    off at 3 m; kernel timestamps with σ = 10 µs (a test value) spread readings by √2 σ c / 2 = 2.43 mm (400
    readings). With timestamps taken in user space, a glitch within the stamping delay before a trigger can be read
    as the echo: the driver is meant for kernel timestamps.
  - Tests: `tests/test_hcsr04_driver.py` (75 tests) and `tests/test_range_finder.py` (17); 47 mutations, all killed.
    Reviewed twice: the first review's six Warnings (a late reader losing echoes, unpaced busy readings, the
    userspace-timestamp claim, non-finite settings, untested rules, a placeholder stated as fact) are fixed.
- **HC-SR04 simulation, PR 2 of 6: a GPIO interface, a fake backend and the module at its pins**
  (`feature/hc-sr04-gpio`; the item stays in progress). A new package, `rl_navigation.hardware`, used by nothing
  existing: no default, golden test or published number changes.
  - `hardware.gpio`: the interface a driver is written against. `Clock`, `OutputLine`, `InputLine` and `GpioChip`
    protocols; `Edge` and `EdgeEvent(edge, timestamp_ns, sequence)`; `GpioError` and `LineBusyError`. A chip's edge
    timestamps and its clock share one domain (`clock_id`); lines are held from request until `release()` or the
    chip's `close()`, also after an exception; `read_edges(timeout_ns)` returns a batch, which fits libgpiod 1.6 and
    2.x alike; `drain()` and `overflowed()` handle stale edges and a full queue.
  - `hardware.fake_gpio`: `VirtualClock` (virtual nanoseconds and scheduled actions, so no test sleeps) and
    `FakeChip` (writes recorded with their times, every request recorded, a bounded queue per input line, 16 deep
    by default, that flags the overflow, drops the new edge as Linux's v1 uAPI does or, with `drop_oldest`, the
    oldest as v2 does, and leaves a gap in the sequence). `TimestampModel`: exact, `kernel(sigma)` (Gaussian) or
    `userspace(mean latency)` (exponential, readable only once stamped), both spreads placeholders; a line's
    stamps never go backwards, so its edges are read in order.
  - `hardware.hcsr04_device`: `HcSr04Device`, the module at its trigger and echo pins: a trigger of at least 10 µs
    starts a ping as it falls, and one during a ping is ignored; the echo rises 450 µs later (a placeholder that
    cancels in the width), stays high for the round trip 2r / c and falls, or falls at 38 ms with no echo (a
    placeholder from forum reports), or never, with `stuck_high`, until `reset()`. What it hears comes from
    `ScriptedEcho` (a set range, temperature and humidity) or `EchoScene` (`sim.echoes.ping` in an arena from a
    pose at the trigger's fall, with one amplitude jitter drawn per ping).
  - `gpio` and `fake_gpio` import the standard library and each other only, so they can move to a distribution of
    their own by a rename (an AST scan); nothing in `sim`, `estimation`, `mapping`, `slam` or `planning` imports
    `hardware`; no hardware module loads Gymnasium or `rl_core`.
  - Tests: `tests/test_gpio_fake.py` and `tests/test_hcsr04_device.py` (71 tests), two AST scans in
    `tests/test_source_conventions.py` and the hardware modules in `tests/test_import_footprint.py`; 30 mutations,
    all killed.
- **HC-SR04 simulation, PR 1 of 6: the physical sonar model** (`feature/hc-sr04-sim`; the item stays in progress).
  Two NumPy-only modules in `rl_navigation.sim`, used by nothing existing: `hc_sr04()`, `RangeSensor`, the
  environments, every golden test and every published number are unchanged.
  - `sim.ultrasound`: `speed_of_sound(temperature, humidity, pressure)` from an ideal-gas mixture of dry air and water
    vapour (343.2 m/s dry at 20 °C, ISO 9613-1's reference; within 0.1 % of Cramer 1993 from 0 to 30 °C and 0 to
    100 % RH); `absorption_db_per_m`, ISO 9613-1 eq. (5) (1.32 dB/m at 40 kHz, 20 °C, 50 % RH); `bessel_j1`
    (Abramowitz and Stegun 9.4.4 and 9.4.6, no SciPy) and `piston_directivity` (a 16 mm piston at 40 kHz is 6 dB
    down two-way at 16.0°); `TransducerModel` and `HC_SR04_MODEL`; `detection`, the burst envelope crossing the
    threshold on a whole cycle (one cycle late is λ/2 = 4.30 mm of range, at most 7 cycles, about 30 mm, in `ping`,
    which removes the first cycle).
  - `sim.echoes`: `echoes`, the monostatic specular echoes in an `Arena` (perpendicular feet on segments, the near
    point of circles with `sqrt(R / (R + r))` divergence, the arena's corners as retro-reflectors, box corners as
    weak edges), each kept only if `cast_rays` reaches it; `ping`, the earliest echo over the threshold plus its
    cycle delay. An oblique wall reads its perpendicular distance or nothing; the angle at which a wall still
    answers narrows with range (about ±29° at 1 m, ±17° at 3 m and ±8° at 4 m with the placeholders).
  - Numbers walked for the plan: a 1 °C error is 5.5 mm at 3 m; the datasheet's 340 m/s and "µs / 58 = cm"
    disagree by 1.4 % (42 mm at 3 m); a 50-point humidity error is 5.6 mm at 3 m and 20 °C. Placeholders (each
    marked in the module docstring): the piston radius and law, Q, the detection range R0, the amplitude jitter, the
    corner gain and the edge strength.
  - Tests: `tests/test_sonar_physics.py` and `tests/test_sonar_echoes.py` (70 tests: Cramer and ISO cross-checks,
    J1 against its integral, hand-computed echoes, property tests); 16 mutations, all killed.

## 2026-11-29

### Added

- **Tools for paired SLAM comparisons** (`feature/slam-map-rejected`): SLAM-4 rows `big64` and `big360` on a 10 m arena
  (`BIG_ARENA`, 24 obstacles, `BIG_STEPS` 1200), for robustness to drift, not loop closure; `slam4_runs`, `run_ates` and
  `paired_failures` (refusing unequal seeds); `lockouts` and the rejected-and-mapped share per rejection reason in the
  SLAM-4 summary; `ScanSlamRun.grid`; `Row.layout_params` and `Row.steps`; and
  `rl_navigation.estimation.averages.sign_test_p`, an exact one-sided sign test (`planning_comparison.metrics.mcnemar`
  keeps its own two-sided tail, a known duplicate).
- **Ruff on the Python code blocks in the Markdown, on every pull request** (`feature/docs-ci-ruff`; the
  maintainer's decision, a change under `.github/`). `scripts/check_doc_links.py --python-blocks` runs Ruff with
  the project's settings on every `python`, `py` and `python3` block, with F821, F401, I001, B018 and B007 off
  because a snippet is a fragment; it catches syntax errors and the other rules, not undefined names. A block
  after `<!-- check-doc-python: skip -->` (and at most one blank line, for markdownlint MD031) is skipped. CI's
  `Checks` job now sets up Python on docs-only pull requests too, installs only Ruff there, and runs `ruff check`,
  the formatter check and the block check; mypy, Bandit, pylint and the test and package jobs still skip. Ruff
  0.17.4 formats Markdown blocks but does not lint them, and before this the formatter check skipped docs-only
  pull requests. TESTING.md `CI-14`.

### Changed

- **Scan-matching SLAM maps every scan, ending the 64-beam lockout; the mapping and SLAM item closes**
  (`feature/slam-map-rejected`; PR 4 of "Occupancy-grid mapping and SLAM", which this completes). A judged default
  changes: `ScanMatchingSlam` now maps a scan whose match was rejected (off the bounds included) at the predicted pose
  (`ScanMatchSettings.map_rejected`, default True), so a sparse first map no longer explains no later scan and never
  grows. `map_rejected=False` is the front end judged on 2026-11-22, pinned by `tests/test_scan_slam_golden.py` (bit for
  bit on the recording machine, to a relative 1e-12 elsewhere). The trade-off, in the docstring and
  `docs/learn/navigation/slam.md`: after a gross odometry error a scan is written at a wrong pose. Gates registered on
  2026-11-29 after tuning on seeds 1 to 50 (each passes with probability at least 0.95 at the tuning rate), checked on
  51 to 100, then judged once on fresh seeds 301 to 350 from one frozen snapshot (TESTING.md `SLAM-4`, `SLAM-5`): every
  gate passes, 23 of 23. Row c (64 beams): no failure or lockout, 9.7 mm mean aligned error (the old front end on 251 to
  300: 4 failures, 40 mm). Rows a and b: 9.6 and 9.1 mm. New 10 m arena rows: with 64 beams 3 failures of 50 against 25
  with the switch off on the same seeds (22 seeds fail only without it, 0 only with it; one-sided sign test p 2.4e-7),
  map precision 0.963; with 360 beams no failure, 23.1 mm mean, precision 0.999. An update takes 9.5 ms median, 12.7 ms
  at the 99th percentile on one core (`SLAM-5`). Scans rejected because they fit elsewhere (`gate`, `residual_rms`) and
  mapped anyway are at most 0.15 % of matches on any row, so the switch stays a plain bool (the maintainer's decision).
  Grid FastSLAM (PR 4b) was dropped before it was built: on the tuning probes it tied the fix on the 10 m arena (21.7
  against 24.4 mm on seeds 1 to 10, no failures for either) at about 11 times the cost, and its registered gate, fewer
  failures than the fix, could not pass while the fix failed 2 of 50. Loop closure, the gauge-projection and `deep`
  false-free follow-ups move to the new item "Loop closure and SLAM follow-ups"; the `warmup_scans` follow-up is closed.
- **PR 3b of the mapping and SLAM item, the grid as a `RangeMap`, is dropped** (`docs/slam-3b-dropped`; the
  maintainer's decision on the architect review's advice). It was planned and probed on tuning seeds 1 to 50 only
  (`~/rl-experiments/plans/slam-3b-plan.md`). An exact grid ray caster is feasible: jumping by the distance field's
  bound and walking cell by cell near surfaces, it matched `traverse_cells` on every ray and took 10.5 to 14.5 ms for
  an EKF batch of 13 × 360 rays (74 ms with `traverse_cells`, 2.7 to 4 ms on the true map). The EKF localizing on a
  map from a run's first 300 scans, scored on steps 300 to 599, was not: position RMSE 0.39 to 0.50 m against 0.9 mm
  on the true map, 4 of 50 runs lost, median NEES 840 to 1,080, about 1 to 4 cm of error while it claimed 2 mm; the 3a
  matcher on the same frozen half-map lost 9 to 14 of 50 runs to its inlier-share lockout. The review traced much of
  it to the setup rather than to grids: the ranges read about 5 cm short, mostly because the unpadded grid puts the
  outer walls on cell borders (the review's probe, `~/rl-experiments/slam-pr3/3b-probe/architect-bias.md`: on seeds 1
  to 5 the walls read 5.6 cm short and obstacles 3.7 cm; with the grid shifted half a cell the walls read 2.8 cm
  short), so one offset leaves an error shared by every beam on a surface; the axis-aligned staircase flips Jacobians
  within the ±3 cm linearity window, whose tolerance defaults to the noise the probes raised; unknown cells were
  treated as transparent. The roadmap gains "Localise on a frozen SLAM-built map with a likelihood-field measurement
  model" (MCL first) after PR 4, with these as its edge cases.
- **SLAM-1 row (d), the 64-beam lidar, rerun after bridging** (report only; the follow-up of 2026-11-12, now
  closed). On seeds 101 to 150 from develop `2956a7f` (TESTING.md `SLAM-1`, run 2026-11-22): aligned error 0.292 m
  mean (0.297 before), ratio to dead reckoning 0.852 (0.859), circles mapped 0.075 (0.094), 49 runs lost and 48
  aligned failures (both unchanged). Bridging is capped at 3°, and the 64-beam lidar's beams are 5.6° apart, so it
  bridges nothing there.
- **Commit commands in single quotes** (`docs/commit-command-quotes`): the dev-loop hand-off prints the maintainer's
  commit command with its message in single quotes, and checks with `git log -1` that the commit landed before
  pushing. On 2026-11-20 `-m "chore!: ..."` failed in interactive bash with "unrecognized history modifier" (a `!`
  in double quotes is history expansion) and committed nothing.
- **Fewer permission prompts for approved work** (`docs/commit-command-quotes`; the maintainer's decision):
  `.claude/settings.json` now allows `git fetch`, `git worktree add`, `remove` and `prune`, `git branch -d`,
  `git stash`, `scripts/worktree_venv.sh` and a worktree's own `.venv/bin/python`. These were the commands a scan
  of 200 recent sessions showed prompting most, and nearly every read-only command was already auto-allowed.
  `git commit`, `git branch -D`, `rm -r` and the PR and stack merges stay denied. `git rebase` and `gh stack rebase`
  are allowed too, and interactive rebase and `gh stack sync` stay denied. Once the maintainer has committed a
  branch, the assistant keeps it current itself (dev-loop): it rebases and force-pushes with lease to the feature
  branch only, re-signing through a shared ssh-agent that `~/.bashrc` starts. A rebase that hits a conflict stops
  for the maintainer.
- **Training videos no longer use moviepy** (`fix/drop-moviepy-pillow-13`; breaking for outside users of the
  video classes; rl-core 0.2.0 is released). `rl_core.utils.video.TrainingVideoRecorder` no longer derives from
  Gymnasium's `RecordVideo`: it subclasses a new `EpisodeVideoRecorder`, which streams each frame to ffmpeg through
  imageio-ffmpeg, holding one frame at a time; `record.py` uses it directly, and `require_imageio_ffmpeg()` replaces
  `require_moviepy`. The `video` extra no longer installs moviepy. File names, the every-Nth-training-episode rule,
  the `render_mode` check and the "Overwriting existing videos" warning are unchanged. The inherited `RecordVideo`
  API is gone (`start_recording`, `stop_recording`, `recording`, `episode_trigger`, `recorded_frames`,
  `step_trigger`, `video_length` and `gc_trigger`); `video_folder` and `name_prefix` stay as read-only
  attributes. A clip now ends when its episode terminates or truncates, not at the next reset or close, and a
  recorder dropped mid-clip saves the partial clip without a warning. The tests that skipped without moviepy now
  use the `needs_video` mark. `packages/rl-core/CHANGELOG.md` [0.3.0] has the release note.

### Fixed

- **Online map: freeing the map-range edge cell** (`fix/online-map-edge-cell`; Planning follow-ups). The false-wall fix
  (2026-11-22) left alone the cell a far reading's map range falls in, so a false wall there was never cleared and
  tuning layout 10116 stalled. Now a far reading also frees that edge cell when its rays leave it at least a cell (5 cm)
  before the reading. On the tuning layouts 10000 to 10199 both online planners reached the goal on 199 of 200 at
  nominal sensors, layout 10116 included; this setting was preferred over no margin. Judged once against develop bb8a743
  on fresh layouts 50000 to 50499, with gates registered beforehand (TESTING.md `PLAN-5`): **E1 failed for `P-online-d`,
  494 of 500 (98.8 %) against the 99.0 % gate.** The baseline fails the same six layouts (0 discordant), so the fix
  neither caused nor cured the miss. The threshold was not changed and nothing was retuned. Every other gate passed:
  `P-online-c` 498 of 500 (99.6 %), with no collision for either; not significantly worse than the baseline at nominal
  sensors or at noise 0.2 and 0.4 (at 0.4: 96.0 and 94.8 %, 3 and 4 layouts fewer, p for "worse" 0.34 and 0.24); no
  collision at nominal sensors, any dropout value or noise up to 0.1; net new collisions +7 and +2 of 500 at noise 0.4
  (19 against 12 and 20 against 18), inside the margin of 12; step timing within G4 (sliding 99th percentile at most
  11.08 ms, worst step 57.8 ms); the true-map rows identical. The cell-inflation gaps (layout 10042; 1 of 200 tuning
  layouts, 0 of 500 judged) are kept as a known limit, not fixed. - **Two Python blocks in the docs that did not parse
  or lint** (`feature/docs-ci-ruff`): an indented method with no class in `docs/external-challenges.md`, and a redundant
  `"r"` mode in `docs/environment_setup_summary.md`.

### Security

- **Pillow 13.0.0, closing the 60 open Dependabot alerts** (5 critical, 36 high, 19 medium; all on Pillow 11.3.0,
  `fix/drop-moviepy-pillow-13`). moviepy 2.2.1 capped Pillow below 12, so the lock could not move while it was
  there; with moviepy gone, moviepy, decorator, proglog, python-dotenv, ImageIO and tqdm leave
  `requirements-lock.txt`, and the `pillow>=12` ignore leaves `.github/dependabot.yml` (the maintainer's decision).
  A fresh install from the lock passes `pip check`.

## 2026-11-22

### Added

- **Lidar scan matching and a scan-matching SLAM front end** (`feature/slam-scan-matching`; PR 3a of the
  occupancy-grid mapping and SLAM item, stacked on PR 3-0). `rl_navigation.slam.scan_matching` matches a lidar scan
  against the log-odds grid as Hector SLAM does, on Thrun's likelihood field: `rl_navigation.mapping.fields` turns the
  grid into the distance from each cell centre to the nearest occupied one, sampled bilinearly with its gradient, and
  `match_points` minimises the end points' distances, capped at 15 cm, plus the pose's distance from the odometry
  prediction, by Gauss-Newton with halved steps. A match is accepted on its inlier share (at least 0.8), its RMS (at
  most 5 cm) and a chi-square 0.999 gate. `ScanMatchingSlam` keeps one pose and the grid by it (no loop closure, no
  map uncertainty); the `slam` core now imports the `mapping` core. `estimation.evaluation.pose_nees` is public and the
  one pose NEES (the comparison's `nees_per_step` is it, and `score_run` uses it); `mapping.evaluation.map_from_poses`
  maps any trajectory. Tuned on seeds 1 to 50 and checked on 51 to 100 (each end point's noise 3.3 cm, no pose-noise
  floor), then judged once on fresh seeds 251 to 300 against gates the maintainer registered beforehand
  (TESTING.md `SCAN-1`, `SLAM-4`, `SLAM-5`); every gate passes. The matcher on true-pose maps: mean NEES 3.01, error
  8.4 mm median and 16.8 mm p95, all 1000 trials within 5 cm, 96.9 % converged. The front end on the 360-beam lidar:
  aligned trajectory error 10.0 mm mean and 9.2 mm median, no run above 10 cm, 0.028 of dead reckoning's (0.357 m),
  maps with occupied precision and cell accuracy 0.9997, 99.997 % of matches accepted, 9.4 mm at 30 % dropout; an
  update takes 9.5 to 9.7 ms in the median and 13 ms at p99 on one Jetson core. Reported: visible-surface recall 0.78
  (true-pose maps reach 0.94 to 0.95, on `MAP-1`'s seeds 101 to 150, not these) and an aligned NEES of 168,
  overconfident because the map's drift is not in the state. Not run: the plan's `EkfSlam` row on the same seeds; it
  was left out of the frozen rows, and `SLAM-1` and `SLAM-3` hold its figures on other seeds.
  **Known limit: the 64-beam lidar can lock out.** In some runs its first map, one sparse scan, explains no later
  scan: every later match is rejected and the map never grows. On seeds 251 to 300 at least one run locked out (a
  run's accepted share as low as 0.0; 91 % of matches accepted over all runs), and 4 of 50 runs failed (ATE 40 mm mean,
  9.3 mm median); on tuning seeds 1 to 50, 5 runs locked out and 3 of the 8 failures were not lockouts. The follow-up
  is a `warmup_scans` setting. Tuning found the RMS limit first set from true-pose maps (3 cm) rejected every scan of
  a 30 % dropout run's gappy first map and lost 16 of 50 runs; 5 cm does not.

### Fixed

- **Online-map false walls under range noise** (`fix/online-map-false-walls`; Planning follow-ups). The cause, found
  on tuning layouts 10000 to 10199 before any fix: an HC-SR04 reading is the nearest range over a 15° cone, so its
  five rays all mark a hit at that range and write walls into the open space beside the echo, and `OnlineMap` gave
  every reading beyond its 1 m `map_range` to the grid as NaN, which carves no free space, so nothing ever cleared
  them: 64 % of the readings were thrown away at nominal sensors. On all 13 stalled runs the final map had no path,
  and deleting only its false cells reopened one. `OccupancyGrid.update` takes a keyword-only `hit_range` (default
  None, today's map: the mapping evaluation and SLAM are unchanged, held by golden digests of both presets): a usable
  reading beyond it marks no hit and frees only the cells its rays leave by `hit_range`, as ROS `costmap_2d`'s
  obstacle and raytrace ranges do. `OnlineMap` passes its `map_range`; dropouts still carve nothing. Decay toward
  unknown (0.98 per scan) was probed and rejected: it never changes a cell's sign. With the clearing, a 1.0 m map
  range reached 198 and 198 of the 200 tuning layouts (continuous and discrete actions) against 197 and 196 at 1.5 m,
  so the default stays 1.0 m; layout 10042 is closed even on a perfect cell map (a new follow-up), and 10116 still
  stalls. Judged once on fresh layouts 40000 to 40499 (TESTING.md `PLAN-4`), the fix from commit 6ba67e8 and a
  baseline of its parent 9afbfb3 on the same layouts, with gates F1 to F6 registered beforehand, all passing:
  - **F1**: at nominal sensors `P-online-c` 499 of 500 (99.8 %, Wilson 98.9 to 100.0) and `P-online-d` 498 of 500
    (99.6 %), no collision; no layout was geometrically closed.
  - **F2**: at range noise 0.4, 94.8 % and 95.2 % (were 59.4 % and 48.4 % in the baseline on the same layouts).
  - **F3**: no collision at nominal sensors, at any dropout value or at noise up to 0.1. At noise 0.2, 0 and 3 of
    500 against TD3's median 3.6 % and DQN's 5.6 %; at noise 0.4, 21 and 18 of 500 (4.2 % and 3.6 %) against TD3's
    median 4.2 % and DQN's 7.4 %. The continuous row passes exactly at its limit. Under heavy noise the planners
    fail safe less often: noise-long readings erase real walls near the robot, where the baseline stalled
    and timed out (it collided 1 and 2 times at noise 0.2, 3 and 0 at 0.4).
  - **F4**: from a solo timing run, the sliding 10-step 99th percentile at most 11.0 ms and every step at most
    53.9 ms on the four nominal planner rows.
  - **F5**: the true-map rows are identical to the baseline's, episode by episode.
  - **F6**: against the baseline, exact McNemar, the fix wins 67 and 100 layouts and loses 1 and 0 at noise 0.2, and
    wins 178 and 237 and loses 1 and 3 at noise 0.4 (one-sided p below 1e-18); at nominal it wins 10 and 15 and
    loses none.

  The policies on the same run, reported: TD3 93.0 to 97.8 % at nominal and 94.2 to 96.0 % at noise 0.4, DQN 94.6 %
  and 92.6 %; at noise 0.4 no checkpoint differs from its online planner (McNemar p 0.12 to 0.77). The 2026-11-19
  report (`docs/benchmarks/planning_results.md`) is kept as history; its online rows predate this fix.

## 2026-11-20

### Added

- **The foundations teaching page** (`docs/learn-foundations`; teaching docs). `docs/learn/foundations.md`, the
  page read before any algorithm, is written: the episode loop as the `Trainer` runs it (with a diagram), terminated
  against truncated and how each agent treats a time-limit cut, returns and bootstrapping with CartPole's numbers
  under a 500-step cut, what "solves" and "holds" mean as `benchmark.py` computes them, and the nine fixes that changed
  how every agent is trained, measured or saved, each with its date here. It quotes no benchmark number; it links the
  reports.
- **The navigation teaching track** (`docs/learn-navigation`; teaching docs). Six pages in `docs/learn/navigation/`
  take a reader from the Gymnasium challenges to the robot: the simulator and its sensors, estimation (EKF and MCL),
  mapping, SLAM, planning and control (linking the planning comparison report), and export to the robot (ONNX and C).
  The teaching sections of `docs/navigation.md` moved there; it keeps the install on the robot, a short guide to using
  the environment on its own, and an index of the track. `docs/learn/challenges/navigation.md` is written in full and
  leads into the track. The pages restate no benchmark numbers beyond those `docs/navigation.md` already carried for
  localization; the planning results are linked, not restated.
- **The learning track's front page** (`docs/learn-front-page`; the last teaching-docs PR, which completes the item).
  `docs/learn/README.md` gains "Start here", a table of the ten challenges with their action space, what makes each
  hard, the algorithms with a committed config and which of them solve and hold (in words, linking `docs/results.md`
  and the reports, no numbers restated), and the glossary every page shares. The README's documentation map starts
  learners there; CLAUDE.md, GEMINI.md and the doc-sync, pr-reviewer and algorithm-crafter skills point at
  `docs/learn/` (a new agent now needs an algorithm page and a table row). No page under `docs/learn/` is a skeleton
  any more.

### Changed

- **The 0.2.0 deprecations are removed; rl-core, rl-challenges and rl-navigation are 0.3.0**
  (`chore/remove-deprecated-0-3-0`; the library follow-ups' 0.3.0 item). `make_env`, `make_vec_env` and
  `make_vec_env_from_config` of `rl_cartpole` and `rl_pendulum` are gone (build `CartPoleEnv(...)` or
  `PendulumEnv(...)`, or use `make_env_from_config`; several environments come from `training.num_envs`, which seeds
  environment i with `rl_core.seeding.env_seed` where the removed factories used seed + i), and so is the
  `rl_core.training.robustness` shim (import from `rl_core.robustness`). The `async_envs` environment setting, which
  only the removed factories read, goes too: `async_envs: true` in an environment section now fails as an unsupported
  setting. Following `docs/releasing.md`'s rule for a breaking change, this PR bumps all three distributions to 0.3.0,
  with `rl-core~=0.3.0` and undated `[0.3.0]` sections the release PR will date (the maintainer's decision, 2026-11-20).
  The install URLs, and the sample `rl-core~=0.2.0` dependency in `docs/external-challenges.md`, keep naming 0.2.0, the
  published release, until the release PR moves them.
- **One builder for the localizer factories, and `record_run` in a neutral module** (`feature/slam-factory-seam`; PR
  3-0 of the occupancy-grid mapping and SLAM item). A localizer factory is now called with one frozen
  `FactoryContext(range_map, odometry, start, covariance, rng, robot_radius)` instead of six keywords: `run_trial`,
  `ekf()`, `mcl()` and the four wrapping factories (`SnapshotFactory`, `InstrumentedFactory`, the run recorder and
  `SlamFactory`) all use it, so the next filter or a factory that needs another input changes one dataclass.
  `record_run` and `MappingRun` moved from `mapping.evaluation` (which re-exports them) to the new desk tool
  `rl_navigation.estimation.runs`, so the SLAM desk tools no longer load `mapping`. `EkfLocalizer` and `EkfSlam` share
  the new `predict_pose`. Breaking for a custom factory written against the six keywords (rl-navigation's CHANGELOG).
  No behaviour change: 59 seeded outputs (EKF and MCL trials, mapping, SLAM, feature and comparison runs) hash the
  same before and after, and a 2⁻⁴⁰ change to the EKF's predict noise changes 20 of them.
- **The 0.2.0 releases are ready to tag** (`chore/release-0.2.0`; the last PR of the rl-core 0.2.0 API item). The
  `[0.2.0]` sections of the three package CHANGELOGs are dated 2026-11-20 and become the releases' notes; the wheel
  URLs in `docs/releasing.md`, `docs/external-challenges.md` and the three package READMEs, and the robot's tag
  install in `docs/navigation.md` and rl-navigation's README, name 0.2.0. `scripts/release.py check` passes for
  `rl-core-v0.2.0`; rl-navigation and rl-challenges wait for its release to be published, as their `rl-core~=0.2.0`
  requires. The 0.3.0 removal of the deprecated factories moved to the library follow-ups.
- **The assistant tags a release on the maintainer's yes** (`docs/release-tag-on-yes`; the maintainer's decision,
  2026-11-20). The `release` skill asks for each tag by name and, on a yes, signs it with the maintainer's key on this
  machine and pushes it over HTTPS, then checks that GitHub verifies the signature; without a yes, or when signing
  fails, it prints the commands as before. Publishing keeps its own yes; moving or deleting a tag stays the
  maintainer's. The rl-core, rl-navigation and rl-challenges 0.2.0 releases are published, rl-challenges with the ten
  seed-1 checkpoints the teaching pages name as assets.

## 2026-11-19

### Added

- **Planning comparison judged** (`feature/planning-comparison`; the planning item's last PR). Played once on the
  held-out layouts 30000 to 30499 from a frozen copy of commit 4515bfc; the report is
  `docs/benchmarks/planning_results.md` (the maintainer's decision to publish it, 2026-11-19). Every registered gate
  passes: the true-map planners reach 500 of 500 with either action kind and no collision (least clearance 0.157 and
  0.146 m), the online HC-SR04 map 490 and 489 of 500 with no collision; G4, from the solo timing run, a sliding
  10-step 99th percentile of at most 11.3 ms and no step over 54.2 ms; `PLAN-1` on the same layouts, `astar` median
  1.2 ms and 99th percentile 15.75 ms, a missing path found in at most 8.1 ms. Against the trained policies: at
  nominal sensors the online planner matches TD3 seeds 1 and 42 (exact McNemar p 0.61 and 0.11) and beats seed 2
  (p 0.002), with shorter paths and no collision where TD3 has 6 to 8 and DQN 21. Under range noise the order
  reverses: the online map's false walls stall the planner (61.6 % and 47.2 % at noise 0.4) while TD3 holds 95.8 to
  97.4 %. Dropout leaves the planners unhurt. (`TESTING.md` `PLAN-1`, `PLAN-2`, `PLAN-3`.)

- **Frames and clips for the teaching pages** (`feature/doc-media-script`; teaching docs PR 1).
  `scripts/make_doc_media.py` makes each entry of `scripts/doc_media.json` that has a recipe (config, seed, frame or
  fps, crop, colours) from a seeded episode, writes only under `docs/images/` and within the media budget, and records
  in `made_with` the config's and checkpoint's SHA-256, the script's own SHA-256, the commit, whether any input differs
  from it, the platform and the library versions. A GIF stores whole hundredths of a second a frame, so clips run at
  16, 20 or 25 fps. The "See it" sections of the challenge pages now show the random agent of each challenge's
  `configs/<challenge>_default.yaml` (reset seed 42, the config's): stills of CartPole, Acrobot, MountainCar,
  Pendulum, BipedalWalker and Navigation (sonar and lidar), and "before" clips, LunarLander's included; the navigation
  page shows one `MAP-1` run (seed 101) mapped from the true poses and from dead reckoning. 16 media files, 872 KiB
  together; `TESTING.md` `CI-12` regenerates them and expects the same bytes. The trained-agent clips follow, from the
  seed-1 checkpoints retrained on 2026-11-19.

- **Trained agents on the teaching pages** (`docs/learn-clips`; teaching docs PR 5). Each challenge page's "See it" now
  shows, after the random agent's clip, one greedy episode of the seed-1 checkpoint of each committed config, retrained
  on 2026-11-19 from `develop` at c2d246a (seed 1 in `environment.seed` and `agent.config.seed`, outputs in scratch; 9
  of 10 reach and hold their threshold; CartPole PPO, Navigation DQN, NavigationContinuous TD3 and BipedalWalker SAC
  give their reports' seed-1 training results). Final 100-episode training averages: CartPole PPO 500.00, Acrobot DQN
  -93.36, MountainCar DQN -118.95 (it reached -110 at episode 924 and does not hold it), MountainCarContinuous DDPG
  91.02, Pendulum SAC -135.93, LunarLander DQN 250.76, LunarLanderContinuous SAC 283.97 and BipedalWalker SAC 306.78
  (both on the PyTorch backend, played by the NumPy agent), Navigation DQN 7.99, NavigationContinuous TD3 8.25. Each
  clip plays, of 20 greedy episodes from reset seeds 0 to 19, the one whose return is nearest their median, the lower
  seed on a tie: CartPole seed 0, 500 (all 20 at 500, the clip its first 10 s); Acrobot seed 5, -88 in 89 steps (mean
  -88.15); MountainCar seed 2, -113 in 113 steps (all 20 reach the flag, in 84 to 174 steps, mean -112.95);
  MountainCarContinuous seed 16, 93.62 in 66 steps; Pendulum seed 7, -128.14; LunarLander seed 15, 269.88 in 262
  steps (and a still of its landing, frame 250); LunarLanderContinuous seed 15, 278.58 in 194 steps; BipedalWalker seed
  0, 325.47 in 745 steps; Navigation DQN seed 1, 8.59 in 85 steps (goal reached in all 20); NavigationContinuous TD3
  seed 8, 8.65 in 83 steps (goal reached in 19 of 20, seed 1 fails). The checkpoints are not committed: each recipe
  names `checkpoints/release/seed1-<challenge>-<agent>.pt` (git-ignored) and the 0.2.0 release asset that carries it,
  and `make_doc_media.py` stops before writing anything, naming the asset to download, when one is missing
  (`TESTING.md` `CI-13`). 11 new media files; `docs/images/` 1.84 MiB.

### Changed

- **Benchmark curves that render on GitHub** (`feature/benchmark-curves-committed`; teaching docs PR 4). `benchmark.py`
  writing a tracked report (`docs/benchmarks/<challenge>_results.md` under the repository root, now found from
  `benchmark.py`'s own location, so a run from a subfolder, or with a relative, absolute or symlinked `--report` to it,
  writes the tracked report) puts its learning curves in `docs/images/benchmarks/<challenge>_learning_curves.png`,
  links them relatively, and lists the PNG with the command that made it in `scripts/doc_media.json` (updated in place,
  written atomically after the report). Every benchmark plot is drawn at 100 dpi in 64 colours, about 31 KiB for seven
  agents by five seeds; a tracked PNG over the docs media budget (60 KiB) is redrawn smaller, and if it still does not
  fit the run stops before writing the report (its metrics JSON kept). A tracked `--no-plot` rerun keeps linking the
  committed curves and says they are from an earlier run; a `--report` elsewhere writes nothing under `docs/`. The
  reports published so far keep their broken `../../plots/` links until their next full rerun. The curves are
  shrunk with Pillow, imported only when plotting (matplotlib's own dependency; the maintainer's decision,
  2026-11-19).

## 2026-11-15

### Added

- **Planning comparison: the planner against trained policies** (`feature/planning-comparison`; roadmap, Phase 8
  "Planning and control", PR 3 of 3). `rl_navigation.planning_comparison` plays a `PlannerController` (the true map, or
  an online HC-SR04 map built from the observation's own readings; continuous and discrete actions at the tuned
  settings, now `rl_navigation.planning.TUNED_SETTINGS`) and any `Policy` on the same seeded layouts. It reports
  success with Wilson intervals, collisions, timeouts, SPL, clearance and step times, and an exact McNemar test per
  checkpoint against each planner (TD3 against P-online-c and DQN against P-online-d marked primary); it never imports
  `rl_core`. The root `compare_planner.py` loads the configs and checkpoints and sweeps ROB-2's noise and dropout values
  through `rl_core.robustness`. Records carry the commit, the working tree (with a content hash of any change, from the
  new stdlib `run_provenance.py`), the full setup, the map range, the robot radius and load averages, and are saved
  after every row; `--resume` continues a killed job only under an identical setup, and `--from-records` and
  `--timing-records` merge only records of the same code and seeds, listing any missing gate row as not played.
  `TESTING.md`
  `PLAN-2` (nominal, gates G1 to G4) and `PLAN-3` (sweep) are registered, to be judged once on layouts 30000 to 30499:
  G4 on the four nominal planner rows only, from a solo timing run (`--timing-records`), and `PLAN-1`'s search timing
  solo on the same layouts through `scripts/planning_timing/time_planner.py` (the maintainer's decisions,
  2026-11-15). Judged on 2026-11-19 (above).

### Changed

- **rl-core 0.2.0, part 4: matplotlib becomes the `rl-core[plot]` extra** (`feature/rl-core-plot-extra`; PR 4 of 4,
  the maintainer's decision D). A plain rl-core install no longer brings matplotlib: `rl_core.utils.visualization`
  imports it on a plot function's first call, and `rl_core.utils` now re-exports `plot_training_metrics` and
  `plot_benchmark_comparison`. Without the extra, the plot functions raise `ModuleNotFoundError` with the install
  command, and `train.py --plot`, `benchmark.py` without `--no-plot` and `BenchmarkRunner.run(save_plot=True)` stop
  before any checkpoint, log or output folder exists. `requirements-dev.txt`, `setup.sh` and `setup.ps1` install the
  extra, so CI still runs the plotting tests (`needs_matplotlib`, `test_ci_has_matplotlib`), and `release.py smoke`
  fails if rl-core's plain install contains matplotlib. Rule C1, the architect skill, ARCHITECTURE.md and the install
  docs say so. The full suite with matplotlib blocked: 5257 passed, 46 skipped.

## 2026-11-13

### Added

- **Teaching docs groundwork: a media rule and a source checker** (`docs/media-policy-and-checker`; the maintainer's
  request for a deep teaching update before 0.2.0, PR 0 of the docs plan). Images and clips live only in
  `docs/images/` (a PNG up to 60 KiB, a GIF up to 600 KiB, 6 MiB a regeneration), each listed in
  `scripts/doc_media.json` with the command that made it (CONTRIBUTING.md §5). `scripts/check_doc_sources.py`, stdlib
  only and run in CI's Checks job on every pull request, docs-only ones included, requires on the new `docs/learn/`
  pages that every dotted code pointer resolve in the source (parsed, never imported), that every number sit beside a
  benchmark-report link or a dated CHANGELOG citation whose heading exists, and that every image be listed, linked and
  within budget; it also refuses media outside `docs/images/`. Fourteen skeleton pages fix the names and headings of
  the learning path, challenge and algorithm pages so the next PRs can link to each other. The checker was written
  before its tests; a mutation check caught all 38 deliberate breaks across two rounds.

- **Planning on an occupancy grid: A\* and path smoothing** (`feature/planning-grid-astar`; roadmap, Phase 8
  "Planning and control", PR 1 of 3). `rl_navigation.planning` (NumPy, `sim` and `mapping.beams` only, so the robot
  imports it) builds a `PlanningGrid` from the true arena (exactly `occupancy_grid(inflate=)`) or from an occupied
  mask, inflating by the true distance to each occupied cell's square, and plans with 8-connected A\* (octile
  heuristic, no corner cutting, deterministic ties), a cheap `reachable` check that answers "no path" in about 8 ms
  instead of a 70 ms failed search, and farthest-visible shortcutting batched one ray cast per kept point. Optimality
  is checked against exhaustive search and an independent Bellman-Ford on 200 random grids; 19 mutations killed.
  `PLAN-1` (tuning seeds 10000 to 10199, alone on the Jetson): A\* 1.1 ms median and 23 ms p99, the shortcut 7.6 ms
  at worst; the judged timing gate runs in PR 3. The flood fill of `path_exists` is now `sim.layouts.connected`.

- **Teaching pages for the algorithms** (`docs/learn-algorithms`; docs PR 2). `docs/learn/algorithms/` explains
  REINFORCE and the Actor-Critics, PPO, DQN, DDPG and TD3, and SAC as implemented here: the idea, each update written
  from the code with a pointer to the function that computes it, the settings that matter (linked to `configs/`), the
  pitfalls, and the fixes this repository needed, each cited to its CHANGELOG entry (from all 91 algorithm entries).
  `docs/agents.md` keeps the reference (terms, classes, replay buffer, updates during an episode, the PyTorch backend
  with its own fixes, export). A numbers check against the sources corrected the DQN epsilon story (the 500-episode
  run ended near 0.08, the 750-episode budget from 2026-10-14 near the floor; the lesson was the unit) in the page
  and the dev-loop skill.

- **Teaching pages for the challenges** (`docs/learn-challenges`; docs PR 3). `docs/learn/challenges/` explains
  CartPole, Acrobot, MountainCar (both), Pendulum, LunarLander (both) and BipedalWalker: the task, the observation,
  action and reward (checked against Gymnasium 1.4.0), how an episode ends and why the solve threshold is what it is,
  who solves it (linked to `docs/results.md` and the reports), what was hard, with every caveat that left
  `results.md`, and the commands to try it. Challenges without a benchmark report quote their CHANGELOG entry
  verbatim. `scripts/check_doc_sources.py` also accepts a `TESTING.md` row as a source (`(TESTING.md \`TR-31\`)`).
  A numbers check of about 130 figures corrected three citation dates and one overclaim before the merge.

- **Planning: a pure-pursuit follower and the navigator** (`feature/planning-follower`; roadmap, Phase 8 "Planning and
  control", PR 2 of 3). `rl_navigation.planning` gains `PurePursuit`, which turns a planned path into the velocity
  commands the RL agents give (curvature 2 sin α / d, a projection window that cannot jump across a U-shaped path,
  turning on the spot past 25°), `continuous_action` and `safe_discrete_action` for the navigation environment's two
  action spaces (the discrete one checks the next 3 steps stay on free cells), and `Navigator`, which replans on the
  true map or on an online map built only from the readings already in each observation, steps its margin down when
  no path fits, frees a robot caught inside the inflation band, takes a goal cell within 0.15 m, and turns one way in
  place while no path exists. Tuned on layouts 10000 to 10199: on the true map 200 of 200 with either action kind
  (least clearance 0.131 and 0.142 m), on the online HC-SR04 map 194 and 193 of 200 with no collision; the 13 online
  timeouts stall behind false walls in the sonar map. Gates registered for PR 3's one judged run on seeds 30000 to
  30499 (`TESTING.md` `PLAN-1b`, the maintainer's decisions of 2026-11-13): success at least 98 % and 97 % on the true
  map and 93 % online, and the 99th percentile of a 10-step sliding mean at most 15 ms with every step under 100 ms
  (tuning: 11.1 ms and 63 ms at worst). The action mappings stay planning functions, so the robot imports no Gymnasium
  environment (the maintainer's decision).

### Changed

- **rl-core 0.2.0, part 1: a declared public API and all versions at 0.2.0** (`feature/rl-core-public-api`; the
  maintainer's decision D, 2026-11-13; PR 1 of 4). Every rl-core package now lists its public names in `__all__`;
  everything else is private. `tests/test_public_api.py` keeps every name 0.1.0 published (`RELEASED_0_1_0`, read
  from the tag) and fails if rl-challenges, rl-navigation, the examples or `docs/external-challenges.md` import a
  private name; the root scripts' deep imports are an explicit allowlist. `rl_core.utils` re-exports the four helpers
  the dependents used from deep paths. All three distributions are 0.2.0 with undated `## [0.2.0]` sections, the
  dependents require `rl-core~=0.2.0`, and `scripts/release.py check` refuses an undated or impossible release date,
  so nothing can be tagged before the release PR dates them. A shared deprecation helper and a test filter that turns
  only this repository's deprecation messages into errors come ready for parts 2 and 3. The three 0.2.0 wheels pass
  `release.py smoke-all` (57, 30 and 36 modules imported).

- **rl-core 0.2.0, part 2: the robustness benchmark leaves `training`** (`feature/rl-core-robustness-move`; PR 2 of
  4). `rl_core/training/robustness.py` is now `rl_core/robustness.py`, so the training package imports no challenge and
  the one package cycle (`training` ↔ `challenges`) is gone; a fresh-process test and a source rule keep it gone. The
  old path is a shim for one release: each of its nine names warns once at the caller's line and is the same object
  as at the new path, a star import still gives all nine, and mypy still types them; patching a name at the old path
  no longer changes behaviour. Every caller in the repository uses the new path.

- **rl-core 0.2.0, part 3: the legacy environment factories are deprecated** (`feature/rl-core-deprecate-factories`;
  PR 3 of 4). `make_env`, `make_vec_env` and `make_vec_env_from_config` of `rl_cartpole` and `rl_pendulum` warn once
  per call that they are removed in rl-challenges 0.3.0 and name the replacement (`CartPoleEnv(...)`,
  `make_env_from_config`, `training.num_envs` or a Gymnasium vector environment over the wrapper); a vector factory
  warns once in all, async included. Every challenge, `train.py` and the benchmark stay silent: all ten challenges
  build with warnings as errors. The repository's own uses moved to the replacements or assert the warning; the
  example script and `docs/environment_setup_summary.md` use the wrapper classes.

## 2026-11-12

### Added

- **A `release` skill** (`feature/release-skill`; the maintainer's request, 2026-11-12). `.claude/skills/release/`
  runs `docs/releasing.md` in order: the version bump and CHANGELOG section in a pull request, the local
  `scripts/release.py check`, the maintainer's signed tag commands in dependency order, watching the Release
  workflow, and checking the draft (assets, `SHA256SUMS`, notes against the CHANGELOG, prerelease flag). Signing the
  tag and publishing the draft stay the maintainer's. First used on `rl-core-v0.1.0` (run 43286857713, green; draft
  checked). `docs/releasing.md` no longer says the two release settings are off.

- **Circle extraction bridges dropped beams** (`feature/segment-scan-bridging`; roadmap, Phase 8 SLAM follow-up).
  `segment_scan` joins two usable beams across up to `FeatureSettings.max_bridged_angle` of unusable ones (default
  3°: 3 beams of the robot's 1° lidar, none of the 5.6° 64-beam lidar), with the breakpoint scaled by the angle
  spanned; a dropped beam never enters a fit. `feature_evaluation` reports `reachable_rate`, the share of visible
  circles that keep 8 usable beams. Judged once on seeds 151 to 200 (TESTING.md `CIRC-2`) against gates registered
  beforehand; the detection gate was lowered from 0.8 to 0.75 of `reachable_rate` after tuning on seeds 1 to 50 and
  before 151 to 200 were read (the maintainer's decision; under 0.8 the row fails, 0.622 against 0.661). At 30 %
  dropout on the 360-beam lidar: detection 0.622 against a bar of 0.620 (0.104 without bridging on seeds 1 to 50),
  false fits 0.004 (0.285); without dropout every `CIRC-1` gate still passes (NEES 2.93, detection 0.773). SLAM-1 at
  30 % dropout: 4 aligned failures against 5 without dropout, circles mapped 0.907 against 0.914 (17 failures without
  bridging on seeds 1 to 50). It was judged as a count of 3 beams and capped by angle after the review, because on the
  64-beam lidar a 3-beam bridge spans 22° and gave overconfident fits (NEES 24); the cap gives the judged segments
  exactly on 360 beams (0 of 4,800 scans differ) and no bridging on 64. Not verified: SLAM-1 on the 64-beam lidar, and
  the extraction timing alone on the machine (it was timed under shared load: 6.1 ms median, 10.8 ms p99).

### Fixed

- **Actor-Critic bootstraps a time-limit cut** (`fix/ac-time-limit-bootstrap`; review of 2026-11-11, W2 and W3).
  A new agent key `bootstrap_truncation` (default false) makes the discrete Actor-Critic, and the continuous one
  with `n_steps: 0`, add γ^(T−t)·V(s_T) to the Monte Carlo returns of an episode cut by a time limit or
  `max_steps_per_episode`, with V at the true next state. A termination is unchanged bit for bit. The bootstrap is
  written once per base class (`ActorCriticBase._bootstrap_cut`, `ContinuousActorCriticBase._add_bootstrap`), and
  PPO and continuous PPO now use it. REINFORCE has no critic and still treats a cut as an end, which a test now
  pins. On `configs/cartpole_actor_critic.yaml`, seeds 1 to 5 paired, 500,000 steps: it held 475 on 5 of 5 seeds
  against 4 of 5, and the final average was better on all 5 (mean 495.9 against 481.3; +6.8 to +23.5). Steps to
  solve fell from 374,332 to 231,271 on average. The committed config turns it on (the maintainer's decision), and
  `docs/benchmarks/cartpole_results.md` was rerun in full: the Actor-Critic row is now 945.6 episodes to solve and
  100% held, and the other agents' learning figures are unchanged. Not verified: Pendulum with `n_steps: 0` (the
  committed Pendulum config uses `n_steps: 8`, which already bootstrapped), and seeds other than 1 to 5.

- **Benchmark reports wrap their multi-environment note** (`fix/benchmark-report-wrap`). A report with an agent
  trained on several environments (`training.num_envs`) wrote its overshoot note as one 190-character line, which
  fails CI's markdownlint (MD013, 120); `benchmark.py` now wraps it at 100. A test builds such a report and checks
  every line outside a table.

- **SLAM re-acquisition after heading collapse** (`fix/slam-association-drift`; roadmap, Phase 8 SLAM follow-up,
  renamed from "Association drift" by the maintainer). The diagnosis on seeds 1 to 100 found association was not the
  cause (3 wrong pairings in 83,505; the oracle fails as often): after a long stretch without circles, one update
  linearised far from the true heading collapsed it. `EkfSlam` now adds EKF2's second-order heading term to every
  feature–landmark noise, computed with the unobservable frame (translation and rotation) removed and stacked over a
  scan's rows; FEJ's Jacobians are unchanged. `SlamSettings.second_order` defaults to on, a behaviour change for every
  `EkfSlam` user: `second_order=False` restores the previous filter. Judged once on seeds 201 to 250 against gates
  registered beforehand (`TESTING.md` `SLAM-3`): every gate passes, including the two SLAM-1 gates that failed on
  2026-11-10: ratio to dead reckoning 0.296 (≤ 0.40), 6 aligned failures (≤ 8; 3 in layouts with at most one
  circle; the gate passes with about 0.86 probability by chance), 1 collapse (≤ 2), median run NEES 3.04, no run
  below 0.5, and the 30 % dropout row still passes `CIRC-2`. `SLAM-2`: update median 9.77 ms with 30 landmarks
  against 10 ms, near the edge (the term costs 1.3 ms; accepted by the maintainer). Known limit: past about 0.5 rad
  of heading error the term bounds the damage but the pose does not stay consistent.

### Changed

- **The `release` skill publishes a draft once the maintainer says yes** (`docs/release-skill-publish`; the
  maintainer's request, 2026-11-12). After its draft check it asks for each tag by name and, on a yes, runs
  `gh release edit <tag> --draft=false`; tags stay the maintainer's. rl-core and rl-navigation 0.1.0 were published
  this way on 2026-11-12.

- **Tests that can fail, and CI on branch coverage** (`fix/tests-that-can-fail`; code-health passes of 2026-11-12,
  the maintainer's approved cleanup plan, PR 1 of 4). Tests that held no assertion or checked only a type now pin
  behaviour (logger levels and file output, the Random agent's exploration stream, hand-worked REINFORCE losses and
  Actor-Critic values), each shown to fail under a mutation of the code it covers; the REINFORCE and Actor-Critic
  copies in `test_agents_extensive.py` are one parametrized class; 34 unseeded `np.random` calls now use seeded
  generators; the run-queue overlap test no longer depends on sleeps overlapping. New nets: every challenge's
  `CONFIG_MAP` equals its `AGENT_CLASSES` (all 10 do), and every torch agent overrides or stubs the NumPy training
  maths it inherits (runs only where PyTorch is installed, not in CI); `TorchTD3Agent` now stubs `_td3_targets` and
  `_target_actions`. `scripts/write_reference_checkpoints.py` writes 15 reference checkpoints (380 KB in
  `tests/data/checkpoints/`), pinned by keys, dtypes, shapes and value hashes, for the checkpoint refactor that
  follows. CI and the Release workflow now require 90 % branch coverage (`--cov-branch --cov-fail-under=90`; the
  maintainer's decision), against 50 % line coverage before; the suite measures 94.8 % in `.venv`. Not verified: the
  branch coverage on CI's runner, which has no Box2D.

- **Agent checkpoints in a mixin; one Trainer step** (`refactor/agent-checkpoint-mixin`; the code-health cleanup,
  PR 2 of 4). `BaseAgent`'s save and load code (430 lines) moved unchanged to `CheckpointMixin`
  (`rl_core/agents/checkpointing.py`), which only `BaseAgent` lists, so every agent's and PyTorch backend's overrides
  still resolve first; `base_agent.py` falls from 702 to 272 lines and still exports the 0.1.0 names
  (`GENERATOR_KEY_PREFIX`, `OBSERVATION_KEY_PREFIX`, `OBS_NORM_KEY_PREFIX`, `check_checkpoint_shapes`). The discrete
  sampler moved to `DiscreteSampling` (REINFORCE, the discrete Actor-Critic and PPO). Both Trainer loops build each
  transition through one pure `_record_step`. Pinned by the reference checkpoints of PR 1 (load and save back the
  same keys, dtypes, shapes and values for 12 NumPy agents and 3 PyTorch backends), the bit-for-bit golden trainer
  tests of both loops, and `TESTING.md` `TR-15` (488 passed); 22 mutations killed. The step costs about 1 µs more
  per environment step with a random agent (1.5 to 4 % of the Trainer's own overhead). No learning run: the golden
  tests pin the trajectories exactly.

- **Pendulum Actor-Critic trains on 8 environments** (`chore/pendulum-ac-8-envs`; the maintainer's decision,
  2026-11-12). `configs/pendulum_actor_critic.yaml` takes rl-zoo's layout (`num_envs: 8`, `update_every: 8`: one A2C
  step over 64 transitions), as measured on 2026-11-10: seeds 1 to 5, 1,000,000 steps, final training averages -227.6
  to -268.7 (mean -244.1, against -282.7 on one environment; better on all 5), 2 of 5 reach -200 (episodes 2613 and
  3724) and none holds it; greedy evaluation is worse, -184.0 ± 42.7 against -170.0 ± 25.9; 249 s a seed against
  329 s. `docs/benchmarks/pendulum_results.md` was rerun in full: the Actor-Critic row reproduces that run seed for
  seed, and the DDPG, PPO and random rows are unchanged but for their times. The plot in `plots/` is not refreshed
  (the maintainer's folder).

- **The localization comparison is a package; one NaN-on-empty average** (`refactor/split-localization-comparison`;
  the code-health cleanup, PR 3 of 4). `rl_navigation/estimation/comparison.py` (1,063 lines) is now the
  `comparison/` package (instrumentation, records, metrics, runner, report, cli), moved unchanged; it re-exports its
  28 public names and `python -m rl_navigation.estimation.comparison` still runs. A report merged from saved records is
  byte-identical to the old code's. The mean and median that return NaN when empty, repeated in the SLAM, feature and
  mapping evaluations and in `_median_steps`, are now `rl_navigation.estimation.averages`.

- **Shared test batches, the docs caught up** (`refactor/test-helpers-and-docs`; the code-health cleanup, PR 4 of 4).
  `tests/helpers.py` gains `continuous_batch` and `discrete_batch`, used by 10 test files instead of their own
  builders (the hand-worked ones keep theirs); the CLI-override tests move from `test_train_video.py` to
  `test_train_main.py` and run a real agent instead of stubs; `test_torch_ddpg_agent.py` is `test_torch_backends.py`.
  A convention test requires every `__main__.py` under `packages/` to call its entry point only under
  `if __name__ == "__main__":` (the release smoke imports every module; `comparison/__main__.py` did not, and the
  Packages job failed on it). `ARCHITECTURE.md`'s diagrams show TD3 and SAC, the challenge registry, the one
  `training` ↔ `challenges` cycle (through `training/robustness.py`), the checkpoint mixin and the comparison
  package. `TESTING.md` records the published releases (`CI-10`) and the 2026-11-12 CartPole rerun dates; the
  roadmap drops a met gate and gains the follow-ups left only in CHANGELOG. Test and assertion counts are unchanged
  in every migrated file.

- **MountainCar-v0's -110 hold closed as a documented limit** (the maintainer's decision, 2026-11-12). With the
  committed DQN config (observations normalised when sampled), all of seeds 1 to 5 and 11 to 15 reach -110 but 3 of
  10 hold it (final averages -106 to -119; CHANGELOG.md, 2026-11-04). Tried without closing it: Polyak `tau`, a higher
  learning rate, `batch_size` 256 (2026-10-27), prioritised replay (2026-10-27), Double DQN and Dueling DQN
  (2026-10-29); none held more seeds. The -110 rule judges the training average with exploration included; rl-zoo's
  -100.8 is a greedy evaluation, the measure the agent already reaches (greedy -100 to -107 on seed 4 mid-run). The
  SAC BipedalWalker hold is parked on the same grounds (greedy 321 to 327 on every seed), to revisit with gSDE.

## 2026-11-11

### Added

- **Importable libraries with GitHub Releases** (roadmap, Workflow Tooling; the maintainer's request and approved
  plan of 2026-11-11; PRs 1 to 5 below). The code is three distributions with unchanged import names: `rl-core` (the
  framework a game project imports), `rl-navigation` (the robot's libraries, NumPy only) and `rl-challenges` (the six
  classic and Box2D challenges), each with its own version from 0.1.0 and CHANGELOG under `packages/<dist>/`.
  Challenges register through the `rl_core.challenges` entry-point group, a pushed `<dist>-v<version>` tag drafts a
  GitHub Release, and a worktree tests its own code in its own layered environment. The deferred follow-ups (CLIs as
  console scripts, configs as package data, an optional `rl-core[plots]`, native ROS 2 packaging) are the roadmap's
  "Library follow-ups". Not verified: a real tag run of `release.yml` (it first runs on the first tag), the `Packages`
  job on GitHub's runners, `setup.ps1` on Windows, and the repository settings `docs/releasing.md` lists for the
  maintainer.
- **Training on another project's environment** (`feature/external-challenge-guide`). `docs/external-challenges.md`
  builds a toy game project end to end: a Gymnasium environment, a `BaseEnvWrapper`, a `@register_challenge`
  challenge declared as one entry point, a config, and training from the game's own virtual environment with this
  checkout's `train.py` and `benchmark.py` (run as written: 20 PPO episodes, a 50-episode benchmark report). README
  gains a section on using the distributions elsewhere. Not verified: installing from a release URL (no release
  yet), a continuous-action game, Windows.

- **Releases from a pushed tag** (`feature/release-workflow`). `.github/workflows/release.yml` runs on a tag
  `<dist>-v<version>`: `scripts/release.py check` refuses a tag off `develop`, one that differs from the distribution's
  version (spelled out: `v0.1` is not `0.1.0`), a version without a CHANGELOG section, and a distribution whose in-repo
  requirements, its extras' included, have no tag at their in-tree versions; then the tests run, `python -m build`
  makes the sdist and wheel, `release.py smoke` installs the wheel (with the published wheels of what a plain install
  requires) in a fresh environment, imports every module a plain install can and checks each package's `py.typed`,
  `SHA256SUMS` is written, and a **draft** GitHub Release is opened, a prerelease (`rc`, `.dev`) marked as one. A run on
  a tag whose draft exists refreshes its notes, title, prerelease flag and files; a published release is never changed.
  A dependency whose release is still a draft stops the run with "has no published release", and any other `gh` error
  is printed as it is. Only the publish job can write, to releases; `gh` is told the repository with `GH_REPO`, which a
  new `tests/test_ci_policy.py` rule checks. The non-required `Packages` CI job builds the three distributions on every
  pull request and smoke-tests each (rl-core imported 54 modules, rl-navigation 28 with only NumPy loaded,
  rl-challenges 30, measured locally), then runs the 19 robot-side test files from the rl-navigation wheel alone on
  NumPy 1.26 (783 passed locally, `pytest --noconftest -o addopts=""` with only that wheel, NumPy 1.26.4 and pytest
  installed). `rl-navigation` now requires NumPy 1.26 or newer, and its `challenge` extra Gymnasium too. `build` joins
  the dev tools. `docs/releasing.md` has installing by release URL (every `rl-*` wheel in one command, since there is
  no index to fall back on), the steps, the order of the first tags, a breaking `rl-core` change and the two
  repository settings for the maintainer (immutable releases, a tag ruleset).

- **Per-worktree environments** (`feature/challenge-entry-points`). `scripts/worktree_venv.sh <worktree>` makes
  `<worktree>/.venv`, layered on the main checkout's `.venv` (one `.pth` line) and holding an editable install of
  the worktree, offline in about 10 s. `tests/conftest.py` stops a run whose `rl_core` comes from outside the
  repository it tests, so a worktree can no longer pass or fail on the main checkout's code. The `dev-loop` and
  `experiment-runner` skills and CLAUDE.md use the worktree's interpreter instead of `PYTHONPATH=<worktree>/src`.

### Changed

- **Every version is defined once** (`feature/pin-dependencies`; the maintainer's request, 2026-11-11). A new
  `requirements-lock.txt` pins the 70 third-party packages the development environments, CI and the Release workflow
  install, at the versions of CI's last green run (run 43092816464) plus the local environment's for what CI does not
  install (the video and box2d extras, the box2d build tools; pillow 11.3.0, which moviepy 2.2.1 needs, so Dependabot
  ignores pillow 12 until moviepy allows it), and colorama for Windows. `requirements-dev.txt` starts with
  `-c requirements-lock.txt`, so every `pip install -r requirements-dev.txt` is pinned, extras included; `setup.sh`,
  `setup.ps1`, every `ci.yml` job, `release.yml` and `release.py smoke` (which now refuses to run without the lock)
  install through it. The Packages job's NumPy leg overrides only NumPy, on purpose, with rl-navigation's floor read
  from its `pyproject.toml`. PyTorch stays outside the lock, from PyTorch's CUDA index. The distributions keep floors,
  one per package (NumPy 1.26 everywhere; box2d-py a floor, its exact version now the lock's), so a robot or a game is
  not tied to the pins. rl-challenges' version comes from `rl_cartpole.__version__`, the same `attr` style as the
  other two. Python's version is `.python-version` (setup-python's `python-version-file`, `setup.sh`, `setup.ps1`),
  and markdownlint-cli's is `ci.yml`'s `MARKDOWNLINT_CLI_VERSION`. Pre-commit's Ruff, mypy and Bandit hooks run the
  activated environment's own tools (`repo: local`), which retires the drift between pre-commit's Ruff 0.1.15 and
  CI's. `-Update` and `--upgrade` now re-sync an environment to the lock. `tests/test_versions.py` holds all of it: one
  exact pin per package, one floor per package, every pin within every floor, every package the dev install pulls in
  pinned, no version written in a script, workflow or module outside these places, every install through the lock,
  one Python and one markdownlint version. Not verified: `setup.ps1` on Windows (and Windows wheels for every pin), the
  gpu profile with the lock, Dependabot's first run on the lock (GitHub's docs say its pip updater reads any `.txt`
  file; they do not say how it treats the `-c` line).

- **Docs, skills and review rules follow the `packages/` layout** (`feature/package-docs-sweep`). Every path to the
  code (in the skills, CLAUDE.md, GEMINI.md, ARCHITECTURE.md, CONTRIBUTING.md, TESTING.md, `docs/` and
  `.brooks-lint.yaml`) and every install and gate command now names `packages/<dist>/src/`,
  `requirements-dev.txt`, `mypy` (its file list is in `pyproject.toml`) and `bandit -r packages/ benchmark.py`.
  ARCHITECTURE.md gains a Distributions diagram (the three distributions, their requirements and the entry points)
  and labels the component diagram's layers by distribution. `docs/navigation.md` says how a ROS 2 node installs
  `rl-navigation`: a virtual environment made with `--system-site-packages` on Ubuntu 24.04. `tests/test_packages.py`
  lists what a distribution must have (its folder's name, README, CHANGELOG section for its version, LICENSE, no
  `[tool.ruff]`, a `requirements-dev.txt` line, installed metadata at its version, requirements on another
  distribution that admit its version, no tracked file left in `src/`, a `py.typed` marker in every import package,
  every third-party import declared as a requirement or in an extra, and NumPy only on rl-navigation's robot side), so
  a new library starts as a copied folder. `rl-challenges` now declares Gymnasium and NumPy, which its modules import
  directly. The doc-sync, dev-loop and pr-reviewer skills know the per-distribution CHANGELOGs and that dependencies
  live in `packages/*/pyproject.toml`.

- **Three distributions under `packages/`** (`feature/split-distributions`). The single `rl-cartpole` distribution is
  split, with unchanged import names, into `rl-core` (`packages/rl-core/src/rl_core`), `rl-navigation`
  (`rl_navigation`: NumPy only, extras `gym`, `challenge` and `video`) and `rl-challenges` (the six challenge
  packages, extra `box2d`), each with its own `pyproject.toml`, README, CHANGELOG, LICENSE and `py.typed` marker, at
  version 0.1.0 (`rl_core.__version__`, `rl_navigation.__version__`). `src/benchmark.py` is now `benchmark.py` at
  the root. The root `pyproject.toml` holds only tool configuration, and `requirements-dev.txt` (which replaces the
  stale `requirements.txt`) installs all three editable with the dev tools; `setup.sh`, `setup.ps1`, CI, Dependabot
  (which now ignores the three `rl-*` names, unregistered on PyPI) and pre-commit follow. The scripts and tests no
  longer put `src/` on `sys.path`. Coverage names each `src/` root, since `--cov=packages` would leave out every
  module no test imports. A library's missing-extra message names the extra (rl-core's `onnx` or `torch`,
  rl-navigation's `video`) rather than a checkout path. An environment made before this change runs `./setup.sh` (or
  `setup.ps1`) again, which removes the old `rl-cartpole`; the untracked `src/` left behind is safe to delete. **This
  PR merges together with the next one** (`feature/package-docs-sweep`): until then the docs, skills and review rules
  still name `src/` paths and `pip install -e ".[...]"`, which no longer installs the code.

- **Challenges are found through entry points** (`feature/challenge-entry-points`). `discover_challenges()` imports the
  modules declared in the `rl_core.challenges` entry-point group (`pyproject.toml`, one line per package) instead of
  scanning the directory beside `rl_core`, so a challenge can live in another distribution or project. This repository's
  distributions load first and the rest by distribution and entry name, so the order no longer depends on `sys.path` and
  a plugin cannot take an in-repo key; a module declared twice loads once, an entry name reused for another module is
  recorded as a clash, a module that raises or calls `sys.exit` on import is recorded rather than ending the run, and
  failures are keyed by the module's package, so the messages are unchanged. With no challenge registered the
  unknown-challenge error says how to install them. The tests see only this repository's entry points (they replace the
  public `registry.challenge_entry_points`), and the private-access scan now reads `tests/conftest.py` and
  `tests/helpers.py` too. An existing environment must re-run its editable install once (`./setup.sh`), since entry
  points are installed metadata.

- **Docs and diagrams are a step of every PR** (`fix/review-doc-fixes`). The `doc-sync` skill gains a "Diagrams"
  step: update every Mermaid diagram a change makes false, and add one where it explains the change better than
  prose (a module whose parts call each other, a class hierarchy, a state machine, a cross-package data flow).
  The `pr-reviewer` skill checks that the docs were updated in the PR and that diagrams match the code, defines its
  three severities, and requires `TESTING.md` `TR-15` from `.venv-gpu` when a change can reach the PyTorch agents
  (CI has no PyTorch, so a broken `backend: torch` config passes it); `dev-loop` step 8 points at both.

### Fixed

- **Stale numbers and wrong claims found by the agent and challenge review** (`fix/review-doc-fixes`). Comments
  and docs only; no config value changed. Pendulum Continuous Actor-Critic and DDPG numbers in `docs/results.md`
  and the config headers brought to the current report (-170 ± 26; -158.3 ± 24.8); the CartPole REINFORCE and
  Actor-Critic optimizer comments matched to the report (4 of 5, holding 3; solve at episode 1272 on average);
  the navigation robot is described as also told the goal's distance and bearing, not seeing "only its range
  sensors"; `value_coef` comments state that this repo's critic loss carries a ½, so 0.5 here is SB3's `vf_coef`
  0.25; the discrete `ActorCriticAgent` is described as REINFORCE with a learned baseline, not A2C, and REINFORCE's
  per-episode return standardisation as a (slightly biased) heuristic; README notes which reports lack an agent
  and the held-out seeds of LunarLander DQN and LunarLanderContinuous TD3, and Acrobot DQN's tuning on its
  reporting seeds. Review reports: `~/rl-experiments/review-2026-11-11/`.

- **A checkpoint that does not fit the agent is refused before anything loads**
  (`fix/checkpoint-shape-check`). A review of every agent (2026-11-11) found that `load()` assigned a
  checkpoint's arrays before checking them: one saved with another `hidden_dim` loaded silently under SGD (weights
  of the other width, `hidden_dim` unchanged) and half-loaded under Adam (weights replaced, then the optimizer state
  raised; DQN had already restored its replay buffer), and one missing a weight raised `KeyError` part-way.
  `BaseAgent.load` now checks, before any assignment, that every array the agent saves is present and has the
  agent's shape, and raises `ValueError` naming the entry (and both shapes); the agent is then unchanged. Entries an
  older file legitimately lacks (Adam moments of an SGD run, DQN's counters, a replay buffer) are listed per class
  and still load. `ContinuousRandomAgent` refuses a checkpoint of other dimensions or bounds instead of adopting
  them. `record.py` builds its agent on the NumPy backend, as `export.py` and `robustness.py` do, so a
  `backend: torch` run records without PyTorch; a test pins SAC's PyTorch gradient at the `log_std` bounds. Tests:
  `tests/test_checkpoint_shapes.py` (64), full suite 4108 passed; `TESTING.md` `TR-15` from `.venv-gpu` 441 passed.
  No update rule changed, so no learning run.

## 2026-11-10

### Added

- **Landmark EKF-SLAM on the 360-beam lidar** (`feature/landmark-ekf-slam`; PR 2b of the Phase 8 item "Occupancy-grid
  mapping and SLAM"; judged against registered gates and failing 2 of 9, shipped with the failure recorded, the
  maintainer's decision of 2026-11-10): `rl_navigation.slam.EkfSlam` maps PR 2a's circle features without known poses.
  It follows Thrun's Tables 10.1 and 10.2 with a provisional landmark list, uses first-estimate Jacobians (Huang et al.
  2008) so the unobservable heading is not made falsely certain, keeps each circle's radius in the state, makes one
  batch Joseph update per scan with maximum-likelihood association gated at χ²₃ 0.99 (labelled features at 0.999), adds
  a model-error floor of 1.5 × the range noise per feature, and never raises on a scan's content (unsound features
  skipped; an update leaving the state non-finite, P indefinite or the pose off the arena is undone).
  `rl_navigation.slam.evaluation` is the desk tool behind TESTING.md `SLAM-1` and `SLAM-2`. Gates were set by the
  maintainer after tuning on seeds 1 to 20 and a check on 21 to 50, registered, then judged once on seeds 101 to 150,
  600 steps. The 360-beam row passes 7 of 9: error after SE(2) alignment 0.064 m mean and 11 mm median (≤ 0.10, ≤ 0.03),
  NEES under the 95 % bound on 0.960 of steps (≥ 0.88), circles mapped 0.803 (≥ 0.80), spurious 0.24 and duplicates 0.06
  per run (≤ 0.6, ≤ 0.2), lost 13 of 50 (≤ 15). It fails 2: position RMSE 0.443 of dead reckoning's (≤ 0.40; 0.354 m
  against 0.799 m, dead reckoning better than on tuning seeds' 0.93 m) and 9 runs above 0.10 m after alignment (≤ 8; 4
  of them association failures, as the oracle-labelled row has 5, and seed 113 has no circle). Reported without gates:
  30 % dropout (lost 25 of 50; PR 2a's segmentation splits at every dropped beam), oracle association, σ 2 cm, the
  64-beam lidar (lost 49 of 50) and the ceiling, `EkfLocalizer` on the true map (0.9 mm). `SLAM-2` on one Jetson core:
  an update 7.5 ms median with 10 landmarks and 8.4 ms with 30 (≤ 10 ms; p99 ≤ 30 ms), `predict` 0.19 ms (≤ 0.2 ms). -
  **Circle features from a 360-beam lidar** (`feature/lidar-circle-features`; PR 2a of the Phase 8 item "Occupancy-grid
  mapping and SLAM", whose PR 2, landmark EKF-SLAM, is split into 2a features and 2b the filter; stacked on the EKF
  fix): `rl_navigation.slam.features` (NumPy and `sim` only) splits a scan into segments at range jumps, fits a circle
  to each of 8 points or more by weighted Gauss-Newton from a Kasa start, with each residual weighted by the range noise
  projected on the surface normal, and reports its covariance from (JᵀJ)⁻¹. A fit is kept only if it passes a chi-square
  test, its radius is 0.1 to 0.8 m, it is convex towards the robot, two lines (a box corner or a wall) do not explain
  the points better, and its standard deviations are under 0.1 m. The robot's lidar is the maintainer's choice of
  2026-11-09: 360° at about 1° per beam. `rl_navigation.slam.feature_evaluation` is the desk tool behind TESTING.md
  `CIRC-1`. Pre-registered and judged once on seeds 101 to 150 (360 beams, σ 1 cm), all gates pass: fit NEES mean 3.22
  (gate 2.5 to 3.5; 2.8 to 2.9 on tuning seeds), false fits 0.0005 (≤ 0.005), detection 0.764 (≥ 0.70), centre error
  median 5.7 mm and p95 2.4 cm (≤ 10 mm, ≤ 4 cm), extraction 6.4 ms median and 11.1 ms p99 on one Jetson core (≤ 8 ms, ≤
  15 ms). Reported without gates: σ 2 cm (false fits 0.022, centre median 12 mm) and the 64-beam default (detection
  0.80, 0.19 fits per scan). The SLAM filter is PR 2b. - **Several training environments on one update clock, and PPO
  with several environments** (`feature/parallel-envs-one-clock`; PR 2, the last of the roadmap item "Parallel
  environments for the on-policy agents", which is now complete; stacked on PR 1): - **`update_every` with `num_envs`**:
  every `update_every` vector steps the trainer hands the agent one window holding each environment's steps
  (`update_segments`): segments of episodes that ended first, then the open one cut at the boundary, which bootstraps.
  The continuous Actor-Critic takes one A2C step over the window (targets from the same weights, each segment
  bootstrapped from its own next state, advantages normalised jointly, gradient clipping over the window); one segment
  trains exactly as `update` does. PPO, both kinds, accepts several environments only with this layout (`rollout_steps`
  a multiple of `update_every × num_envs`, trained once per full rollout, so the stored old log-probabilities stay those
  of collection); whole-episode PPO at N > 1 stays refused. With `update_every`, an evaluation or checkpoint can come
  before an episode's last steps are trained on. Asynchronous environments are deferred until a measured speedup. - **N
  = 1 unchanged**: the trainer golden's three arms, now including the Pendulum Actor-Critic with `update_every: 8`
  through the new collector, match bit for bit. - **CartPole PPO, 4 environments × 64 steps** (seeds 1 to 5, 200,000
  steps; claim fixed beforehand): solves and holds 475 on 5 of 5, 87,165 steps to solve on average against 79,556 with
  one environment. - **Pendulum continuous Actor-Critic, 8 environments × 8 steps** (rl-zoo's A2C layout; seeds 1 to 5
  paired against the committed config, 1,000,000 steps): final 100-episode training averages -244.1 against -282.7,
  better on all 5 seeds (by 7.2 to 63.6), so it wins under the project's rule; no seed holds -200; greedy evaluation
  -184.0 ± 42.7 against -170.0 ± 25.9; about 260 s a seed against 329 s. A second arm at `learning_rate: 0.002`
  (measurement only): -264.7, one seed 21.3 below the baseline. The committed config is unchanged; adopting the layout
  is the maintainer's decision (Code Health item). - The experiment-runner skill now says queued runs import a frozen
  copy of `src`: PR 2's first runs were cancelled because they could have imported code under a mutation check.
  TESTING.md `TR-38`.

### Fixed

- **The EKF reports itself lost when its estimate leaves the map** (`fix/ekf-sparse-held-scans`; the State estimation
  follow-up "The EKF's hold leaves sparse HC-SR04 scans quiet"; the maintainer's decisions of 2026-11-10):
  - **The cause was not sparse held scans.** Held scans with one candidate explained 6 and 21 of about 2,100 and
    2,400 confidently-wrong steps. About half of the HC-SR04's came from a lost estimate outside the arena's walls,
    where every sonar is nonlinear or reads nothing, so no scan counted toward the reset; the estimate gets there
    through held updates (56 to 74 %) or dead reckoning, and the silence predates the hold. The rise the 2026-11-09
    entry reported (0.321 to 0.354, 0.308 to 0.341) is within seed noise (paired over 50 seeds, +0.033 with 95 %
    intervals spanning 0); the hold's lidar gains stand.
  - **The fix.** A scan with no candidate beam counts toward the reset when the estimate is off the map
    (`EkfLocalizer(count_off_map=True)`, the default; `RangeMap.free(points, margin)` moved up from `ParticleMap`,
    margin 0 so a robot tracked against a wall is not flagged). Designed on seeds 101 to 120 and 1 to 100, judged
    once on 121 to 150, every pre-registered claim passed: HC-SR04 confidently wrong 0.162 and 0.190 (limit 0.25),
    lidar 0.135 and 0.188 (limits 0.203 and 0.282), recoveries within 2 of 30, collapsed steps within 15 %.
  - **Over all 50 seeds** (`docs/benchmarks/localization_results.md`, regenerated): HC-SR04 confidently wrong 0.354
    to 0.163 and 0.341 to 0.189, lidar 0.123 to 0.124 and 0.201 to 0.165; kidnap recovery 12 to 28 % (was 14 to 30 %;
    one run fewer on two rows). Every tracking run (`EST-1`, both with the default and `count_off_map=False`), every
    MCL figure and `EST-4` are bit-identical.
  - **A new column, "Wrong with σ < 5 cm"**: the confidently-wrong share counting only steps whose position standard
    deviation (larger eigenvalue) is under 5 cm, so a filter waiting at the 0.2 m reset floor is not called
    confident. EKF: HC-SR04 0.095 and 0.126, lidar 0.052 and 0.094; MCL 0.280, 0.282, 0.127 and 0.118.
  - Supersedes the 2026-11-09 figures "14 to 30 %" recovery and "12.3 to 35.4 %" confidently wrong. TESTING.md
    `EST-1`, `EST-3`, `EST-4`.

## 2026-11-09

### Added

- **Several training environments for REINFORCE and the Actor-Critics** (`feature/parallel-envs-n-envs`; PR 1 of the
  roadmap item "Parallel environments for the on-policy agents", stacked on PR 0):
  - **`training.num_envs: N`** (default 1) steps N copies of the training environment in lockstep through an
    in-process batched pool (`rl_core/training/parallel.py`): select every action, then step every environment. Each
    finished episode is handed to the agent as its own batch, so a time-limit or trainer cut still bootstraps and a
    termination does not. Environment 0 keeps the run's seed; the others get independent `SeedSequence` streams
    (`seeding.env_seed`, not `seed + i`). Evaluation and checkpoints fire once per vector step, named by the
    episodes recorded; a step budget lets running episodes finish (at most (N−1) × the longest episode over).
  - **Refused at N > 1**: PPO and the replay-buffer agents (an `enable_parallel_envs` hook that agents opt into),
    `update_every`, rendering and video, and resuming with a different N. A resume at N > 1 is reproducible but drops
    the episodes in flight.
  - **N = 1 is unchanged**: no key and `num_envs: 1` run the old loop, and the new collector forced to one
    environment matches the trainer golden bit for bit (its third arm); both one-environment benchmark reruns
    reproduce `docs/benchmarks/cartpole_results.md` exactly.
  - **CartPole, seeds 1 to 5, 500,000 steps** (pre-registered: no worse than one environment): REINFORCE solves 5 of
    5 with 4 environments against 4 of 5 (steps to solve 320,676 against 318,029); the Actor-Critic 5 of 5 against 5
    of 5, holding 475 on 5 against 4 and solving in 272,136 steps against 374,332. Wall time per seed unchanged.
    TESTING.md `TR-37`. No committed config changes.

- **A golden of seeded training runs** (`feature/parallel-envs`; PR 0 of the roadmap item "Parallel environments for
  the on-policy agents"): `tests/test_trainer_golden.py` runs `Trainer.train()` on 13 tiny seeded cases (REINFORCE,
  Actor-Critic, PPO and DQN in both action kinds where they exist; linear and reward-threshold curricula; observation
  normalisation; a trainer cut and time-limit truncation; evaluation with and without an evaluation environment;
  `save_frequency` and `save_final`; a step budget; `is_success`) and compares every episode, metric record,
  checkpoint name and key, the final agent state and the environment's generators with arrays recorded on develop
  (`tests/data/trainer_training.npz`; floats to a relative 1e-12, the rest exactly; `RECORD_TRAINER_GOLDEN=1`
  re-records, `TRAINER_GOLDEN_EXACT=1` demands bit-for-bit). Each case also runs with `num_envs: 1`; six deliberate
  trainer mutations (a draw order, a lost bootstrap, chunks off by one, an early evaluation, a skipped final save, a
  curriculum fed the wrong reward) are all caught. Tests only.

- **EKF robustness: a held update keeps its covariance** (`feature/ekf-robustness`; the maintainer's decisions of
  2026-11-09):
  - **The cause.** After a reset (a kidnapping, or a wrong wall matched near a corner) the next scan's update could
    not converge and was plainly inconsistent with the prediction (NIS in the thousands), yet it still shrank the
    covariance from 200 mm to about 2 mm round a wrong pose. Seed 131's lost HC-SR04 run (`EST-3`, 30 % dropout)
    began when a sonar matched the wrong wall near a corner while its neighbour was a dropout.
  - **The hold.** An update whose iteration refused a step, or whose NIS at the first linearization exceeds the
    chi-square 0.999 quantile (Wilson-Hilferty, at most 3 % high at one beam), keeps the moved estimate but the prior
    covariance, and counts toward the reset when it has at least `min_candidates` candidates. `UpdateResult.held`;
    `EkfLocalizer(nis_quantile=0.999)`, with `None` turning the hold off (bit-identical to the old filter on all 200
    `EST-1` runs). Chosen over freezing the estimate as well (4 of 14 bump recoveries instead of 11, lidar tracking
    error six times higher), inflating the covariance (a lost `EST-1` run) and refused-step-only (seed 131 stays
    lost).
  - **Results** (full reruns of `EST-1` and the EKF part of `EST-3`; MCL's rows bit-identical): tracking unchanged
    to 4 decimals (mean NEES 3.05 to 3.25); the lost HC-SR04 run is gone (0 of 50, position RMSE 6.8 mm against
    0.33 m, mean NEES 3.38 against 279); kidnap recovery with the lidar 0.16 to 0.30 and 0.10 to 0.24, with the
    HC-SR04 0.16 to 0.20 and 0.18 to 0.14 (9 against 7 of 50, within noise); steps collapsed onto a wrong pose after
    a kidnapping fall by 89 % and 81 % (lidar) and 41 % and 10 % (HC-SR04). `EST-4`'s seed 101 now re-localizes 138
    steps after the kidnapping.
  - **Not better: the HC-SR04's "confidently wrong" share** rose from 0.321 to 0.354 and 0.308 to 0.341, mostly
    filters sitting at the 0.2 m reset floor 1 to 2 m off; shipped with a follow-up item (the maintainer's decision).
  - **Correction.** The 2026-11-08 entry says an HC-SR04 0.3 rad bump fires no reset because its beams turn
    nonlinear; in fact three of its four candidate sonars agree with the wrong heading. It stays a documented limit,
    and the roadmap criterion "a reset fires for the 0.3 rad HC-SR04 bump" was dropped (the maintainer's decision).
  - Superseded figures: the EKF rows of `docs/benchmarks/localization_results.md` (regenerated), the EKF's 10 to 18 %
    recovery and its 23.9 to 32.1 % confidently-wrong share (now 14 to 30 % and 12.3 to 35.4 %), and the 2026-11-08
    "199 of 200 bit-identical" `EST-1` figures (now 183 of 200 runs differ from before the hold). TESTING.md `EST-1`,
    `EST-3`, `EST-4`.

- **Occupancy-grid mapping with known poses** (`feature/occupancy-grid-mapping`; PR 1 of the roadmap item
  "Occupancy-grid mapping and SLAM"):
  - **`rl_navigation.mapping`** builds a log-odds occupancy grid (Thrun, Burgard and Fox, *Probabilistic Robotics*,
    Table 9.1) from range scans at known poses: an exact vectorised traversal of each beam's cells (half-open
    intervals, so a hit on a cell border goes to the far cell), the endpoint cell occupied and the cells before it
    free, clamped to [0.12, 0.97]. Presets: the lidar `p_hit` 0.7 and `p_miss` 0.45 (one hit makes a cell occupied,
    18 misses free it again), the HC-SR04 0.6 and 0.45, each of its five cone rays traced with the mount's reading.
    Readings at maximum range, dropouts and NaN change nothing. 5 cm cells by default.
  - **Layering.** The core imports NumPy and `rl_navigation.sim` only, a peer of `estimation`; only the desk tool
    `mapping.evaluation` imports `estimation`, to drive runs through `run_trial` with a recording stub. The sensors'
    mount geometry (`RangeSensor.mount_origins`, `ray_angles`) and the usable-reading rule (`usable_readings`,
    `RangeLimits`) moved into `sim`; `true_ranges` is bit-identical to before (an oracle test against the old code),
    and MCL's update time is unchanged.
  - **`MAP-1`** (judged once on fresh seeds 101 to 150, 600 steps, own dropout and 30 %; criteria fixed beforehand):
    the lidar passes every gate: accuracy 0.9996, occupied precision 1.0000, recall of seen surfaces 0.937 and 0.953,
    free-space coverage 0.984 and 0.983, at most 2 false-free cells in any run (at the gate: one seed's 2 cells
    straddle a real 2.1 cm gap between two boxes, which the metric counts; another's 1 cell is a 3.4σ reading). The
    HC-SR04, reported without a gate (the maintainer's decision): accuracy 0.991, precision 0.87 to 0.88, recall
    0.84 to 0.85, coverage 0.91 to 0.92. Built from dead reckoning instead of the true poses, the lidar map falls to
    precision 0.34 with 439 false-free cells per run on average: the case for SLAM. About 5 minutes on the Jetson.
  - **`MAP-2`**: an update takes 1.3 ms (lidar, 64 beams, 100 × 100 cells), 0.7 ms (HC-SR04) and 3.4 ms (lidar,
    400 × 400) on the Jetson Orin Nano. TESTING.md `MAP-1` and `MAP-2`.

- **Why Pendulum PPO collapses with observation normalisation: a fit problem, not a defect**
  (`fix/pendulum-ppo-normalisation`; closes the Code Health item; the maintainer's decision, 2026-11-09):
  - **No code defect.** With `normalize_observations: true`, the old log-probs PPO stores match those at collection
    to 1e-14 and the first mini-batch's ratio is exactly 1, on all 90 updates of seed 5 and every update of 11 runs.
    Seed 5 reproduces exactly (final 100-episode average -1005.6; seeds 1 to 5 hold -200 on 2 of 5, mean -360.7).
  - **Cause.** The normaliser's statistics keep moving all run (seed 5's mean of θ̇ from -0.04 at episode 506 to
    +0.91 at the end) while the learning rate and clip range anneal to 0, so late in the run the policy cannot follow
    its shifting inputs; its actions saturate and its failures shift the statistics further. Decisive: seed 5's
    weights from episode 990 score -1028 greedy with their own statistics and -201 with those of episode 781 (10
    evaluation episodes each); every snapshot from episode 451 on scores -183 to -315 under mid-run statistics.
  - **Freezing is not a better config.** Statistics frozen after episode 310 remove seed 5's slide (final -145.8,
    held); a rule fixed beforehand, frozen after episode 100 on seeds 1 to 5, holds on 3 of 5 (mean -191.8) against
    the committed config's 4 of 5 (-186.5, without normalisation). `configs/pendulum_ppo.yaml` is unchanged and no
    freeze key is added. Runs and plots: `~/rl-experiments/ppo-norm/` on the development machine.
  - **Regression test** in `tests/test_observation_normalizer.py`,
    `test_ppo_old_log_probs_are_those_of_collection_under_moving_statistics`, for continuous PPO on Pendulum and
    discrete PPO on CartPole, pins that the stored old log-probs are those of collection under statistics that move
    between rollouts (4 of 4 mutations caught).

- **The README as the project's front page, and the robotics ladder** (`feature/readme-restructure`; the
  maintainer's choices of 2026-11-09):
  - The project presents itself as **RL and Robot Navigation**, not "RL CartPole": README, CLAUDE.md, CONTRIBUTING.md,
    the `setup.ps1` header and `pyproject.toml`'s `description` (the package name `rl-cartpole` is unchanged).
  - The README is a 140-line front page (from 1,253): what works and what does not yet, the ten challenges with their
    solve counts, the navigation library with one frame of the localization video, the ladder, a quick start and a
    documentation map. The rest moved, checked by a scripted inventory (145 command lines before and after), to
    `docs/usage.md`, `docs/navigation.md`, `docs/results.md` and `docs/ai-assistants.md`, and the architecture notes
    into `docs/agents.md`; `docs/environment_setup_summary.md` is marked historical.
  - `scripts/check_doc_links.py` checks every relative link, cross-file anchor and file path in the Markdown (0 broken
    of 126); it runs in a test and, approved by the maintainer, in CI's `Checks` job, which also runs on docs-only
    pull requests. `tests/test_readme_front_page.py` fails when a benchmark challenge or report is missing from the
    front page. TESTING.md `CI-8`.
  - `docs/roadmap.md` opens with the **robotics ladder**: the direction from simulated control to the real robot, as a
    view over the roadmap's items. Phase 7's MuJoCo item widens to inverted pendulums, locomotion and arms; four
    proposed items are added as sketches, each naming its feasibility and the decision it needs: Gymnasium-Robotics
    arms, GPU-parallel simulation on the Jetson, Isaac Lab on cloud or x86 hardware (Isaac Sim does not run on the
    Jetson), and multi-agent navigation.

- **Localization on video** (`feature/localization-recording`; stacked on `feature/localization-comparison`):
  - `python -m rl_navigation.localization_video` writes one seeded trial as an MP4 (and PNG stills with
    `--stills`): the true robot, its scan and path, MCL's particles and estimate from a global start, and the EKF's
    estimate from the noisy start, each with its 2σ position ellipse, and a kidnapping at step 300 by default.
    `--output` is required and never overwritten; the MP4 needs the `video` extra (TESTING.md `EST-4`).
  - Frames come from the same `run_trial` trials the comparison measures (`rl_navigation.estimation.recording`,
    NumPy only): the EKF and MCL trials of one seed share their trajectory and scans, which the recorder checks.
    New NumPy painters in `rl_navigation.sim.render` (`paint_points`, `paint_path`, `paint_pose`), and the beam
    geometry moved from the navigation environment to `RangeSensor.beams` (its frames unchanged).
  - Seed 101, lidar: MCL re-localizes 16 steps (1.6 s) after the kidnapping; the EKF does not. Its reset fires
    every three or four scans and the next scan collapses it back to a few millimetres round a wrong pose, so its
    ellipse flickers between about 0.4 m and a few millimetres while it stays lost. 601 frames in about 55 s on the
    Jetson.

- **EKF against MCL: the comparison report and its command line** (`feature/localization-comparison`; PR 3b, the
  last of the roadmap item "State estimation", which is now complete):
  - **`rl_navigation.estimation.comparison`** runs the EKF, MCL and dead reckoning on the same seeded trials and
    prints a Markdown report (`python -m rl_navigation.estimation.comparison`). `--records` saves each trial as it
    finishes, so a rerun of the same command resumes, and `--from-records` merges jobs run apart. It writes no file
    without `--report`, and the package does not import it.
  - **Report** (`docs/benchmarks/localization_results.md`; TESTING.md `EST-3`): seeds 101 to 150, 600 steps, both
    sensors with their own dropout and with 30 %, MCL with the fitted per-sensor covariance scales. MCL's localized
    and recovered shares equal `EST-2`'s exactly (lidar 96 % and 96 %, 96 % and 98 %; HC-SR04 80 % and 94 %, 88 %
    and 86 %).
  - **Tracking from the noisy start.** The EKF is more accurate: lidar position RMSE 1.8 to 2.1 mm against MCL's
    7.0 mm, HC-SR04 6.8 mm against 11.8 mm with its own dropout. The exception is the HC-SR04 at 30 % dropout,
    where one of 50 EKF runs is lost (row RMSE 0.33 m, mean NEES 279) and MCL holds 13.2 mm. Over all steps, MCL's
    scaled mean NEES is 2.94 to 3.28 and its per-axis ratios 0.95 to 1.15.
  - **Global start and kidnapping.** The EKF recovers from the kidnapping in 10 to 18 % of runs, MCL in 86 to 98 %.
    MCL's median steps to localize from anywhere are 0 for the lidar (the first scan already places it within
    0.2 m and 0.2 rad, since each estimate is taken after that step's update) and 2.5 and 5.5 for the HC-SR04; to
    recover, 21 to 21.5 steps (lidar) and 39 to 55 (HC-SR04). Over all kidnapped runs, the share of post-kidnap
    steps that are confidently wrong (error over 0.5 m and NEES over 9.35; for the EKF, also no reset in the last
    20 scans) is 11.8 to 12.7 % for MCL on the lidar, 28.1 to 28.4 % on the HC-SR04, and 23.9 to 32.1 % for the
    EKF.
  - **Cost.** MCL takes 37 to 51 ms a step against the EKF's 2 to 3 ms (Jetson, one BLAS thread, two jobs at once).
  - The report's prose wraps at 120 characters, as markdownlint requires.

## 2026-11-08

### Added

- **EKF still-robot reset and MCL per-axis covariance scale** (`feature/estimation-filter-fixes`; PR 3a of the
  roadmap item "State estimation"):
  - **EKF reset.** A still robot's covariance used to collapse, so after a bump of more than about 3 cm every beam
    was gated and the EKF never recovered. `EkfLocalizer` now counts a scan with at least `min_candidates=2`
    candidate beams of which at least half are gated. After `reset_after=3` such scans in a row it raises the
    diagonal of `P` to at least `reset_std=(0.2, 0.2, 0.1)` squared; the floor is idempotent, so repeated resets
    do not compound.
  - **Reset signals.** `UpdateResult.reset` flags each reset, and `recent_resets` counts those in the last 20
    scans: 2 or more means lost. `reset_after=None` restores the old behaviour.
  - **Recovery.** In a 5 × 5 m room the lidar recovers to below 1 mm from bumps of 5 to 30 cm, 0.1 to 0.3 rad and
    0.1 + 0.1 m + 0.2 rad. The HC-SR04 recovers from position bumps up to 0.3 m and from 0.1 rad, but not from
    0.3 rad (its beams turn nonlinear and no reset fires) or the combined bump. After a 1.5 rad bump the lidar EKF
    settled on the square room's 90° alias after 2 resets, and once the resets stopped nothing signalled it, the
    same limitation as MCL's.
  - **EST-1 re-run with the reset on** (seeds 1 to 50, 4 rows): 199 of 200 runs are bit-identical to the old filter.
    One false alarm (HC-SR04, 30 % dropout, seed 40) moves that row's `mean_nees` from 3.29 to 3.28 and its
    `nees_below_upper_95` from 0.967 to 0.968.
  - **MCL covariance scale.** `MclSettings.covariance_scale` (default `(1, 1, 1)`, the maintainer's decision)
    scales the reported covariance per axis as D^½ P D^½; poses and EST-2's shares are unchanged. Fitted on
    tuning seeds 1 to 20, the values are lidar (0.130, 0.124, 0.308) and HC-SR04 (0.174, 0.180, 0.525). One
    scalar could not work: EST-2's published mean NEES of 0.57 to 0.94 would need s ≥ 0.94 / 3.72 = 0.253 and
    s ≤ 0.57 / 2.36 = 0.242 to put all four rows in the 50-run band.
  - **MCL judgement on seeds 101 to 150** (criteria fixed before the held-out seeds were read):
    - Per-axis error ratios are 0.92 to 1.06 on every row, inside the [0.5, 2.0] gate.
    - The share of steps whose 50-run ANEES lies in [2.36, 3.72] is 93.1 % and 91.3 % for the lidar and 87.1 %
      for the HC-SR04 with 30 % dropout. For the HC-SR04 with its own dropout it is **82.5 %, failing the 85 %
      gate**. The maintainer lowered that gate from 90 % after the tuning seeds gave 89.6 %, before seeds 101 to
      150 were read.
    - Mean ANEES after scaling is 2.77 to 3.11, against 0.56 to 0.91 unscaled (both from step 50; EST-2's 0.57 to
      0.94 counts every step).
  - TESTING.md `EST-1` and `EST-2`.

### Changed

- **A final checkpoint at the end of training** (`fix/final-checkpoint`; the roadmap item found in navigation PR 5):
  `Trainer.train()` saves the agent and trainer files once more at the last episode, so the newest
  `agent_episode_<n>.pt` holds the final weights instead of weights up to `save_frequency - 1` episodes older. Only
  `train.py` asks for it (`Trainer(..., save_final=True)`, a constructor argument, not a config key), and it saves
  only when this call trained at least one episode that was not just saved, so a resume whose budget is already met
  writes nothing. The benchmark, `record.py`, `robustness.py` and other trainers write nothing new: the first design
  keyed the save on a configured `checkpoint_dir`, which the review found would have made every benchmark run write
  `./checkpoints`, since nearly every committed config names one.
  An interrupted or failed run saves nothing extra (the maintainer's decision: its state can be mid-episode). The
  file format is unchanged and resuming from a final file equals an uninterrupted run (tested). Every `train.py` run
  now leaves one extra checkpoint pair unless it ended on a multiple of `save_frequency`; for the replay-buffer agents
  (DQN, DDPG, TD3, SAC) it holds the buffer and can be hundreds of MB, for example BipedalWalker SAC and TD3 (the
  maintainer accepted the disk cost). TESTING.md `CKPT-5`.

## 2026-11-07

### Added

- **Success-rate metric** (`feature/navigation-solve-metric`; PR 5a of 6 of the roadmap item "Range-sensor
  navigation environment"): an episode's success is `info["is_success"]` at its last step (the Gymnasium and SB3
  Monitor convention), unknown when that step lacks the key, and a rate is reported only when every episode in its
  window is known. `Trainer.evaluate()` reports `success_rate`, the metrics log `success_rate` over its 10
  episodes, `train()` `final_success_rate` over the last 100; the benchmark adds `eval_success_rate` and
  `final_success_rate` (over `--window`) and an "Eval Success" column; `robustness.py` adds a "Success" column and
  labels its threshold column "Reward ≥ <threshold>". `Trainer.evaluate_episodes` returns `EpisodeResult`s. The
  trainer file gains an optional `episode_successes` array: old files resume (earlier outcomes unknown), files with
  it are refused by older code, as with `curriculum`. Challenges that never set `is_success` (every one but
  navigation) give unchanged output, pinned by exact-key tests on a real `Trainer` and the benchmark
  characterization files. Code only: no result was rerun, and the navigation success figures quoted elsewhere still
  come from the scratch harness until PR 5b.

- **Navigation solve threshold, benchmark and robustness results** (`feature/navigation-solve-threshold`; PR 5b
  of 6, the last, of the roadmap item "Range-sensor navigation environment"; stacked on PR 5a): both navigation
  challenges solve at a training reward of 7.0 (`SOLVE_THRESHOLD`, the maintainer's decision; roughly 90 % training
  success, and with no goal bonus it also rewards speed), with success reported beside it and not gating. New
  reports `docs/benchmarks/navigation_results.md` and `navigation_continuous_results.md` (seeds 1 to 5, 100 greedy
  evaluation episodes): TD3 solved and held 5 of 5, eval reward 8.08 ± 0.38, eval success 96.4 %; DQN 5 and 5, 7.76
  ± 0.49, 94.4 %; discrete PPO solved 5, held 1, 6.75 ± 0.85, 88.4 %; continuous PPO solved 5, held 0, 6.66 ±
  0.43, 87.6 %; random 0, about 1 %. Every per-seed eval reward and success matched the earlier scratch harness
  exactly (for DQN, whose per-seed rewards were not kept, success per seed and the reward mean and
  range). Robustness (`ROB-2`, TD3 seeds 42, 1 and 2, 200 episodes a row): success stays at 87 to 98 % on every
  row up to sensor noise 0.4 and dropout 0.4; DQN seed 42 falls to 82 % at dropout 0.4. Two predictions written
  before the runs failed: dropout 0.2 did not cost TD3 10 points (it gained 2.3), and a domain-randomization
  curriculum (noise to [0, 0.2], dropout to [0, 0.3]) did not make TD3 more robust (85.3 % against 91.7 % at
  dropout 0.4, 3 seeds), so no curriculum config is committed. New TESTING rows `TR-36`, `BM-13` and `ROB-2`.

- **Monte Carlo localization** (`feature/state-estimation-mcl`; PR 2 of 3 of the roadmap item "State
  estimation"): `rl_navigation.estimation.MclLocalizer`, augmented MCL (Thrun, Burgard and Fox, Tables 8.2, 8.3
  and 4.4) with a cut-down beam model, has the EKF's `predict` / `update` / `pose` / `covariance` contract and adds
  what the EKF cannot do: start with no known pose and recover after the robot is carried elsewhere. It reports the
  heaviest particle cluster and its weight share (`cluster_weight`), keeps particles that would hit an obstacle in
  place, and imports only NumPy and the simulator. One deviation from Table 8.3: particles injected on the previous
  scan are left out of the recovery average, because injection otherwise sustains itself for about 100 s after a
  disturbance (an averages reset instead cut recovery from 9 to 5 of 10 seeds). The map seam gains a
  `ParticleMap` protocol; the evaluation gains an `ekf()` / `mcl()` localizer factory, a kidnapping at a chosen
  step and `summarize_localization`; EKF results are bit-identical. At the defaults (2000 particles, 16 beams,
  `model_std` 0.15; about 50 ms a step with the simulator on one Jetson core), tuned on seeds 1 to 80 and judged
  once on seeds 101 to 150, 600 steps with a kidnapping at step 300: the lidar localized globally in 96 % of layouts
  and recovered in 96 % (98 % with 30 % dropout), against the maintainer's 70 % gate; the HC-SR04 80 to 88 % and 86
  to 94 % (ungated).
  Tracking from a known start: position RMSE 7 mm (lidar) and 12 to 13 mm (HC-SR04), pooled over every step,
  against 0.80 m for dead reckoning, no lost run, mean NEES 0.57 to 0.94, so the reported covariance is
  conservative (TESTING.md `EST-2`).

- **Machine-wide run queue and a resume file for the dev team** (`chore/run-queue-and-status`): a stdlib job queue,
  `.claude/skills/experiment-runner/scripts/run_queue.py` (`submit`, `run`, `status`, `wait`, `cancel`, `prune`),
  holds every agent to 3 training runs at once on the Jetson (`RL_QUEUE_SLOTS`). Each job runs with one BLAS
  thread in its own process group, with the submitter's environment minus secret-looking names (`KEY`, `TOKEN`,
  `SECRET` and similar; `--env` passes one on purpose), and is cancelled by its stored group, never by a name
  pattern, after `pkill -f` killed its own calling shell twice. A worker holds `worker.lock` for its life and is
  started by `submit`, `wait` or `status`; records are written atomically with mode 0600, a job runs at most once
  even if its worker dies mid-launch, keeps its slot while any process of its group lives, and has its real exit
  code recorded by a wrapper. 72 tests (about 26 s) and 44 of 44 mutations killed, after three review rounds. The
  `dev-loop` skill now keeps `~/rl-experiments/STATUS.md` (items, worktrees, running agents and jobs, pending
  decisions) so "continue" or a new session resumes from one read. CLAUDE.md lists Context7 IDs for
  Stable-Baselines3, PyTorch, ONNX Runtime (Python) and ROS 2.

### Fixed

- **Navigation DQN learns the task** (`fix/navigation-dqn-huber`; the roadmap's "Before PR 5" check on the item
  "Range-sensor navigation environment"): `DQNAgent` gains an opt-in Huber TD loss (`td_loss: huber`, `huber_delta`
  default 1.0; PyTorch's `huber_loss(delta)`, which at 1.0 is SB3's smooth-L1), and `configs/navigation_dqn.yaml`
  uses it with `anneal_steps: 300000`, the learning rate decaying to 0 over the budget. Squared error stays the
  default, bit-identical (golden test). The training-doctor (2026-11-06) found two stacked causes: the squared-error
  loss let rare collisions (-10, about 200 times the step reward's std) dominate the gradient, overestimating Q (12
  to 18 where no return exceeds about 10) so the robot parked and dithered; and a fixed rate on action gaps of
  about 0.07 kept flipping the greedy policy. Double DQN, dueling and an epsilon floor of 0.02 did not help (seed
  1). Seeds 1 to 5, 300,000 steps, final weights, greedy evaluation on 100 held-out layouts: 95, 96, 89, 96 and 96 %
  at the goal (94 %; seeds 3 and 5 were not used to choose the fix), against 0 to 50 % before, PPO's 88 % and TD3's
  96 %; eval reward 7.76 ± 0.49, final 100-episode training averages 7.0 to 8.2, mean Q about 3.3, no non-finite
  update. Each change alone falls short on the same seeds: Huber with a fixed rate 0 to 18 % (mean 4 %), squared
  error with the decaying rate 14 to 86 % (mean 64 %).

## 2026-11-06

### Added

- **Wheel odometry and EKF localization** (`feature/state-estimation`; PR 1 of 3 of the roadmap item "State
  estimation"): `rl_navigation.sim.WheelOdometry` reads each wheel's travel with noise whose variance grows with
  the distance rolled (placeholder wheel base 0.2 m and k = 2.5e-4 m until the robot is calibrated, the
  maintainer's decision), and `rl_navigation.estimation.EkfLocalizer` tracks the pose from it and from HC-SR04 or
  lidar ranges on a known map, through a `RangeMap` protocol (`SensorMap` for the simulator's arena now, a grid
  later). The update is an iterated EKF (up to 3 guarded Gauss–Newton steps) in Joseph form, with a
  finite-difference Jacobian, a linearity check that drops beams across a corner (at every iterate), max-range,
  min-range and NaN readings as dropouts, and a 3σ gate. It imports only NumPy and the simulator, for the robot.
  Over 50 seeded layouts × 600 steps at the filter's defaults: position RMSE 5.7 mm (HC-SR04) and 1.8 mm (64-beam
  lidar), 6.3 and 2.0 mm with 30 % dropout, against 0.93 m for dead reckoning on the same encoders (45 of 50 runs
  whose error exceeded 0.5 m at some step). NEES (3 degrees of freedom): mean 3.2 to 3.3, median 2.4 to 2.5, and 96
  to 97 % of steps under the chi-square 97.5 % point 9.35 (97.5 % expected), with occasional spikes (the worst step
  of any run about 340 on the sonars, seed 2, and 2,700 on the lidar, seed 30, a start-up transient). In an empty
  arena the lidar filter's ANEES is 3.05, inside the 95 % band [2.19, 3.94], a loose check that catches a filter
  told the encoders are four times quieter (6.66) but not one told they are half as noisy (3.84). A navigation
  golden test shows the environment unchanged. Found and fixed before review: iterates skipped the linearity check,
  so a beam across a corner collapsed the heading variance (lidar seed 18, step 96: a corner gave dh/dθ = -17,938
  at an iterate and σθ fell to 5.8e-7 rad against a 1.2e-3 rad error; mean NEES was 238 on the lidar and 23,978 on
  the sonars with dropout). The particle filter is PR 2.

- **Learning configs for the navigation challenges** (`feature/navigation-configs`; PR 4 of 5 of the roadmap item
  "Range-sensor navigation environment"): `configs/navigation_ppo.yaml` and `configs/navigation_dqn.yaml` for
  `Navigation-v0`, `configs/navigation_continuous_ppo.yaml` and `configs/navigation_continuous_td3.yaml` for
  `NavigationContinuous-v0` (PPO at SB3's defaults, with an entropy bonus of 0.01 on the discrete id, 200,000 steps;
  DQN after `lunarlander_dqn.yaml`, 300,000 steps; TD3 after `pendulum_td3.yaml`, NumPy, updating every step, 100,000
  steps; the maintainer's decisions). Seeds 1 to 5, greedy evaluation over 100 held-out layouts, success counted from
  `info["is_success"]` by a scratch harness (the metric itself is PR 5): TD3 96 % success (93 to 100 %), greedy reward
  8.08 ± 0.38, final training average 7.4 to 8.4; continuous PPO 88 % (82 to 91 %), 6.66 ± 0.43, 5.4 to 7.0; discrete
  PPO 88 % (82 to 97 %), 6.75 ± 0.85, 6.0 to 7.4; DQN 11 % (0 to 50 %), -0.58 ± 2.61, -3.8 to -1.3; random 1 %, about
  -11. Predicted beforehand: at least 80 % success and a training average of 5.0 on 4 of 5 seeds for every learning
  agent; held for TD3 and both PPOs (5 of 5), failed for DQN (0 of 5): in greedy evaluation it mostly runs out the
  400-step limit (43 to 88 % of episodes), while 53 to 66 % of its last 100 training episodes end in a collision; the
  cause is not diagnosed. A seed took about 5 minutes for PPO, 15 for TD3 and DQN (three at a time, CPU only). No
  threshold yet (PR 5).

### Fixed

- **One `box2d-py` version everywhere** (`fix/box2d-shared-version`): a Dependabot bump had moved the `box2d` extra in
  `pyproject.toml` to `box2d-py==2.3.8` while `./setup.sh`, the install hint, README, TESTING `ENV-6` and CLAUDE.md
  still built and named 2.3.5, so `./setup.sh` built 2.3.5 and then the extras asked pip for 2.3.8. All now name
  2.3.8, which builds on the Jetson with the same tools (swig 4.5.1, about 95 s) and plays byte-identical episodes
  of LunarLander, LunarLanderContinuous and BipedalWalker to 2.3.5 (same random actions, 3 episodes each), so no
  published result changes. A test holds the extra, `setup.sh` and the hint to one pin.

## 2026-11-05

### Added

- **The BipedalWalker-v3 challenge, measured with SAC and TD3** (`feature/bipedalwalker-sac`; PR 4 of 4, which
  completes the roadmap item "SAC and BipedalWalker-v3"): challenge `bipedalwalker` (package `rl_bipedalwalker`,
  `box2d` extra, 1,600-step episodes, threshold 300) with `configs/bipedalwalker_sac.yaml` and
  `configs/bipedalwalker_td3.yaml` (`backend: torch`, 500,000 steps each, translated from rl-baselines3-zoo at
  `61956d9`; SAC without gSDE, and TD3 at half the zoo's 1,000,000 steps, the maintainer's decisions) and
  `configs/bipedalwalker_default.yaml` (random, 50,000 steps). Seeds 1 to 5 on the Jetson's GPU, three runs at a
  time (`docs/benchmarks/bipedalwalker_results.md`): SAC solved on 4 of 5 (mean 307,090 steps) and held on 1, and
  its greedy evaluation was 324.4 ± 1.9 (321 to 327, all 5 at 300 or more); TD3 solved on 2 and held on none, with
  greedy evaluation 300.1 ± 12.3 (2 of 5 at 300). SAC's greedy evaluation beat TD3's on all 5 paired seeds. A seed
  took 6,029 s for SAC and 7,458 s for TD3 with three sharing the machine. Random: -98.8. Predicted beforehand: SAC
  solving on 0 to 2 of 5 (wrong; it solved on 4) and SAC ahead of TD3 on 4 of 5 seeds (right; 5 of 5). A `train.py`
  SAC run on seed 42 (final 100-episode training average 302.4) recorded at 325.2 over 3 episodes, and its actor
  exports to C and ONNX (1,993 observations, 0 mismatches). Why the training average does not hold is parked in the
  roadmap.

- **The navigation environment and challenges** (`feature/navigation-env`; PR 3 of 5 of the roadmap item
  "Range-sensor navigation environment"): Gymnasium ids `Navigation-v0` (five actions: forward, two arcs, two spins)
  and `NavigationContinuous-v0` (linear speed 0 to 0.5 m/s, no reverse, and turn rate up to 2 rad/s, clipped), 400
  steps, on `rl_navigation.sim`. The raw environment, `rl_navigation/gym_env.py`, imports only Gymnasium and the
  simulator (a subprocess test holds it), so other projects can `gym.make` it without the trainer. The observation is
  the goal's distance, its bearing as cosine and sine, the last executed command and the range readings (HC-SR04 by
  default, or a 64-beam lidar); the reward is 10 times the progress as a fraction of the start distance, -0.01 a step
  and -10 on a collision (the maintainer's decision), so a crash never pays. A collision or the goal ends the episode.
  `reset(options={"layout": ...})` fixes a layout. The `NavigationEnv` wrapper adds action noise, frame stacking and
  domain randomization of wheel slip, sensor noise, dropout and obstacle count (checked against what the arena holds
  before any episode, also in a curriculum or robustness sweep); a NumPy renderer draws `rgb_array` frames for
  `record.py`. Challenges `navigation` and `navigation_continuous` with the random agent only and no solve threshold
  yet; `configs/navigation_default.yaml` and `configs/navigation_continuous_default.yaml` (random, 40,000 steps).
  Tests use hand-computed rewards, bearings and collisions; 19 of 19 mutations caught. Nothing is trained yet: the
  PPO, DQN and TD3 configs are PR 4.

### Changed

- **One Box2D check for every Box2D environment** (`feature/bipedalwalker-sac`): `BaseEnvWrapper._make_env`
  recognises Gymnasium's Box2D environments by their registered entry point (`uses_box2d`) and, without Box2D,
  stops with the install hint naming the environment and `./setup.sh`; LunarLander's own check is gone. The
  seeding, settings and frame-stack tests build one environment per discovered challenge
  (`challenge_env_factories` in `tests/helpers.py`), so a new challenge is covered without editing them. The
  pygame-rendering tests now run after the others (before the ONNX tests), since SDL starts a thread and a later
  fork could deadlock.
- **One domain-randomization check for every wrapper** (`feature/navigation-env`): `checked_randomization` and
  `ParameterBounds` in `rl_core.environments` check a randomization table against per-parameter bounds; Pendulum
  uses it (its tests unchanged) and the navigation wrapper does, while CartPole keeps its own. The
  `action_noise_std` and `action_noise_prob` checks moved into `BaseEnvWrapper`, with the same rules and messages.

## 2026-11-04

### Added

- **`rl_navigation.sim`, a 2D robot simulator library** (`feature/navigation-sim`; PR 2 of 5 of the roadmap item
  "Range-sensor navigation environment"): pure NumPy, importing neither Gymnasium nor `rl_core` (a subprocess test
  holds the boundary), so the later estimation, mapping and planning steps and a real robot can import it. It has
  an `Arena` of walls, circles and boxes; batched ray casting (`cast_rays`, chunked to bound memory); swept-disc
  collision; an occupancy grid; batched unicycle kinematics on the exact arc; range sensors with an HC-SR04 preset
  (2 cm to 4 m and a 15° cone from the datasheet, mounted on the robot's perimeter; noise and dropout are
  placeholders until the real sensor is calibrated) and a lidar preset; a seeded layout generator that checks a path
  exists; and a `World` that steps the robot with wheel slip. No environment, config or challenge yet. Tests use
  hand-computed distances and arcs; 38 of 38 mutations caught. One robot step with a sonar read runs at about 1,700
  a second on the Jetson's CPU.
- **SAC on the PyTorch backend, and LunarLanderContinuous SAC** (`feature/torch-sac`; PR 3 of 4 of the roadmap item
  "SAC and BipedalWalker-v3"): `TorchSACAgent` (`backend: torch`) on a new `TorchOffPolicyAgent` base, which now also
  carries what `TorchDDPGAgent` and `TorchTD3Agent` shared; each group is clipped on the device exactly when its NumPy
  Adam clips it. In float64 on the CPU it replays the NumPy golden cases to a relative 1e-9. The NumPy agents' minimum
  target Q and bootstrapped target moved into `OffPolicyAgent`. `configs/lunarlander_continuous_sac.yaml`: rl-zoo's
  settings (400×300, learning rate 7.3e-4 held constant, as the agents have no schedule) for 500,000 steps on the
  GPU. Through the benchmark, seeds 1 to 5: every seed reaches 200 at 79,587 to 244,525 steps (episodes 272 to 523)
  and holds it, final 100-episode averages 266 to 284, greedy evaluation 282 ± 5, all 5 at 200 or more. TD3's
  published run reaches 200 at 174,000 to 294,000 steps within 400,000, with greedy evaluation 182 ± 69 (2 of 5).
  1.6 to 2.3 hours a seed with two or three runs at once on the Jetson's GPU. The published LunarLanderContinuous
  report has no SAC row yet. Seed 42 was not measured.

- **Soft Actor-Critic** (`feature/sac-agent`; PR 2 of 4 of the roadmap item "SAC and BipedalWalker-v3"): `SACAgent`
  in NumPy, as Stable-Baselines3 implements it: a squashed Gaussian actor, twin critics with Polyak targets and a
  learned entropy temperature against a target entropy of minus the action size, with the numerically stable form of
  the tanh correction. Built on `OffPolicyAgent`; its own random stream for the policy noise
  (`AGENT_POLICY_NOISE_STREAM`); exports to ONNX and C (the greedy action, tanh of the mean). Gradient checks for the
  actor, both critics and the temperature, and a float64 step checked against PyTorch autograd in review (actor
  gradients to 1e-15). `configs/pendulum_sac.yaml`: rl-zoo's Pendulum settings (learning rate 1e-3, SB3's defaults
  otherwise) for 40,000 steps with 64×64 networks, as DDPG and TD3 here (the maintainer's decision; SB3's 256×256
  takes about an hour a seed in NumPy and was not measured). Through the benchmark, seeds 1 to 5: all solve -200 at
  21,800 to 23,200 steps (TD3: 32,600 to 33,400) and hold, final 100-episode averages -135.9 to -163.8, greedy
  evaluation -157 ± 20 (TD3: -157 ± 24); about 9 minutes a seed. The published Pendulum report has no SAC row yet
  (the maintainer's decision).
- **Observation normalisation for DQN, DDPG and TD3** (`feature/replay-obs-normalization`): `normalize_observations`
  is no longer refused for the replay-buffer agents. As Stable-Baselines3 does, the `ReplayBuffer` holds the agent's
  running statistics, stores the raw observations and normalises each sampled batch (observations and next
  observations) with the statistics as they are then, so no stored input goes stale. The `Trainer` adds
  `raw_observations` and `raw_next_observations` to a normalising agent's batch; a normalising buffer refuses a batch
  without them. Acting, export, the PyTorch backend and the checkpoint format are unchanged (the buffer saves raw
  observations, the agent its statistics as before), and without the setting batches and training are bit-for-bit
  as before. `SUPPORTS_OBSERVATION_NORMALIZATION` is gone. Through the benchmark, paired by seed against the
  committed configs: MountainCar DQN reached -110 on 5 of seeds 1 to 5 against 2 and held it on 1 against 2, with
  a better final 100-episode average on 4 of 5 (+13.3, +10.8, +1.5, +7.6, -5.6; mean -112.3 against -117.8); on
  held-out seeds 11 to 15 it reached -110 on 5 against 1, held it on 2 against 0 and was better on 4 of 5 (+7.0,
  +11.8, -0.2, +16.0, +4.5; mean -110.8 against -118.7); greedy evaluation -110 ± 7 against -119 across the ten.
  `configs/mountaincar_dqn.yaml` now sets it (the maintainer's decision); a MountainCar DQN checkpoint saved before
  this no longer loads with the committed config. A run takes about 10% longer. Pendulum TD3 showed no difference
  (5 of 5 hold either way, mean final -151.7 against -152.2) and its config is unchanged.

### Changed

- **Shared off-policy base for DDPG and TD3** (`feature/off-policy-base`; PR 1 of 4 of the roadmap item "SAC and
  BipedalWalker-v3"): `OffPolicyAgent` (`rl_core/agents/off_policy.py`) now holds what DDPG and TD3 share and SAC will
  need: the config keys with per-class defaults, action bounds, the replay buffer, warm-up, update scheduling, the
  critic step (one critic or twin), Polyak averaging and checkpoints. `DDPGAgent` keeps its noise, actor target and
  actor loss; `TD3Agent` still extends it. A pure refactor: DDPG and TD3 train bit-for-bit as before, NumPy and
  PyTorch, shown by new golden cases recorded on the old code (updates during the episode, save, load and continue,
  and DDPG loading a TD3 checkpoint). A DDPG checkpoint missing a network is now refused with "not a DDPG
  checkpoint" (a `ValueError`, before a `KeyError`); the checkpoint format is unchanged.
- **Environment hooks for the navigation challenge** (`feature/navigation-env-hooks`; PR 1 of 5 of the roadmap item
  "Range-sensor navigation environment"): `BaseEnvWrapper._make_env` forwards extra keywords to `gym.make`, for an
  environment with constructor options, and `reset` applies domain randomization before the inner environment's
  reset, so a parameter that reset reads (such as an obstacle count) applies to the episode it was drawn for.
  CartPole and Pendulum, the only environments that randomize, read none at reset, so their training is
  bit-for-bit unchanged (the golden tests, and the review's side-by-side run of both orders with resume).
- **Observation normalisation for the continuous Actor-Critic** (`feature/code-health-trials`):
  `configs/pendulum_actor_critic.yaml` sets `normalize_observations: true` (the maintainer's decision). Pendulum-v1,
  1,000,000 steps, through the benchmark, paired against the config without it: on seeds 1 to 5 the final
  100-episode training average was better on 5 of 5 (+18.7, +9.1, +9.0, +18.4, +23.5; mean -282.7 against -298.5),
  on held-out seeds 11 to 15 on 4 of 5 (+33.5, +28.1, +10.7, -6.1, +20.1; mean -298.9 against -316.2). No seed
  reaches -200 either way; greedy evaluation is unchanged (-170 ± 26 against -172 ± 27 on seeds 1 to 5, -153 against
  -154 on 11 to 15). A seed takes about 320 s against 272 s. An Actor-Critic checkpoint saved before this no longer
  loads with the committed config, which refuses a checkpoint saved with the other `normalize_observations`.
- **Code Health ideas measured and not adopted** (`feature/code-health-trials`; experiments, no code changed). Each
  through the benchmark, paired by seed against the committed config, with the deciding seeds fixed beforehand:
  - *Observation normalisation for Pendulum PPO*: held -200 on 2 of seeds 1 to 5 against 4, mean final -360.7
    against -186.5. Seed 5 learned and then collapsed (final -1005.6): rerun through `train.py`, bit-identical, its
    10-episode average reached -187 by episode 310 and fell to about -1000 by episode 900, with the entropy steady
    near 0.45 and a small value loss. The cause was not established. An earlier scratch variant that froze the
    statistics during each rollout collapsed on 3 of 5 (CHANGELOG.md, 2026-10-29).
  - *Continuous Actor-Critic with `n_steps: 50`* (four equal chunks to a 200-step episode, 20,000 updates over 1,000,000
    steps against 125,000; one environment, so not rl-zoo's 8 parallel ones, and the GAE horizon changes too): mean
    final -342.5 against -298.5, better on 2 of 5, seed 4 worse by 243; greedy evaluation -257 against -172.
  - *Faster to the threshold at a shorter budget* (the maintainer's rule, 2026-11-03: a shorter-budget run must hold
    as often). Pendulum PPO with gSDE and separate 64-64 tanh actor and critic (scratch code), both arms at 130,000
    steps with `anneal_steps` 130,000, on fresh seeds 21 to 25 (130,000 was chosen on seeds 1 to 5 and 11 to 15): it
    reached -200 sooner on all 5 (45,800 to 102,400 steps against 77,000 to 125,800) but held on 3 against 4, mean
    final -197.7 against -182.9, better on 1 of 5, at twice the time a seed. LunarLander DQN with `dueling: true`,
    both arms at 200,000 steps, held 200 on 4 of seeds 11 to 15 against 3 (mean final 206.7 against 187.4; seed 14
    worse by 20), and on 4 of seeds 1 to 5 against 2 (221.3 against 192.1; seed 3 worse by 16). It meets the win rule
    at that budget, but it holds less often than the committed 300,000 steps, which hold on 5 of seeds 1 to 5 and 4 of
    11 to 15 (CHANGELOG.md, 2026-10-27), and a 200,000-step dueling run took 874 to 937 s against 745 to 795 s for
    them; the config is unchanged (the maintainer's decision).
  - *Prioritised replay on LunarLander DQN*: rebuilt on develop (it combines with `double_q` and `dueling`), with
    `priority_alpha` 0.6, `priority_beta_start` 0.4 and `priority_beta_steps` 300,000, 300,000 steps, seeds 1 to 5.
    It held 200 on 1 of 5 against 5 of 5, mean final 166.6 against 235.3, worse on all 5. The baseline reproduced the
    committed config's figures (CHANGELOG.md, 2026-10-27 and 2026-10-29). With MountainCar (2026-10-27) that is two
    challenges where it did not help; it is not merged. The original branch `feature/dqn-prioritized-replay` stays
    as it was, and the rebuilt diff is kept as `~/rl-experiments/per/prioritized-replay-on-develop-6011d4b.patch` on
    the development machine.

## 2026-11-03

### Added

- **Robustness benchmark** (`feature/curriculum-robustness-benchmark`), the last of three PRs for the curriculum
  item, which is now complete: `robustness.py` plays a checkpoint greedily on the config's target and on environments
  perturbed one setting at a time (`--sweep SETTING=V1,V2,...`: a schedulable noise level, or a physics parameter
  pinned to one value), each built from the config, with paired start states. Each row says whether the value is
  inside the range the agent trained on (the config's value, or the curriculum's start to the difficulty the run
  reached, replayed from the trainer file; a config with another curriculum is refused, as a resume refuses it) and
  gives the greedy reward, length and share at the solve threshold;
  `--report` writes it as Markdown, and nothing is written without it (`rl_core.training.robustness`). The wrappers
  list their randomizable parameters in `RANDOMIZABLE_PARAMETERS` (Pendulum's `SUPPORTED_DR_PARAMS` renamed);
  `Trainer.evaluate_episodes` returns each greedy episode that `evaluate` averages; `src/benchmark.py`'s report names
  each agent that trained through a curriculum. Smoke runs only (CartPole and Pendulum PPO, 10 and 30 episodes, seed
  42): no learning claim; whether a curriculum helps is the trial under Changed below.
- **Curriculum scheduling** (`feature/curriculum-scheduler`), the second of three PRs for the curriculum item:
  `environment.curriculum` trains through easier noise and randomization first, with `linear`, `step` or
  `reward_threshold` pacing of one difficulty from 0 to 1 (`rl_core.training.curriculum.CurriculumScheduler`, built
  by `curriculum_from_config` in `train.py` and the benchmark). The `environment` section stays the target, which
  the evaluation environment plays; a curriculum without one is refused. The trainer applies the scheduled settings
  before each training episode, logs `curriculum_difficulty` and `curriculum_stage` in its 10-episode records, says
  when a stage advances and warns if a run ends below the target. The trainer file saves the curriculum; a resume
  replays the saved rewards and refuses a different curriculum. Without one, training is unchanged. CartPole now
  refuses a randomization range reaching 0, as Pendulum does (`checked_range(..., positive=True)`). Smoke runs only
  (CartPole and Pendulum PPO, 30 episodes, seed 42): no committed config has a curriculum, and whether one helps
  has not been measured.
- **Schedulable wrapper settings** (`feature/curriculum-wrapper-settings`), the first of three PRs for the curriculum
  item: each challenge wrapper lists the settings a curriculum may change between episodes in
  `SCHEDULABLE_SETTINGS` (observation noise everywhere; action noise and domain randomization on CartPole and
  Pendulum), reports them with `scheduled_settings()` and changes them with `apply_settings()`, all or nothing,
  checked as the constructor checks them, only for settings on at construction, and keeping a randomization's
  parameters and order of draws. `SchedulableEnv` is the Protocol. Seeded episodes are unchanged:
  `tests/test_env_golden.py` compares CartPole and Pendulum with noise and randomization against arrays recorded
  before the change. Pendulum now refuses a randomization parameter given twice under two names (`g` and
  `gravity`), which it used to collapse; CartPole's factories check randomization with the wrapper's rule, so an
  unsupported parameter now fails before any environment or worker process starts.

### Changed

- **A curriculum did not help CartPole PPO at the trial's target** (`feature/curriculum-trial`, an experiment; no
  code or config changed): `configs/cartpole_ppo.yaml` with `obs_noise_std: 0.05` and `domain_randomization: {length:
  [0.25, 1.0]}`, 200,000 steps through `train.py`, seeds 1 to 5, flat (the target from the first episode) against
  `curriculum: {mode: reward_threshold, stages: 4, threshold: 400, window: 20, min_episodes_per_stage: 20, start:
  {obs_noise_std: 0.0, domain_randomization: {length: [0.5, 0.5]}}}`. The deciding measure, fixed beforehand, was the
  greedy evaluation at the target (`robustness.py`'s nominal row, 20 episodes on the same start states for both arms,
  on the last checkpoint, at most 10 episodes before the end):

  | Seed | Flat | Curriculum | Curriculum at difficulty 1 from episode |
  | :---: | :---: | :---: | :---: |
  | 1 | 119 | 99 | 456 |
  | 2 | 111 | 110 | 383 |
  | 3 | 105 | 110 | 381 |
  | 4 | 115 | 102 | 431 |
  | 5 | 109 | 112 | 429 |

  Better on 2 of 5 (by 5 and 3), worse on seeds 1 and 4 (by 20 and 13): it fails the win rule. No run of either arm
  reached 475; final 100-episode training averages were 102 to 117 flat and 93 to 108 with the curriculum, which
  reached the easy settings' 400 in stage 0 and fell to about 100 once the target's noise came in. Beyond the
  training range (`--sweep length=0.125,...,2.0 --sweep obs_noise_std=0,...,0.15`) neither arm was more robust: at
  length 2 the flat arm scored 115 to 140 and the curriculum 36 to 123; at noise 0.15, 80 to 105 against 61 to 98.
  The one run that held 475 was the calibration run at seed 42 (curriculum, final average 497.7; flat 141.4), not
  part of the trial. Untried: a target the committed config can learn flat (length randomization alone, or less
  noise), where a curriculum could change how fast or how robustly it learns rather than whether.

- **Config readers moved to `rl_core.utils.config_values`** (`feature/neutral-config-readers`), from
  `rl_core.agents.config_values`: the strict integer and boolean readers are shared by the agents, the trainer, the
  environment wrappers and the challenges' environment factories, so the environments no longer import the agents
  package. `tests/test_source_conventions.py` now fails if any `environments` package, `rl_core`'s or a challenge's,
  imports `rl_core.agents`, relative imports included. No behaviour change. Code that imported the old module path
  must use the new one.

## 2026-11-02

### Added

- **ONNX export** (`feature/onnx-export`), completing the embedded-export item: `python export.py --format onnx
  --config <config> --checkpoint <checkpoint> --output policy.onnx` writes the same greedy policy as the C header as
  one ONNX model (opset 17, IR version 8): input `observation` (float32, any batch size), outputs `outputs` and
  `action`, normalisation and action head included, float32 weights, and the agent, checkpoint and observation
  settings in its metadata. It is checked in onnxruntime as the header is checked in C (same rollout, tolerance and
  near-tie rule) and written only if it passes. `onnx` and `onnxruntime` are the new optional `onnx` extra (the
  maintainer's decision), imported only by `rl_core/export/onnx_model.py`; the setup scripts and CI's test job
  install it. On this machine's checkpoints for seven runs over five challenges every model passed with no action
  mismatch; the worst error was 0.58 of the tolerance, on LunarLanderContinuous TD3 (400x300; TESTING.md `EXP-2`).
  Along the way: `export.py --format c` stays the default and writes the same header (now always with LF line
  endings); the tests every format must pass are shared (`tests/export_cases.py`), and the onnxruntime tests run
  last, because importing onnxruntime starts a thread and a fork after it may deadlock.

- **C header export** (`feature/c-header-export`), the first of two PRs for the embedded-export item (ONNX
  follows; it needs `onnx` as a new dependency): `python export.py --config <config> --checkpoint <checkpoint>
  --output policy_weights.h` writes a trained agent's greedy policy as one C99 header with the weights as exact
  float32 hexadecimal literals and `policy_outputs` and `policy_act` (an `int` action for discrete agents, an array
  for continuous ones), observation normalisation included. Every agent with a network exports (REINFORCE,
  Actor-Critic and PPO in both kinds, DQN plain and dueling, DDPG, TD3), PyTorch-backend checkpoints through the
  NumPy agent; the random agents are refused. Each agent describes its policy through a new
  `BaseAgent.inference_policy()` (`rl_core/agents/inference.py`), and dueling DQN is folded into one network whose
  outputs are its Q-values. `export.py` then plays 3 greedy episodes (`--verify-episodes`), compiles the header
  with gcc or clang and compares it with NumPy (1e-5 absolute plus 1e-5 relative; discrete near-ties counted
  apart). On this machine's existing checkpoints of 11 runs over six of the seven challenges, every export passed
  with no action mismatch (the MountainCar DQN checkpoint did not load under `configs/mountaincar_dqn.yaml`: it
  holds a 100,000-transition replay buffer where the config sets 10,000); the largest absolute error was 7.3e-5,
  on LunarLander DQN Q-values near 100 (TESTING.md `EXP-1`). The header takes the observation after
  `mask_velocity`, `frame_stack` and `frame_deltas` and names them; it does not apply them.

- **Observation normalisation and frame differences** (`feature/observation-normalization`,
  `feature/frame-deltas`): masked `frame_stack: 4` CartPole PPO solved 0 of 5 (CHANGELOG.md, 2026-11-01). The
  `training-doctor` diagnosis: the policy kept its entropy (about 0.41) and nothing went non-finite, but the value loss
  stayed at 1 to 10 all run (unmasked: about 0.0002). Velocity survives only as the change between consecutive frames,
  about 50 times smaller than the velocity itself (cart: std 0.014 against 0.73), so the network has to learn large,
  nearly cancelling weights along a direction its inputs barely vary in. The same 16 numbers re-expressed as the
  newest frame and the differences divided by CartPole's 0.02 s time step solved 5 of 5, so the stack held the
  information and lacked only its scale. Two opt-in settings came of it, neither changing a committed config:
  - `agent.config.normalize_observations: true` (REINFORCE, Actor-Critic, PPO): a running mean and variance of the
    inputs as SB3's `VecNormalize` keeps them (`rl_core/agents/observation_normalizer.py`), updated on every training
    observation and frozen in evaluation; `Trainer` passes each observation through `BaseAgent.normalize_observation`
    once, and the checkpoint holds the statistics as `obs_norm_*`. DQN, DDPG and TD3 refuse it: their replay buffers
    would hold inputs normalised by statistics that later change. Unlike the Pendulum attempt (CHANGELOG.md,
    2026-10-29), the statistics update on every observation.
  - `environment.frame_deltas: true` (needs `frame_stack` of 2 or more): the stack becomes its newest frame followed by
    the differences between consecutive frames, newest first, an invertible map of the same entries; every challenge
    takes it and checkpoints record it.

  Through the benchmark, masked `frame_stack: 4` CartPole PPO, the committed config otherwise, seeds 1 to 5, 200,000
  steps:

  | Inputs | Solved 475 | Held | Steps to 475 | Final 100-episode averages | Greedy evaluation |
  | :--- | :--- | :--- | :--- | :--- | :--- |
  | Raw stack | 0 of 5 | 0 of 5 | | 192 to 328 | 337 ± 74 |
  | `normalize_observations` | 4 of 5 | 2 of 5 | 161,582 to 192,019 | 461.5 to 486.3 | 500 ± 0 |
  | `normalize_observations` and `frame_deltas` | 5 of 5 | 5 of 5 | 62,890 to 78,077 | 500 on every seed | 500 ± 0 |

  The last row solves as fast as unmasked CartPole PPO (72k to 90k steps). Scratch runs on the same seeds: frame
  differences without normalisation solved 2 of 5 and held 1. The benchmark reproduced the scratch prototypes' outcomes;
  the normalisation run matched it episode for episode, the frame-differences run solved at different episodes
  (450, 431, 403, 403, 407 against 456, 431, 328, 620, 333) because the wrapper differences float32 frames in float32
  where the prototype used float64 (inputs differ by at most 9.3e-10). Not run: other challenges, other agents, other
  stack sizes, seeds beyond 1 to 5.

- **Observation settings in checkpoints** (`feature/checkpoint-observation-settings`): an agent built by a
  challenge's `make_agent` (as `train.py`, `record.py` and the benchmark build it) records its environment's
  `frame_stack` and `mask_velocity`, and `BaseAgent.save` stores them as `observation_setting_<name>`. `load` refuses,
  before changing anything, a checkpoint saved with other values, naming each differing key with its saved and current
  value, so `record.py` playback and `train.py --resume` under a different `environment` section stop at once. Before,
  a stack mismatch failed later with a shape error and a mask mismatch ran on the wrong inputs without one. A key a
  checkpoint lacks counts as its default, so a setting added later does not refuse today's checkpoints; `True` and `1`
  differ. Checkpoints saved before this change hold no record and load unchecked (a stack mismatch among them still
  fails late), and an agent built directly records nothing, so golden checkpoints are unchanged. The maintainer chose
  recording the settings over checking only the saved input size, which would not catch masking.

## 2026-11-01

### Added

- **Velocity masking and frame stacking** (`feature/frame-stacking`, `feature/frame-stacking-learning-run`): every
  challenge's `environment` section takes `mask_velocity` (default false), which zeroes the velocity entries as
  rl-zoo's `MaskVelocityWrapper` does, and `frame_stack: K` (default 1, off), which joins the last K observations,
  oldest first, into one vector. `BaseEnvWrapper` applies them after observation noise
  (`rl_core/environments/observation.py`); with neither key set nothing changes. Measured through the benchmark on
  CartPole PPO, `configs/cartpole_ppo.yaml` otherwise unchanged, 200,000 steps, seeds 1 to 5: unmasked solves and
  holds 475 on 5 of 5 (greedy evaluation 500 ± 0); masked solves 0 of 5 (final 100-episode averages 45 to 50,
  evaluation 42 ± 3); masked with `frame_stack: 4` solves 0 of 5 (final averages 192 to 328, evaluation 337 ± 74).
  With `total_steps` and `anneal_steps` doubled to 400,000 it still solves 0 of 5 and ends lower (final averages 161
  to 214, evaluation 233 ± 52), so the budget is not what holds it back; the cause is an open roadmap item. No
  masked config was committed.

- **Gradient clipping with plain SGD** (`feature/sgd-gradient-clip`): `max_grad_norm` used to be refused unless
  `optimizer: adam`. REINFORCE, the discrete Actor-Critic, discrete PPO and DQN now accept it with SGD too, and clip
  the global norm of the mean gradient, as Adam does (`ClippedSGD` in `rl_core/agents/optim.py`, which shares Adam's
  clip). With SGD, DQN's `max_grad_norm` replaces its element-wise `grad_clip_value`, and setting both is refused. A
  NaN `max_grad_norm`, which silently turned the clip off, is now refused with Adam too. SGD without a clip keeps its
  own step, so every committed config and golden test is unchanged; no committed config uses the new path, and no
  learning run was made.

### Changed

- **LunarLanderContinuous TD3 updates after every step** (`feature/td3-update-every`): the maintainer chose
  `training.update_every: 1` at 400,000 steps for `configs/lunarlander_continuous_td3.yaml`, as rl-zoo does
  (`train_freq: 1`), over the earlier per-episode updates (evidence: CHANGELOG.md, 2026-10-30). Republished through the
  benchmark on seeds 1 to 5 in the first `docs/benchmarks/lunarlander_continuous_results.md`: every seed reaches 200 (at
  174,000 to 294,000 steps) and holds it, with final 100-episode training averages 202 to 248 (mean 225.9), against 3
  of 5 holding before. This reproduces the 2026-10-30 run on the same seeds. Greedy evaluation is 182 ± 69 (58 to 251;
  2 of 5 at 200 or more). A seed took 53 to 54 minutes alone on the Jetson's GPU, against 28 before. Held-out seeds 11
  to 15 were not rerun (5 of 5 held, 2026-10-30), nor was seed 42 through `train.py`. The random agent ends at -214 to
  -228.

## 2026-10-31

### Fixed

- **`async_envs` read strictly** (`fix/strict-async-envs`): the CartPole and Pendulum environment factories turned a
  quoted `"false"` or `"no"` into parallel processes. `async_envs` now takes true, false or null (null still means
  synchronous, unset still asynchronous), and anything else, `0` and `1` included, is refused by both the vectorized
  and the single-environment factory with a message naming the key. The check is `async_envs_setting` in
  `rl_core.agents.config_values`, which shares its boolean test with `flag`. No committed config sets the key.

## 2026-10-30

### Added

- **True A2C for the continuous Actor-Critic, opt-in** (`feature/a2c-n-step-actor-critic`): with
  `training.update_every` equal to its `n_steps`, the trainer hands it each chunk as it is collected, so the next
  chunk is sampled by the updated policy, instead of replaying the finished episode in chunks sampled by a policy up
  to 24 updates old. The chunk maths is unchanged (GAE from the current critic, bootstrapped from the chunk's next
  state unless the episode truly terminated, so a time-limit cut bootstraps). Any other `update_every`, or `n_steps` 0,
  is refused at construction; for that the trainer now passes its value to
  `enable_mid_episode_updates(update_every)`. Without `update_every` nothing on the update path changed, the baseline
  below reproduces 2026-10-19's figures, and checkpoints keep their keys. Pendulum-v1,
  `configs/pendulum_actor_critic.yaml` plus `update_every: 8`, 1,000,000 steps, seeds 1 to 5, through the benchmark,
  paired against the committed config: no seed solves either way; mean final 100-episode average -295.0 against
  -298.5, better on 3 of 5 (+2.5, +9.0, +13.7; -7.0 and -0.8 on seeds 2 and 3); greedy evaluation -168 ± 23 against
  -172 ± 27; about 20% slower (319 s against 269 s a seed). It fails the project's win rule and the config is
  unchanged: the stale chunks were not what keeps the training average near -300.

- **Off-policy updates during the episode, opt-in** (`feature/off-policy-mid-episode-updates`): `training.update_every:
  N` makes the trainer call `agent.update` every N steps inside an episode, then once more on what is left at its end,
  as SB3 does with `train_freq`; without it the trainer updates once per episode as before, and every committed config
  and golden test is unchanged. Only DQN, DDPG and TD3 accept it (`enable_mid_episode_updates`; the random agents
  accept it and learn nothing); REINFORCE, Actor-Critic and PPO train on whole episodes and refuse it. With it, DQN,
  DDPG and TD3 count gradient steps over every transition trained on (`MidEpisodeUpdates`, carried in the checkpoint
  as `update_transitions`), so a fractional `updates_per_step` gives the same steps however the episode is cut up;
  DQN also needs `updates_per_step` and `exploration_steps`. The PyTorch backend now copies only the actor back to
  NumPy after an update and the rest before a checkpoint, which took a per-step-updating seed from 5.7 times slower
  to about 1.5 times. Metrics are averaged per update call, so with `update_every: 1` the logged losses are means of
  per-step values. LunarLanderContinuous TD3 with `update_every: 1`, 400,000 steps, against the committed config
  (which updates per episode), on the screen seeds and on held-out seeds:

  | Seeds | Held (committed → every step) | Mean final 100-episode average | Better / clearly worse (by over 20) | Reached 200 by 300,000 |
  | :--- | :--- | :--- | :--- | :--- |
  | 1 to 5 | 3 → 5 | 202.8 → 225.9 | 3 / 1 (seed 1, by 27) | 3 → 5 |
  | 11 to 15 | 4 → 5 | 214.1 → 242.8 | 4 / 1 (seed 14, by 26) | 4 → 4 |

  Both sets meet the project's win rule through more seeds holding, and neither through the paired averages, each
  having one seed clearly worse. Greedy evaluation on seeds 11 to 15 went from 87 to 269 (mean 191) to 191 to 259
  (mean 235); on seeds 1 to 5 it was 58 to 251 with the option. A seed took 54 to 78 minutes with two sharing the
  Jetson's GPU, against 36 to 47 updating per episode. The seed 1 to 5 baseline is the 2026-10-28 screen; the held-out
  baseline was run fresh and reproduces 2026-10-28's figures. The runs used a driver that patched the same chunking
  into the trainer, which matches `update_every: 1` exactly over 12,000 steps of seed 1. Adopting it in
  `configs/lunarlander_continuous_td3.yaml`, and whether 300,000 steps would then do, is the maintainer's decision
  (docs/roadmap.md, Training).

## 2026-10-29

### Added

- **Double DQN, opt-in** (`feature/double-dqn`, the third of the five Code Health pull requests): `double_q: true` in
  a DQN config lets the online network choose the next action and the target network value it,
  `y = r + (1 - terminated)·γ·Q_target(s', argmax_a' Q_online(s', a'))` (van Hasselt, Guez & Silver 2016), against
  the upward bias of a max over noisy estimates. Off by default, and a run without it is bit-for-bit unchanged
  (`DQN_GOLDEN_EXACT=1 pytest tests/test_dqn_golden.py`). `rl_core.agents.config_values.flag` reads it and rejects
  anything but true or false, so a quoted `"false"` cannot switch it on. SB3's DQN, and so rl-zoo, has no double
  option. Through the benchmark on seeds 1 to 5, against each committed config run alongside, it won on none of the
  four and no config changes:

  | Config | Held (committed → double) | Mean final 100-episode average | Seeds clearly worse |
  | :--- | :--- | :--- | :--- |
  | CartPole | 5 → 3 | 497.5 → 479.7 | 2 (by 25 and 46) |
  | Acrobot | 5 → 5 | -92.6 → -92.0 (better on 3 of 5) | 0 |
  | MountainCar | 2 → 1 | -117.8 → -120.9 | 2 (by 19 and 21) |
  | LunarLander | 5 → 4 | 235.3 → 221.9 | 1 (by 68) |

  "Clearly worse" was set beforehand at 25, 10, 10 and 20 points. On seed 1 of CartPole, Acrobot and MountainCar,
  double DQN's logged mean Q ended 0.5 to 1.6 lower, but the committed configs barely overestimate: mean Q sat within
  about 4 of the discounted return of the policy's own episodes in every case. Double DQN also ran on MountainCar on
  2026-10-23, on an older config, with the same verdict (mean -141 against -133).

- **Dueling DQN, opt-in** (`feature/dueling-dqn`, the fourth of the five Code Health pull requests): `dueling: true`
  adds a value stream beside the Q-network, which then gives the advantages, and `Q = V + A - mean_a A` (Wang et al.
  2016, mean aggregation). As in the paper the streams share only their input: the value stream is a second
  `hidden_dim`-unit ReLU layer and a one-output head on the observation, so the network keeps plain DQN's depth and
  has twice its hidden units. It combines with `double_q`. Off by default, and a plain run is bit-for-bit unchanged.
  The **checkpoint format changes** for a dueling agent (`W1_value` … `b2_value` and their targets); a checkpoint
  loads only into an agent with the same setting, and a mismatch is rejected before anything is restored (a dueling
  checkpoint used to be able to load into a plain agent with its advantages read as Q). The target sync, Polyak
  average, SGD step and checkpoint now all read one parameter list. Through the benchmark on seeds 1 to 5, against
  the committed configs (item 3's runs, reused after Acrobot seed 1 reproduced exactly):

  | Config | Held (committed → dueling) | Mean final 100-episode average | Better on | Seeds clearly worse |
  | :--- | :--- | :--- | :--- | :--- |
  | CartPole | 5 → 4 | 497.5 → 474.6 | 1 of 5 | 1 (by 118) |
  | Acrobot | 5 → 5 | -92.6 → -90.5 | 4 of 5 | 0 |
  | MountainCar | 2 → 0 | -117.8 → -125.0 | 2 of 5 | 2 (by 18 and 19) |
  | LunarLander | 5 → 5 | 235.3 → 234.8 | 4 of 5 | 1 (by 34) |

  Acrobot met the rule on seeds 1 to 5 but not on held-out seeds 11 to 15, both arms run fresh (5 of 5 hold in each;
  mean -92.1 → -91.5, better on 3 of 5: +1.3, -5.2, +0.4, -4.5, +11.3), so no config changes. Not part of the rule: on
  LunarLander dueling reached 200 sooner on all five seeds (100,000 to 148,000 steps against 152,000 to 228,000). A
  dueling run takes about 1.6 times as long (1.9 on CartPole). With twice the hidden units, any gain could come from
  capacity; the paper's comparison, dueling with double against double alone, was not run.

### Changed

- **Pendulum PPO and CartPole DQN experiments, nothing adopted** (`feature/ppo-dqn-experiments`, the last of the five
  Code Health pull requests; no code or config change). Each idea ran through the benchmark on seeds 1 to 5 against
  the committed config, with its other settings as committed. The PPO ideas ran as scratch subclasses of
  `ContinuousPPOAgent`. Each first passed a finite-difference gradient check and a direction check, and a control
  with every option off reproduced the agent to 1e-12. The code and results are in `~/rl-experiments/item5/` on the
  development machine, outside the repository.

  | Pendulum PPO | Held | Mean final 100-episode average | Better on | Seeds clearly worse (by > 25) |
  | :--- | :--- | :--- | :--- | :--- |
  | Committed: one shared 128-unit ReLU layer | 4 of 5 | -186.5 | | |
  | Separate actor and critic, two 64-unit tanh layers each (SB3's default) | 4 of 5 | -183.3 | 3 of 5 | 0 |
  | gSDE on the shared layer | 4 of 5 | -186.8 | 3 of 5 | 1 (by 31) |
  | gSDE with separate tanh networks (rl-zoo's recipe) | 5 of 5 | -180.1 | 3 of 5 | 0 |
  | Observation normalisation | 0 of 5 | -544.8 | 0 of 5 | 5 |

  - gSDE follows SB3: a full standard-deviation matrix, the latent detached, and noise redrawn every 4 actions and at
    each rollout. Its initial log standard deviation was calibrated per seed so that the initial action spread on
    reset states matches the committed 0.61.
  - rl-zoo's recipe passed on seeds 1 to 5 (one more seed held) and failed on held-out seeds 11 to 15. There it held
    on 3 against 4, the mean final average fell from -186.7 to -191.4, and seed 12 ended 64 lower. It reached -200
    sooner on 9 of the 10 seeds (46,400 to 127,200 steps against 72,400 to 193,000).
  - Observation normalisation collapsed on three seeds, which never solved; its statistics were frozen while a
    rollout was collected and updated after its epochs. The cause was not diagnosed. rl-zoo does not normalise
    Pendulum.

  | CartPole DQN `max_updates_per_call` | Held | Mean final 100-episode average | Seeds clearly worse (by > 25) | Steps to solve |
  | :--- | :--- | :--- | :--- | :--- |
  | 64, committed (0.13 gradient steps per transition in a 500-step episode) | 5 of 5 | 497.5 | | 144,000–183,000 |
  | 128 | 2 of 5 | 420.3 | 3 | sooner on all 5 |
  | 256 (rl-zoo's 0.5 per transition) | 3 of 5 | 462.6 | 2 | sooner on 3 (87,000–103,000), later on 1 |

  The committed runs end at 500, 500, 494, 497 and 496, so no CartPole change could pass the win rule, and these ran
  as information. A higher cap also syncs the target network more often per episode; that effect was not separated
  out.

### Fixed

- **Discrete Actor-Critic "overfit collapse" was the test's** (`fix/actor-critic-overfit-collapse`, the second of
  the five Code Health pull requests): `test_policy_gradient_maths.py` replayed one fixed batch of alternating
  actions 1,000 times, and the discrete Actor-Critic could fit it and then flip to another action. The batch keeps
  an action the policy has stopped choosing, with an advantage of about -0.5, so its -A·log π term has no lower
  bound. Through the shared ReLU trunk the policy head and hidden layer grew each other until the SGD critic
  diverged and the next step killed every hidden unit: on all 30 seeds tried, including the 25 that looked fitted.
  Dropping actions below probability 1e-3 from the batch, as sampling would, removed every collapse. No agent code
  changed. The test is now `test_on_policy_updates_in_one_state_learn_the_rewarded_action`: each update samples its
  batch from the agent's own policy, and REINFORCE, Actor-Critic and PPO must all end above 0.9 for the rewarded
  action, with the critics within 0.05 of the true return. Over seeds 0 to 29 every agent ends at 0.98 or above and
  both critics within 0.013. The `test-crafter`, `training-doctor` and `algorithm-crafter` skills now keep fixed
  batches for value and Q losses. Allowing `max_grad_norm` with SGD is recorded as a Code Health idea.
- **Continuous Actor-Critic and PPO read `bounded_mean` and `normalize_advantages` strictly**
  (`fix/actor-critic-strict-flags`): both were read with `bool(config.get(...))`, so a quoted `"false"` in a YAML
  file switched them on. They now go through `rl_core.agents.config_values.flag`, as `double_q` and `dueling` do,
  and anything but true or false is rejected. A config with real booleans, as every committed one has, runs
  unchanged.

## 2026-10-28

### Added

- **LunarLanderContinuous TD3 on the GPU** (`feature/lunarlander-td3`, the last pull request of the LunarLander roadmap
  item, which is now complete): `configs/lunarlander_continuous_td3.yaml` takes rl-zoo's LunarLanderContinuous-v3 TD3
  entry (400×300 networks, learning rate 1e-3, gamma 0.98, Gaussian noise 0.1, 200,000-transition buffer, 10,000
  warm-up actions; SB3's TD3 defaults for the rest) with `backend: torch`, and `td3` is registered for the
  `lunarlander_continuous` challenge. It needs PyTorch and Box2D (`.venv-gpu`); CI checks its settings from the YAML.
  The budget is 400,000 steps (rl-zoo: 300,000), the maintainer's choice from a screen of seeds 1 to 5 at 500,000
  steps, which reached 200 on 3 of 5 by 300,000 and on 4 of 5 by 400,000, held on 3 of 5 at each (one seed peaked at
  199.6). On held-out seeds 11 to 15 at 400,000 it reached 200 on 5 of 5 at 162,000 to 330,000 steps and held it on 4 of
  5 (final 100-episode training averages 177 to 241); greedy evaluation varied from 87 to 269 across seeds. A seed took
  46 to 47 minutes with two sharing the Jetson's GPU, 28 alone. Seed 42 through `train.py` (TR-20) reaches 200 at
  about episode 510 and ends at about 272, greedy evaluation 262 ± 16; its recording (VID-10) scores 249 ± 17. The
  random agent ends at -214 to -228. The trainer updates once per episode where SB3 updates every step; whether that
  is why rl-zoo's 300,000 steps were not enough is a new roadmap item (Training).

### Changed

- **matplotlib only when plotting** (`fix/benchmark-lazy-matplotlib`, the first of the five Code Health pull requests
  picked 2026-10-28): `train.py` and `src/benchmark.py` import `rl_core.utils.visualization` inside the code that
  plots instead of at module level, so a run without `--plot` (or with `--no-plot`), and every `record.py` run, no
  longer loads matplotlib and pyplot. Importing `record` takes 0.33 s instead of 1.10 s on the Jetson.
  `tests/test_import_footprint.py` now fails if `train`, `record` or `benchmark` loads matplotlib on import. The Code
  Health idea "larger networks on a GPU" is dropped from the roadmap: it pointed at the PyTorch backend, which has
  shipped (CHANGELOG.md, 2026-10-25).

## 2026-10-27

### Added

- **LunarLander DQN** (`feature/lunarlander-dqn`, the second pull request of the LunarLander roadmap item):
  `configs/lunarlander_dqn.yaml` translates rl-zoo's LunarLander-v3 DQN (the same entry as Acrobot's) with one hidden
  layer of 256 and a squared-error loss (SB3 uses Huber): one gradient step per transition, target sync every 250
  gradient steps, epsilon to rl-zoo's 0.1 over 12,000 actions, 300,000 steps (rl-zoo: 100,000, judged by a greedy
  evaluation), and the trainer's episode cut set to the 1,000-step limit (its default is 500). Measured through the
  benchmark's runner, single-threaded: on seeds 1 to 5 the 0.1 floor reached 200 on 5 of 5 at 152,000 to 228,000
  steps and held it on 5 of 5 (final 100-episode training averages 214 to 251, greedy evaluation 224 on average),
  against 0.02 holding on 3 of 5 (181 to 260); on held-out seeds 11 to 15 it reached 200 on 5 of 5 at 166,000 to
  297,000 steps and held it on 4 of 5 (198 to 231), greedy evaluation 238 ± 25. Seed 42 through `train.py` reaches 200
  at about episode 450 and ends at 236.9. The random agent ends at -178 to -194.

- **LunarLander-v3 challenges, discrete and continuous** (`feature/lunarlander-challenge`, the first pull request of
  the LunarLander roadmap item): `rl_lunarlander` with `LunarLanderEnv` (observation noise only) and two challenges,
  `lunarlander` (`LunarLander-v3`, four engine actions) and `lunarlander_continuous` (`LunarLanderContinuous-v3`, two
  throttles in [-1, 1]), threshold 200 (Gymnasium's), random agents only, with `configs/lunarlander_default.yaml` and
  `configs/lunarlander_continuous_default.yaml` (50,000 steps). Box2D is a new optional `box2d` extra naming
  `box2d-py==2.3.5` and `pygame-ce`: Gymnasium 1.4's own extra pins `box2d==2.3.10`, which has no build for the
  Jetson, so `./setup.sh` builds `box2d-py` from source with `swig` first, in both profiles (about 90 seconds). CI
  does not install it; the tests that build a Box2D environment skip without it (`env_marks` in `tests/helpers.py`,
  from Gymnasium's entry point), and without it building a LunarLander environment fails at once naming `./setup.sh`.
  Acrobot, MountainCar and LunarLander now build their wrappers through one `rl_core.environments.env_from_config`.
  Measured on seeds 1 to 5 through the benchmark: the random agent's final 100-episode training averages are -178 to
  -194 (discrete) and -214 to -228 (continuous), greedy evaluation -233 ± 31 and -230 ± 26.

- **MountainCarContinuous TD3 at rl-zoo's 400×300 on the GPU** (`feature/mountaincar-continuous-td3`, the last pull
  request of the TD3 roadmap item, which is now complete): `configs/mountaincar_continuous_td3.yaml` takes rl-zoo's
  TD3 entry (400×300 networks, OU noise sigma 0.5, learning rate 1e-3, batch 256, 300,000 steps; SB3's TD3 defaults
  for the rest) with `backend: torch`, and `td3` is registered for the `mountaincar_continuous` challenge. The config
  needs PyTorch (`.venv-gpu`): CI and `.venv` never build it, and the tests that would are skipped without PyTorch
  (`needs_torch` in `tests/helpers.py`, chosen from each config's `backend`), while its settings are still checked
  from the YAML. The benchmark now checks that every selected agent's config can be built before any agent trains
  (`BenchmarkChallenge.check_agent_buildable`): without it, `src/benchmark.py --challenge mountaincar_continuous`
  outside `.venv-gpu` would have trained DDPG for hours, then failed on TD3 and saved nothing. Now it fails at once
  with the PyTorch install hint; `--agents random ddpg` runs the others. Measured 2026-10-26
  through the benchmark on seeds 1 to 5 on the Jetson's GPU: 5 of 5 reach 90 at 36,800 to 70,500 steps (episodes 125
  to 163) and hold it, final 100-episode training averages 92.3 to 93.9, greedy evaluation 93.8 ± 0.2 across seed
  means, against DDPG's 93.4 ± 0.2 at 64×64 (CHANGELOG.md, 2026-10-23). A seed took about 20
  minutes alone and 35 with two benchmark processes running at once. Seed 42 through `train.py` (TR-18): 90 at about
  episode 150, held with a last-100 average of 92.3, greedy evaluation 93.9; its recording (VID-9) scores 93.9 ± 0.1.

## 2026-10-26

### Added

- **TD3 on the PyTorch backend** (`feature/torch-td3-agent`, the third pull request of the TD3 roadmap item):
  `backend: torch` in a TD3 config builds `TorchTD3Agent(TorchDDPGAgent, TD3Agent)`, which runs TD3's gradient steps
  in PyTorch, on the GPU as two CUDA graphs: a critic-only step and a full step that also trains the actor and moves
  the three targets, chosen by TD3Agent's `_is_actor_step`. The target-policy noise is drawn from TD3Agent's own
  generator with each batch, so float64 on the CPU or GPU matches the NumPy `TD3Agent` to rounding (metrics in the
  same order, checkpoints, greedy actions; delays of 2, 3 and 100, with and without clipping;
  `tests/test_torch_ddpg_agent.py`). Checkpoints are TD3Agent's format. `TorchDDPGAgent`'s step is now built from
  `_critic_update`, `_actor_update` and `_move_targets`, which TD3's step reuses.
  - **Measured on the Jetson** (2026-10-26, MountainCarContinuous shapes, 400×300, batch 256, float32 with CUDA
    graphs, `scripts/pytorch_timing/gpu_memory.py`): both TD3 graphs hold 56 MiB on the device (104 MiB reserved)
    against DDPG's 38 MiB, of 7.3 GiB; an update of 999 steps, acting included, takes 3.3 s against DDPG's 2.8 s
    (`docs/pytorch_jetson_timing.md`). No learning run on MountainCarContinuous
    yet: that config is the next pull request.

### Changed

- **The PyTorch backend reads its layout from the NumPy agent** (`feature/torch-backend-hooks`, the second pull
  request of the TD3 roadmap item; no change to any number): `TorchDDPGAgent` no longer names DDPG's two trained
  networks, its target pairs, its step inputs or its metrics. It takes them from `_networks`, the new
  `_optimizers_by_net` and `_target_names`, and from overridable `_input_shapes`, `_sample_inputs`, `STEP_METRICS`
  and `_reduce_metrics`; CUDA graphs are captured per step kind (`_step_kind`), lazily. So a `TorchTD3Agent` only
  supplies its device step. TD3's delay rule and metric means each have one home (`_is_actor_step`, `_step_means`),
  and its checkpoints derive their `<net>_adam_*` keys from `_optimizers_by_net`: a TD3 file lists
  `critic_2_adam_*` earlier, with the same keys and values. The alternative, moving the NumPy maths out of the agents,
  was rejected in review, since it left all of those names hard-coded.
  - **Unchanged numbers:** `tests/test_ddpg_td3_golden.py` pins seeded DDPG (Gaussian, OU, clipped) and TD3 training
    to arrays recorded from `develop` (bit for bit on the recording machine, 1e-12 relative elsewhere). Full runs of
    `pendulum_ddpg.yaml` and `pendulum_td3.yaml` (seed 42, 40,000 steps) on the branch and on `develop` wrote
    identical checkpoints at episodes 50, 100, 150 and 200.

## 2026-10-25

### Changed

- **Benchmark solve numbers apart from plotting** (`feature/benchmark-hygiene`, the second and third Warnings of the
  2026-10-22 health dashboard): the rolling average behind the solve episode, `final_rolling_avg` and the plotted
  curves is now the public `rl_core.utils.smoothing.rolling_average` (the same per-episode mean as before, so no
  number moves; it raises for a window below 1 instead of returning NaN). `rl_core.utils` no longer re-exports
  `plot_training_metrics` and `plot_benchmark_comparison` (import them from `rl_core.utils.visualization`), so
  importing the trainer or the challenges no longer loads matplotlib; `tests/test_import_footprint.py` checks it in
  a fresh process. `run_benchmark(challenge_name, *, settings, config_dir, report_path, save_plot)` and
  `BenchmarkRunner.run(settings, *, report_path, save_plot)` take a `BenchmarkSettings` (agents, seeds, budget,
  window, evaluation episodes, output folder; its defaults are the CLI's, which now reads them from it) instead of
  up to 11 keyword arguments, so an older keyword call fails with a TypeError. The benchmark now rejects
  `--window` or `--eval-episodes` below 1 before training (`--window 0` used to train every run, then write NaN to
  the metrics JSON). The Markdown report is built from five named parts. Console output, metrics JSON and reports
  are unchanged: the recorded characterization files pass untouched, and a review compared the old and new report
  code on 288 generated cases byte for byte. No learning run: no agent, trainer or config changed.

- **MountainCar DQN keeps a 100,000-transition replay buffer** (`feature/mountaincar-hold`), up from rl-zoo's 10,000.
  - **Diagnosis:** the update showed no sign of a fault: the loss stayed finite and small, and the mean Q settled near
    -30, which fits episodes of about 110 steps. A failed episode is stored as cut by the time limit, not as ended.
    The agent reaches the flag reliably. On seed 4, the greedy policy evaluated -100 to -107 between episodes 550 and
    700, then sat near -122 to -131 with a spread of about 20 from episode 850. That is consistent with a good policy
    being forgotten once 10,000 transitions hold only the last ~85 episodes. The learning rate, still 45% of its start
    at episode 700, is a competing explanation that was not tested.
  - **Seeds 1 to 10** (100,000 against 10,000), the size chosen on seeds 1 to 5 and checked on 6 to 10:
    - Final 100-episode training averages: -107 to -132 (mean -120.5) against -121 to -146 (mean -131.2), better on
      all 10 seeds. The gain was +15 on seeds 1 to 5 and +6 on seeds 6 to 10.
    - Greedy evaluation: -120 ± 13 against -127 ± 12. It was better on seeds 1 to 5, but on seeds 6 to 10 it was no
      better on average (-122.6 against -121.9).
    - Seeds 3 and 5 end at or above -110, both crossing it only in their last 5,000 to 14,000 steps, while the
      learning rate is near zero. Seed 6 reaches -110 at 146k steps and drifts back. With 10,000, only seed 4
      reached it and none ended above it.
  - **Other sizes, seeds 1 to 5 (final training averages):** 30,000, 50,000 and 200,000 each beat 10,000, with means of
    -125.6, -125.6 and -127.3. 100,000 scored highest on these same seeds (-117.8), but the differences among the
    larger sizes are within the seed spread. 100,000 with a 300,000-step budget and decay, which changes two things at
    once, scored -124.6.
  - **Still open:** MountainCar still does not reliably hold -110; the roadmap item stays open with the diagnosis.

- **Trainer tests through a seam** (`feature/trainer-test-seam`, the fourth Warning of the 2026-10-22 health
  dashboard; tests only, no behaviour change): `tests/test_trainer.py` no longer calls private `Trainer` methods. Its
  episode, checkpoint and progress-line tests go through `train()` and `evaluate()` and the files and log lines they
  produce, with recording agents in place of patched methods; the five metrics-dispatch tests go through the new
  `tests/trainer_internals.py`. The file left `PRIVATE_ACCESS_EXEMPT`, so the convention test now enforces it.
  `trainer.py` keeps the same coverage (255 statements, the same 3 uncovered). The fake-package prefix is one constant,
  `tests.helpers.FAKE_PACKAGE_PREFIX`, used by `conftest.py`. A new agent is listed in one table fewer: the script
  test reads the supported agents from `EXPECTED_AGENTS` in `test_challenge_selection.py`, and the Pendulum test no
  longer repeats that check.

### Added

- **TD3 agent** (`feature/td3-agent`, the first pull request of the TD3 roadmap item): `TD3Agent`, a `DDPGAgent`
  subclass, as Stable-Baselines3 implements TD3: twin critics with the smaller target, target-policy smoothing
  (noise 0.2 clipped to 0.5 in the scaled action space, from its own seed stream, `AGENT_TARGET_NOISE_STREAM` 14) and
  actor and target updates on every second gradient step, counted as SB3 counts them and checkpointed. For a seed,
  its actor and first critic start as DDPG's and exploration and replay draw as DDPG's. `configs/pendulum_td3.yaml`
  is rl-zoo's TD3 Pendulum settings with `pendulum_ddpg.yaml`'s two departures (64×64, 40,000 steps).
  - **Learning:** on seeds 1 to 5, every run solves -200 at 32,600 to 33,400 steps and holds it (final averages -143
    to -165, greedy evaluation -157 ± 24), against DDPG's 31,200 steps and -158 ± 25 on the same seeds: TD3's actor
    updates half as often and solves about 1,700 steps later (1,400 to 2,200 by seed). 163 s per run on average
    against DDPG's 144 s. A DDPG agent loads a TD3 checkpoint as actor and first critic only; the reverse is
    refused.
  - **Episode-end hook:** `BaseAgent.end_episode()`, called by the Trainer after every training episode's `update`
    and before any checkpoint save. DDPG's noise reset moved there from `update`; seeded DDPG training is
    byte-identical before and after (Gaussian and OU noise, 62 checkpoint arrays each), so its published results
    stand.
  - Behaviour-preserving DDPG refactors for TD3: `_build_networks(weights_rng)`, `_target_pairs()` and a `params`
    argument to `_critic_loss_and_grads`.

- **Optional PyTorch backend for DDPG** (`feature/torch-ddpg-backend`), completing the roadmap item:
  `backend: torch` in a DDPG config's `agent.config` builds `TorchDDPGAgent`, which runs DDPG's gradient steps in
  PyTorch, on the GPU as a CUDA graph, and keeps acting, exploration and the replay buffer in NumPy. NumPy stays the
  default; no committed config changes.
  - **How a backend is chosen:** `BaseAgent.class_for_config(config)`, which `BenchmarkChallenge.make_agent` now
    builds through; each agent class names its other backends in `BACKENDS`, imported only when chosen, so nothing
    else needs PyTorch. `backend: torch` on an agent without a PyTorch version is an error. `DDPGAgent.update` now
    hands its gradient steps to `_train_steps`, the one method the PyTorch backend overrides.
  - **Same training, same checkpoints:** in float64 the backend trains as DDPGAgent does to rounding, on the CPU and
    on CUDA, and its checkpoints are DDPGAgent's format in both directions (`tests/test_torch_ddpg_agent.py`, run
    on the board: CI never installs PyTorch).
  - **Speed through the agent** (25W mode, 200 gradient steps per update as in a Pendulum episode): 0.86 ms per
    step at 64×64 and 2.80 ms at 400×300 on the GPU, against NumPy's 5.43 and 36.6 ms (`docs/pytorch_jetson_timing.md`,
    "Through the Agent"). End to end, `configs/pendulum_ddpg.yaml` runs took 34 s on the GPU against 144 s in
    NumPy (seeds 1 to 5) and, with 400×300 networks, 98 s against 1,074 s (seeds 1 to 3). Every run on both
    backends solved -200 and held it, with the same solve steps to within one episode.
  - **No committed config switches backend:** committed configs must run in `.venv` and CI, which have no PyTorch.
    A GPU run adds `backend: torch` to a copy. `./setup.sh --profile gpu` builds the PyTorch environment
    (`.venv-gpu`); the default `cpu` profile builds `.venv` as before.
  - **Rules and setup:** the `[torch]` extra; the pure-NumPy rule in CLAUDE.md, CONTRIBUTING.md and
    `.brooks-lint.yaml` now allows PyTorch only in `rl_core/agents/torch_*.py`, which only `class_for_config` loads
    (`tests/test_source_conventions.py`). The timing test's `torch_ddpg.py`, `time_torch.py` and
    `test_ddpg_torch_reference.py`, described in the entry below, are replaced by the agent, `time_ddpg.py` and
    `test_torch_ddpg_agent.py`.

- **PyTorch timing test on the Jetson** (`feature/pytorch-timing-test`), a measurement only: nothing in the
  framework uses PyTorch. Results, install steps and the recommendation are in `docs/pytorch_jetson_timing.md`; the
  scripts are in `scripts/pytorch_timing/`, the PyTorch step in its `torch_ddpg.py`.
  - **Setup:** PyTorch's own `torch 2.14.1+cu132` aarch64 wheel drives the Orin's GPU on JetPack 7.2.1 (its `sm_80`
    kernels run on compute capability 8.7). No NVIDIA-specific build is needed, and it installs into a separate
    5.2 GiB virtual environment.
  - **Measurement:** one DDPG gradient step (Pendulum shapes, batch 256), median of 300 steps, 25W power mode.
  - **Results:**
    - NumPy float64: 5.46 ms at 64×64 and 44.7 ms at 400×300.
    - PyTorch CPU float32: 11.3 and 22.2 ms.
    - PyTorch GPU float32 without CUDA graphs: about 22 ms at both sizes, apparently limited by kernel launches.
    - The same step replayed as a CUDA graph: 0.84 and 2.50 ms, 6.5 and 18 times faster than NumPy (float32
      against NumPy's float64; NumPy float32 was not timed).
    - One greedy action costs about 1.1 ms on the GPU against 0.04 ms in NumPy.
  - **Same computation:** `tests/test_ddpg_torch_reference.py` (skipped without PyTorch) runs one NumPy `update`
    and one PyTorch step on the same batch in float64 on the CPU; all four networks agree to a relative 1e-10,
    Adam and Polyak included. Float32, the GPU and CUDA-graph replay are not covered.
  - **Next:** the recommendation is an optional backend for the off-policy agents, DDPG first. It awaits the
    maintainer's decision in `docs/roadmap.md`.

## 2026-10-23

### Changed

- **Learning-rate decay for DQN** (`feature/dqn-lr-decay`): `DQNAgent` takes an optional `anneal_steps`, as PPO
  does: each update's step size is `learning_rate` times `max(0, 1 - steps_trained / anneal_steps)`, counting the
  transitions given to `update` before it (warm-up included). Only the step is scaled, so Adam's moments see the full
  gradient; SGD scales after its element clip. `anneal_fraction` is logged when it is set, and the counter is
  checkpointed (`steps_trained`; an older checkpoint resumes the decay from the full rate). Unset, nothing changes: 30
  episodes of the committed CartPole and Acrobot DQN configs (seed 42) give identical weights and logs.
  `configs/mountaincar_dqn.yaml` now decays its rate over a 200,000-step budget (was a fixed rate over 120,000). Seeds
  1 to 5: final 100-episode training averages -121 to -146 (mean -133) against -135 to -146 (mean -143) for a fixed
  rate over the same 200,000 steps, greedy evaluation -132 ± 11 against -148, and seed 4 reaches -110 at about 103k
  steps before drifting back; over 120,000 steps the decay was mixed (3 of 5 seeds better). MountainCar still does not
  solve under the 100-episode rule. Also probed on the decaying config, seeds 1 to 5, and no better: n-step returns
  (n 3: final averages mean -141; n 5: mean -153, two seeds collapsing late) and Double DQN targets (mean -141). For
  comparison, rl-baselines3-zoo publishes -100.8 for its DQN, an evaluation of the trained agent over about 1,400
  episodes rather than a training average; our greedy evaluation is -132 ± 11.

### Added

- **MountainCarContinuous-v0 challenge with Ornstein-Uhlenbeck exploration** (`feature/mountaincar-continuous-ou`),
  the third rung of the Phase 7 challenge ladder: `MountainCarContinuousChallenge` in `src/rl_mountaincar/` (key
  `mountaincar_continuous`, threshold 90, Gymnasium's `reward_threshold`; 999-step limit) shares `MountainCarEnv`,
  with `random` and `ddpg`. DDPG takes `noise_type: ornstein_uhlenbeck` (`rl_core/agents/exploration_noise.py`,
  SB3's discretisation with `ou_theta` 0.15 and `ou_dt` 0.01 by default, reset at the end of every episode); the
  Gaussian default draws exactly as before and checkpoints gain no keys. `with_box_action_bounds` in
  `rl_core.challenges` now passes the Box action bounds for Pendulum and MountainCarContinuous. Measured through the
  benchmark on seeds 1 to 5 with `configs/mountaincar_continuous_ddpg.yaml` (rl-zoo's DDPG settings with OU sigma
  0.5, 64×64 networks instead of 400×300, 300,000 steps): 5 of 5 reach 90 at 25,000 to 69,000 steps (episodes 112 to
  252) and hold it, final 100-episode training averages 91.0 to 93.2, greedy evaluation 93.4 ± 0.2 across seed means
  against rl-zoo's 93.5. The same config with Gaussian noise of std 0.5 solved 0 of 5: four seeds learned to stand
  still (final averages about -23, evaluation about 0) and one reached the flag in greedy evaluation (92.3) with a
  final training average of 48.8. The random agent scores about -33.

- **MountainCar-v0 challenge** (`feature/mountaincar-challenge`), the second rung of the Phase 7 challenge ladder and
  the first built on the shared challenge base class: `src/rl_mountaincar/` (`MountainCarEnv`, observation noise only;
  `MountainCarChallenge`, key `mountaincar`, threshold -110, Gymnasium's `reward_threshold`) with `random` and `dqn`.
  It does not solve. Measured through the benchmark on seeds 1 to 5 with `configs/mountaincar_dqn.yaml`: DQN learns
  to reach the flag but no seed reaches -110 (final 100-episode training averages -130 to -146; greedy evaluation
  -157 ± 15); the random agent scores -200. About 3 minutes per seed. The config starts from rl-baselines3-zoo's
  MountainCar-v0 DQN with two changes: rl-zoo counts its target interval in environment steps, so its 600 is 300
  gradient steps here (left at 600 gradient steps, seeds 1 to 5 ended at -157 to -165, at 300 at -141 to -148), and
  the exploration floor is 0.02 instead of 0.07 (best 100-episode windows -112 to -130 against -127 to -135 over
  300,000 steps). Ruled out on seeds 1 to 3 with scratch probes: scaled inputs, a learning rate of 0.001, updates
  every 16 steps mid-episode, a Huber loss, two hidden layers of 256 (worse: four of six runs never found the flag)
  and 300,000 steps (no seed solved; runs peak and then drift). PPO is not offered: with rl-zoo's settings and no
  reward normalisation it never reached the flag in 1,000,000 steps on any of seeds 1 to 5. The per-file seeding and
  noise tests of Acrobot and MountainCar moved into the shared `tests/test_env_seeding.py`, which now covers all four
  wrappers; the "unknown environment" tests use `Taxi-v3`.

## 2026-10-22

### Changed

- **One agent table and one settings check per challenge** (`feature/challenge-base-agents`, the first of three
  pull requests from the 2026-10-22 health dashboard, 94/100): `BenchmarkChallenge` now owns `AGENT_CLASSES` (a
  class variable; the base's is empty and read-only) with default `supported_agents` and `make_agent`, and a
  challenge overrides only `agent_config(agent_config, env)` to add what its environment implies (Pendulum's
  torque bounds). Each package's `make_env_from_config` reads an `ENV_DEFAULTS` dict through the new
  `rl_core.utils.config.read_env_settings`, replacing three copies of the config-reading code and Acrobot's list
  of the other challenges' settings. CartPole and Pendulum now reject a setting they do not support, or a
  misspelt one, when it is given a value (`action_noise_std: 0.1` on CartPole used to be ignored); left at null,
  0 or empty it is still accepted. No committed config carries such a setting. 30 episodes of the committed
  CartPole, Pendulum and Acrobot DQN and PPO configs and Pendulum DDPG (seed 42) give bit-identical checkpoints
  and logged metrics before and after.

### Added

- **Acrobot-v1 challenge** (`feature/acrobot-challenge`), the first rung of the Phase 7 challenge ladder:
  `src/rl_acrobot/` (`AcrobotEnv` on `BaseEnvWrapper` with observation noise only; a config that sets action noise
  or domain randomization is rejected) with `AcrobotChallenge` (key `acrobot`, solve threshold -100, Gymnasium's
  `reward_threshold`), found by `discover_challenges` with no edit to `rl_core` or the scripts. Configs
  `acrobot_default.yaml`, `acrobot_dqn.yaml` and `acrobot_ppo.yaml` start from rl-baselines3-zoo's Acrobot-v1
  settings (DQN with one hidden layer of 256 instead of two and an exploration floor of 0.02 instead of 0.1; PPO
  on one environment, without normalisation, for 500,000 steps instead of 1M). Measured on seeds 1 to 5 through the
  benchmark: PPO solves 5 of 5 (72k to 278k steps) and holds 5 of 5 (final averages -83 to -99), evaluation
  -86 ± 9; DQN solves 5 of 5 (25k to 32k steps) and holds 5 of 5 (final averages -90 to -96), evaluation -85 ± 6;
  random scores -500. With rl-zoo's floor of 0.1 DQN held on 1 of 5 (final averages -95 to -103, evaluation
  -91 ± 5), and with 0.05 on 5 of 5 by under 1.2 points on three seeds. About 3 minutes per seed for each. Not
  published under `docs/benchmarks/`.

### Fixed

- **Test registry fixture dropped real challenges** (`feature/acrobot-challenge`): `isolated_registry` restored
  its snapshot of `CHALLENGES` after each test, dropping a real challenge first imported during the test; the
  module stayed imported, so it never registered again, and `pytest tests/test_script_challenge_selection.py` run
  alone failed 5 tests. It now keeps every real `rl_*` challenge and drops only the `rl_fake*` ones.

## 2026-10-21

### Added

- **Resume training from a checkpoint** (`feature/checkpoint-generators` and `feature/train-resume`):
  `python train.py --config <the run's config> --resume <checkpoint_dir>/<challenge>/<agent>/agent_episode_<n>.pt`
  continues a run so that it ends exactly as one that never stopped. Beside each agent checkpoint the trainer now
  writes `trainer_episode_<n>.npz` (episode and step counts, reward and length histories, the update-metric window,
  the evaluation seed and the training environment's generators, through `rl_core.environments.ResumableEnv`); both
  files are written to a temporary name and moved into place. `Trainer.resume` reads the whole trainer file
  (`rl_core.training.checkpoints.TrainerState`) and checks it before loading anything: the SHA-256 of the agent
  file it was saved with, the agent class, the environment, the evaluation environment and that its histories agree
  with each other and with the step count. Budgets count the whole run (resuming episode 600 of 1,000 trains 400 more),
  and checkpoint and video numbering continue. Through `train.py` with seed 42, 200 episodes of
  `configs/cartpole_ppo.yaml` and 100 resumed + 100 give identical checkpoint arrays and a byte-identical plot, as do
  100 episodes of `configs/pendulum_ddpg.yaml` against 50 + 50; with `--record-video`, 20 episodes of the CartPole
  PPO config against 10 + 10 give byte-identical clips under the same episode numbers. `tests/test_resume.py` checks
  every agent on both challenges. Uninterrupted training is unchanged: 100 episodes of the CartPole PPO and DQN
  configs give the same agent checkpoints as before. Maintainer's decisions: an exact resume, budgets as totals. Not
  covered: mid-episode stops, changed hyperparameters, `src/benchmark.py`, old log files (a resumed run writes new
  ones), and checkpoints saved before this change (no trainer state).

### Changed

- **Code health loose ends** (`feature/code-health-loose-ends`): `DQNAgent.__init__` drops from 94 lines and
  complexity 12 to 44 lines, through `_validate_rates`, `_validate_buffer_and_optimizer`, `_init_q_networks` and a
  `_sync_target` shared with the hard target sync; seeded weights are bit-identical before and after.
  `Trainer._log_metrics` drops from complexity 11 to below 10: the metric normaliser is the public
  `rl_core.utils.logger.json_safe`, which `Logger.log` now applies too, so a metrics line written without the
  trainer is also strict JSON; every logger dispatch branch is now tested. The Gaussian agents keep `log_std` inside
  [-20, 2] by projecting the parameter after every Adam step and on `load`, instead of only clipping it in the
  forward pass, where the entropy bonus could push the hidden raw value past the bound without limit;
  `init_log_std` outside the bounds is rejected. No saved Pendulum checkpoint came near a bound (120 checkpoints,
  -2.01 to 0.57), and 100 episodes of the committed Pendulum PPO and Actor-Critic configs (seed 42) give
  bit-identical weights to `develop`.
- **Agent checkpoints hold every generator and the replay buffer** (`feature/checkpoint-generators`, the first of
  two pull requests for resuming training): `BaseAgent.save` and `load` are now one shared template, writing a
  compressed `.npz` of each agent's `_checkpoint_arrays`, its extras and the state of every generator attribute
  (`rng_*`, through `rl_core.seeding.generator_state` and `restore_generator`). DQN and DDPG also save the filled part
  of their replay buffer (`replay_*`, `ReplayBuffer.checkpoint_state` and `restore`, which refuses another capacity or
  an inconsistent write index). A loaded agent now continues exactly as the saved one would have, for every agent;
  the resume tests no longer hand the loaded agent the saved one's generators or buffer. Older checkpoints load as
  before (the random agents' `rng_state` keys too), and seeded training is unchanged: 60 episodes of the committed
  CartPole PPO, DQN, REINFORCE and Actor-Critic configs and Pendulum DDPG (seed 42) give bit-identical weights. A
  stored transition costs about 36 to 41 bytes compressed, so at the committed configs a CartPole DQN checkpoint with
  its full 20,000-transition buffer is about 0.8 MB (34 KB before) and a Pendulum DDPG one at the end of its
  40,000-step run about 2 MB (302 KB before); `save` and `load` reject a key saved twice and check every generator
  state before changing anything.
- **PPO checkpoints hold the partly filled rollout** (`feature/ppo-rollout-checkpoints`): both PPO agents keep
  buffered episodes in one shared `rl_core.agents.rollout.EpisodeRollout`, replacing two copies of the
  bookkeeping. Checkpoints save the buffered steps as `ppo_rollout_*` arrays (none while the buffer is empty), and
  a load replaces the buffer with the checkpoint's; older checkpoints load with an empty buffer. Generator states
  are not saved, so a resume is not bit-identical. By the maintainer's decision, a rollout still partly filled
  when training ends is not trained on: the reported policy stays the one trained on full rollouts. 100 episodes
  of the committed CartPole and Pendulum PPO configs (seed 42) give bit-identical weights before and after.
- **Tighter, faster, safer CI** (`feature/ci-pipeline-hardening`): every pull request runs one `ci.yml` with two
  jobs, `Checks` (Ruff, format, MyPy, Bandit, pylint duplicate-code, markdownlint, README workflow list) and
  `Unit Tests` (pytest, coverage, Codecov), down from about 7 jobs that each installed Python, plus CodeQL. Merges
  no longer re-run the checks, a new push cancels a pull request's older run, and docs-only pull requests skip the
  Python steps but still report both checks. Every action is pinned to a commit SHA; every token is read-only
  except CodeQL's results upload; `copilot-deploy.yml`, which held `contents: write` and a GPG key on pull requests
  while doing nothing, is gone. Nightly maintenance became a weekly re-run of `ci.yml` on `develop` with no write
  access, and its docs-sync pull request is gone (the `Checks` job now fails on a stale list). Dependabot groups
  updates into one pull request per ecosystem. `tests/test_ci_policy.py` fails when a workflow breaks any of these
  rules. Measured before, October 1–21: 1,001 runs, 1,177 jobs, 1,108 of them under a minute. The required checks
  become `Checks` and `Unit Tests` in the ruleset.
- **Benchmark plot curves are a pure, tested function** (#117): `rl_core.utils.visualization.aligned_curves` smooths one
  agent's runs and aligns them by episode or on a shared environment-step grid; `plot_benchmark_comparison` only
  draws (complexity 14 to below 10). New tests work the alignment out by hand; every line, band and the PNG are
  byte-identical before and after. It rejects a window below 1, empty runs and non-positive episode lengths, which
  gave NaN curves or a silently wrong step grid. Clears the last Critical of the 2026-10-21 health dashboard
  (92/100).
- **`train.py` `main` split** (#114): 167 lines down to 48, through `parse_args(argv)`, `output_dirs`,
  `resolve_render_mode`, `attach_video_recorder` and `train_and_plot`. `--help`, every CLI error and seeded outputs
  are unchanged; new tests cover Ctrl-C, `--plot` and closing both environments when training fails.
- **One forward and backward pass for the Gaussian agents** (#115): `ContinuousActorCriticBase` owns
  `_batch_forward` and `_policy_value_grads` (the policy loss enters as d(loss)/d(log π)), and `_PARAM_NAMES` drives
  Adam, `save` and `load`. Gradients are bit-identical on the recording machine, locked in by
  `tests/test_gaussian_gradients_golden.py`. The duplicate-code audit at 8 lines now reports no pair in `src/`.
  Completes the tech-debt paydown from the 2026-10-20 health dashboard (86/100, Tech Debt 69).
- **Roadmap and changelog** (#116): completed roadmap items now live here in condensed form and the roadmap holds
  only open work; finishing an item moves it here in its hand-off commit, and loose ends from completed items became
  open items. The same PR turned off the `Co-Authored-By` commit trailer and lets Claude push once the maintainer
  has committed.
- **Benchmark runner split** (#113): `BenchmarkRunner.run` drops from 210 lines and complexity 15 to 31 lines, via a
  frozen `BenchmarkSettings`, per-seed runs, the public `summarise_runs` and separate writers; the report generator
  takes 5 parameters instead of 10. Console output, metrics JSON, report and plot are unchanged, locked in by
  `tests/test_benchmark_characterization.py`.

### Fixed

- **DQN trained on a batch it did not store** (`feature/code-health-loose-ends`): a batch without `terminated` or
  `dones`, without `next_observations`, or empty, stores nothing and now runs no gradient step and no epsilon decay,
  as in warm-up. The trainer always sends the flags, so committed runs are unaffected.
- **"Overwriting existing videos" on every `--record-video` run** (`feature/code-health-loose-ends`): `train.py`
  created the video folder before Gymnasium's `RecordVideo`, which warns whenever its folder exists. The tests that
  triggered it now record into fresh folders, and pytest turns the warning into an error.
- **Private-access guard allows inherited hooks** (#112): a zero-argument `super()._name` is allowed like
  `self._name`; `super(T, obj)._name` is still flagged. `develop` had been red since #111 met #107.

## 2026-10-20

### Changed

- **Agent tests go through the public interface** (#109, #110, #111): about 560 private-attribute reads in 22 test
  files now go through `select_action`, `update`'s metrics, save/load round trips, or `tests/agent_internals.py`
  for maths checks. An AST guard holds every `tests/test_*.py` to this, apart from a listed set of non-agent files.
- **Shared environment wrapper base** (#107): `rl_core.environments.BaseEnvWrapper` owns seeding, observation noise,
  reset, step statistics and wrapping for `CartPoleEnv` and `PendulumEnv`, which keep only their action noise and
  domain-randomization keys. Seeded rollouts with every noise source on are bit-identical before and after.
- **One softmax for the discrete policies** (#103): `rl_core.agents.softmax.stable_softmax` replaces three inline
  copies in REINFORCE, Actor-Critic and PPO; checkpoints and logs are bit-identical.
- **Complete optimizer state in checkpoints** (#108, roadmap only): every learning agent already saved its Adam
  moments, counters and target networks (#74, #88, #92) and has an exact-resume test; checkpoints holding only
  `adam_t` still load.

### Fixed

- **Discrete PPO bootstraps time-limit cuts** (#104): `rl_core.agents.returns.episode_end` is the rule both PPOs
  share, so CartPole's 500-step cut is no longer terminal. CartPole PPO now solves in 79,556 steps on average
  (was 108,325), every seed faster, and holds 5 of 5. PPO's `rollout_steps`, `ppo_epochs`, mini-batch sizes and
  `anneal_steps` are strict positive integers.
- **Strict integer settings for every agent** (#105, #106): `hidden_dim` and DDPG's `batch_size`, `buffer_capacity`,
  `learning_starts`, `max_updates_per_call` and `hidden_sizes`, and continuous Actor-Critic's `n_steps`, reject 2.5,
  4.0, `True` and `"4"` through the shared readers in `rl_core.agents.config_values`.

## 2026-10-19

### Added

- **DQN config validation** (#100): invalid `target_update_frequency`, `tau`, buffer sizes and integer settings
  raise a `ValueError` at construction; warm-up updates report only `epsilon`, so the log averages real updates.

### Changed

- **Separate random streams for agents and buffers** (#98, #99): each agent and `ReplayBuffer` draws weights,
  exploration, shuffling and replay sampling from named streams of its seed (`rl_core.seeding`). Gymnasium's
  `reset(seed=s)` had drawn the same numbers as `default_rng(s)`. Both benchmarks republished, the figures the
  README and TESTING.md quote: CartPole REINFORCE 4 of 5, Actor-Critic and PPO 5 of 5, DQN 5 of 5 at 143,952 to
  183,439 steps, holding, evaluation 500 ± 0. Pendulum DDPG 5 of 5, evaluation -158 (± 25 across seed means); PPO
  5 of 5 at 72,400 to 156,800 steps, 4 holding; Actor-Critic solves none (final averages -286 to -307) but its
  evaluation of -172 ± 27 beats the random agent's -1293 on 5 of 5.
- **Benchmarks republished with evaluation on its own environment** (#97).

### Fixed

- **Quiet video recorder cleanup** (#102): a rejected `TrainingVideoRecorder` no longer raises in `__del__`, and any
  unraisable exception now fails the suite. Gymnasium is required at 1.0 or later.

## 2026-10-18

### Added

- **DDPG** (#90, #91, #92): pure NumPy `DDPGAgent` with a shared MLP, shared action bounds, prefixed Adam state and
  a `ReplayBuffer` for continuous actions. `configs/pendulum_ddpg.yaml` uses rl-zoo's settings with 64×64 networks
  (400×300 takes about 16 times longer in NumPy) for 40,000 steps: 5 of 5 solve at 31,000 to 31,600 steps and hold;
  greedy evaluation -150 (± 27 across seed means) against rl-zoo's -152 (± 94 across episodes).
- **Separate evaluation environment** (#96): evaluation runs on its own environment with a fixed set of start
  states per run, so `eval_frequency` no longer changes training.

### Changed

- **Pendulum PPO holds -200 under the 100-episode rule** (#93): continuous PPO trains on multi-episode rollouts
  (`rollout_steps`), bootstrapping time-limit cuts. Updating on one episode at a time solved 0 of 5; rollouts of
  2048 steps over 200,000 steps (twice rl-zoo's 100,000) solve 5 of 5 (78k to 155k steps) and hold 4 of 5; on seeds
  1 to 10, 9 solve and 8 hold.
- **Continuous Actor-Critic beats random on Pendulum** (#94, #95): a bounded (tanh) policy mean and 8-step chunked
  updates with GAE. Greedy evaluation -152 ± 45 (rl-zoo A2C -163) beats the random agent on 5 of 5, but the training
  average ends at -286 to -341 and solves no seed. True n-step A2C or gSDE might close the gap (not attempted).
- **DQN reaches the rl-zoo reference** (#89): Adam, a target sync every 128 gradient steps and epsilon decayed to
  0.04 over 8,000 steps, for 300,000 steps: 5 of 5 solve and hold, evaluation 500. rl-zoo's 50,000-step budget
  cannot satisfy the rule, because holding a 100-episode average of 475 alone takes 47,500 steps; rl-zoo's 50,000-step
  result is a greedy evaluation after training.

## 2026-10-16

### Added

- **Budgets and solve rule in environment steps** (#85, #86): training can be budgeted in steps; the benchmark
  reports steps to solve and whether a run held, over a 100-episode window. Budgets are set against rl-zoo. Under
  the new rule: CartPole PPO (200k steps) solves 5 of 5 and holds 4, Actor-Critic (500k) 5 of 5 holding 4,
  REINFORCE (500k) 4 of 5 holding 2, DQN (50k) 0 of 5; Pendulum PPO (100k) 0 of 5, Actor-Critic (1M) 0 of 5.
- **DQN options** (#88): per-step exploration (`exploration_steps`), bootstrapping through time-limit cuts, the
  shared `optimizer` option (the element-wise clip renamed `grad_clip_value`) and complete DQN checkpoints.

### Changed

- **Challenge selection through the registry** (#87): `train.py` and `record.py` build the environment and agent
  through the challenge whose environment id matches `environment.name`, or the one `--challenge` names; an unknown
  id is an error naming the options. Adding a challenge needs no edit to either script.

## 2026-10-15

### Added

- **Shared Adam optimizer** (#74): `optimizer: adam` (with optional global-norm clipping) for the policy-gradient
  agents. CartPole REINFORCE with SGD solved 0 of 5 in 2000 episodes, with Adam 5 of 5 (#75).
- **Standard PPO for discrete actions** (#78, #79): rollouts across episodes, GAE, shuffled mini-batch epochs and
  annealing of the learning rate and clip range. CartPole PPO with rl-zoo's settings plus annealing solves 5 of 5
  (episodes 323 to 427) with a greedy evaluation of 500 on every seed.
- **Pendulum PPO learns** (#82, #83, #84): five causes fixed together: the log-probability of the clipped action
  (it caused the NaN), an initial mean far outside the bounds (`mean_init_scale`), unscaled rewards
  (`reward_scale`), the time limit treated as terminal, and γ 0.99 (now 0.9, learning rate 0.001). Continuous PPO
  gains `anneal_steps`, `clip_epsilon` as its clip key (`clip_ratio` kept as an alias) and a clamp on the log-ratio.
  Under the 10-episode rule 5 of 5 seeds reached -200 but did not hold it.
- **CODEOWNERS** and how pull requests are approved (#80).

### Changed

- **CartPole agents learn within their budgets** (#73, #75, #76, #77): each agent trains for its own config's
  budget, and only the rolling training average counts as a solve. Actor-Critic with Adam first reaches 475 at
  episodes 490 to 839 (SGD: 906 to 1269). Results published in `docs/benchmarks/cartpole_results.md`.
- **`update` split into loss-and-gradients and apply** (#69, #71, #72): every learning agent has a side-effect-free
  loss-and-gradients method, checked against finite differences and hand-worked losses.
- **One discounted-returns function** (#68): `rl_core.agents.returns.discounted_returns` replaces three copies, with
  hand-computed tests that fail without the discount, and softmax stability is locked in at logits of ±1000.
- **Benchmark import cycle broken** (#81): `BenchmarkChallenge` and the registry live in `rl_core`, and the runner
  discovers challenges without naming them.

## 2026-10-13

### Added

- **Dev team skills for Claude Code** (#64): `dev-loop`, `architect`, `test-crafter`, `cleanup`, `pr-reviewer`,
  `doc-sync`, `algorithm-crafter`, `experiment-runner` and `training-doctor`, with the brooks-lint plugin, project
  review rules C1 to C6 and gradient-check helpers.
- **Training diagnostics in logs** (#65): what `update` returns is averaged into the periodic metrics record, and the
  first non-finite value of each metric is logged as a warning.

### Fixed

- **Seeded environments replay one start state** (#67): a seeded environment now gives a reproducible sequence of
  different start states instead of the same one every episode.
- **Continuous PPO mini-batch shuffle seeded** (#66): it drew from NumPy's global generator; a source test now bans
  bare `np.random` calls.

## 2026-10-12

### Added

- **Continuous control and core decoupling** (#63): the algorithm-agnostic framework moved to `src/rl_core/`;
  Gaussian-policy `ContinuousActorCriticAgent`, `ContinuousPPOAgent` and `ContinuousRandomAgent`; the
  `src/rl_pendulum/` challenge for Pendulum-v1.

## 2026-10-10

### Added

- **Cross-agent benchmark suite** (#62): `src/benchmark.py` trains, evaluates and compares agents across seeds, with
  comparison plots and Markdown reports in `docs/benchmarks/`.

## 2026-10-09

### Added

- **DQN** (#58, #59, #60): `ReplayBuffer`, a pure NumPy `DQNAgent` with online and target networks and
  epsilon-greedy exploration, `configs/cartpole_dqn.yaml`, and a contract test harness for every agent.

## 2026-10-08

### Added

- **Per-agent output directories** (#57): checkpoints, videos and plots go to a folder per agent, so training one
  agent no longer overwrites another's.

## 2026-10-04

### Added

- **Training video interval and trained-agent recording** (#56): `--video-every N` and `record.py`, which plays a
  checkpoint back into one video.

### Changed

- **Python 3.12** across CI, config and docs (#55).

## 2026-10-02

### Added

- **CLAUDE.md, `setup.ps1` and the Context7 MCP server** (#54); the workflow moved into CONTRIBUTING.md.

## 2026-09

### Added

- **GEMINI.md workflow guides** (#53), with Ruff SIM108 and formatting fixes.

## 2026-08

### Changed

- GitHub Actions dependency bumps (#51, #52).

## 2026-07

### Changed

- GitHub Actions dependency bumps (#49, #50).

## 2026-05

### Added

- **PPO agent** (#45, #46) and README run and visualization guides; the roadmap set DQN as the next milestone (#48).

### Changed

- **Runnable training paths** streamlined for every CartPole agent (#47).

## 2026-04

### Added

- **Nightly maintenance workflow** (#41, #42): scheduled scans, duplication checks and workflow-doc sync.
- **Extensive agent test suite** (#44).

### Changed

- **Documentation aligned** with the tooling (#33), the training config wiring fixed (#34), exception handling and
  environment-variable lifecycle hardened (#40), and dependency floors raised (#35 to #39, #43).

## 2026-03

### Added

- **REINFORCE** (#26) and **Actor-Critic (A2C)** (#29) agents for CartPole, and training-metrics plots (#23).

### Changed

- **Seeded `RandomAgent`, deep config merging and consistent trainer logging** (#25); logging discipline and a
  leak-proof logger (#28); stricter environment and trainer input validation (#30); CI hardened (#27); docs
  updated (#31); dependency bumps (#22, #24, #32).

## 2026-02

### Added

- **Initial framework** (#1): the CartPole package structure, `CartPoleEnv` on Gymnasium's `terminated`/`truncated`
  API, `BaseAgent`, `RandomAgent`, the `Trainer`, YAML configs and JSONL logging.
- **Noise injection, domain randomization, configurable environments and vectorized environments** (#7).
- **CI workflows** (#4, #5, #6, #8, #9, #14, #15, #16): Ruff, unit tests with coverage, mypy, Bandit, CodeQL,
  markdownlint and the Copilot deployment workflow.
- **Headless video recording** for training over SSH on the NVIDIA Orin Nano (#21).

### Changed

- **Test coverage from 64% to 99%** (#17), a refactor of `src/rl_cartpole` (#18), workflow fixes (#20) and
  GitHub Actions dependency bumps (#10 to #13, #19).
