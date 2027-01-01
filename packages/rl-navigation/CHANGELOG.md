# Changelog

What changed in `rl-navigation`, newest first, in the style of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
with [semantic versions](https://semver.org/) (0.x: a minor version may break the API). A release's notes are its
section here. The repository's day-by-day log is the root CHANGELOG.md.

## [Unreleased]

### Added

- `mapping.fields`: `DistanceField.updated(before, after)`, the field of a changed mask, recomputed only in the tiles
  near a changed cell and bit for bit `from_occupied`'s; `PATCH_MAX_FLIPS` (256) and `PATCH_MAX_SHARE` (0.3), above
  which it rebuilds the whole field.
- `mapping.evaluation`: `SCORE_RESOLUTION` (0.05 m), `subdivision` and `refine`; `score_cells` scores a map a whole
  number of times finer than the true map by area, and `dilate` takes `cells`. `planning`: `PLANNING_RESOLUTION` and
  `OccupancyMap.grid_window_state`, the SLAM grid's own window.
- `planning`: `OccupancyMap(planning_resolution=)` plans on a coarser view of a finer grid (`block_view`), inflated
  from the fine cells (`from_subcells`; the helpers `block_any`, `subcell_gaps` and `subcell_reach` are in
  `planning.grid`); `planning_resolution_for`. `SlamNavigator` and `MapNavigator` plan at 5 cm on any grid that
  nests in it, and `SlamNavigator.build` refuses an arena that is not whole planning cells.

### Changed

- `ScanMatchingSlam` patches its distance field after the first (`DistanceField.updated`) instead of rebuilding it after
  every mapped scan; estimates, covariances and maps are unchanged.
- `OccupancyGrid.update` traces a scan of at least 128 usable rays in 3 calls of rays of similar length, about 1.5 times
  as fast on a 360-ray scan; the map is bit for bit the same, and a shorter scan stays one call.
- The exploration comparison, `score_scan_slam` and the coverage region score maps on the 5 cm grid
  (`SCORE_RESOLUTION`) whatever the map's resolution; no figure changes for a 5 cm map.
- `exploration_comparison.map_scores` refuses a region that is not on the arena's own frame, naming both shapes,
  where it failed with a broadcast error.
- `ScanMatchSettings` defaults to `resolution=0.025` and `match_subdivision=1` (were 0.05 and 2): SLAM's map is the
  2.5 cm grid it matched on, planned on at 5 cm; maps saved from it have four times the cells.

## [0.3.2] - 2026-12-25

### Added

- `mapping.saved_map`: `SavedMap` (`from_grid`, `grid(sensor)`, `load`, and `save`, which writes and fsyncs a
  `.partial` file and then names it without ever replacing an existing file unless `overwrite=True`: a rename on
  Windows, a hard link on POSIX, and where hard links are refused, a name reserved with `O_EXCL` and replaced),
  `MapFileError` and the format's constants. A loaded file is checked in order: it opens as a zip archive with no
  repeated member and only stored or deflated members, before any member is opened; then the format, version 1 and
  exactly the 11 members, each read size-capped with its `.npy` header checked (format 1.0 or 2.0, a type of non-zero
  width, every dimension within its cap, no more data declared than stored) before its data, never unpickled, text
  holding only Unicode code points; then
  the log-odds model, at most 1000 place names (counted before they are converted), and the meta's length, depth
  (at most 32, counted without recursion, so alike on every platform) and JSON; and last every rule of `SavedMap`,
  the grid's cell cap included. Any other file, damaged ones included, is refused as a `MapFileError`.
- `OccupancyGrid(observed=)`; `mapping.grid.grid_window` (moved from the planning navigator); `OccupancyMap.box`;
  `SlamNavigator.saved_map(meta=)`.
- `rl_navigation.autonomy.GoalDrive` (`autonomy.driving`): the navigator, the arrival latch and the replan after a pose
  jump, moved out of `SlamNavigator`, which drives through it with the same commands; and `LostDetector.record(ok)`,
  the lost rule on an update's outcome, which `observe` calls.
- `rl_navigation.autonomy.MapNavigator` and `MapNavigatorParams` (`autonomy.map_navigator`): the localize loop, MCL on
  a `FrozenGridMap` of a `SavedMap` with the same `GoalDrive`, which drives only while `LocalizationCheck` trusts the
  estimate (the share of the scan's usable beams the map explains at the estimate, `explained_share`: settling,
  tracking and a jump latch, lost latched); on `"no_path"` it commands zero. On rooms 10000 to 10047 every
  start told 1 m wrong ended lost (46) or settled within 0.07 m of the truth (1) before any motion over 5 cm; the
  check sees only the scan, so it cannot tell a recovered pose from a look-alike in a symmetric room. `build` refuses
  a sensor with cones.
- `GoalDrive.go_to(goal, problem)`, `halt`, `halted`, `status` and `window`; the statuses `STARTING`, `SETTLING`,
  `IDLE`, `DRIVING`, `REACHED`, `NO_PATH` and `LOST` and `place_problem_on` in `autonomy.driving`;
  `SlamNavigator.go_to(xy)` and `SlamNavigator.status`. `go_to(..., goal_radius=)` on both: an arrival radius for that
  one goal, which a loop built without one (SLAM's) arrives within, and which lapses with the goal. `GoalDrive.command`
  keeps the pose it commanded from as the next jump's reference, and `SlamNavigator.perceive(halted=True)` leaves it
  there through the next step's command, so motion perceived while halted (a robot pushed on) adds up to a jump that
  replans; any other perceive measures from the estimate before its step, as before.
- `ScanMatchingSlam.reanchor(pose, covariance)` and `SlamNavigator.reanchor(pose, covariance=START_COVARIANCE)`: the
  robot carried to a known pose (back to its start), the estimate put there and the map kept, the next scan matched
  against it; the loop finds a lost robot again with a fresh lost count and replans (`GoalDrive.reanchor`). Lost is
  no longer for good, only until a reanchor. The `Slam` protocol gains `reanchor`.
- `mapping.saved_map.place_problem` and `SavedMap.place_problem(xy, clearance)`: `"off_map"`, `"unobserved"`,
  `"occupied"` or `"too_close"` (an occupied cell or the box's edge within the footprint), or None.
- `OccupancyMap(unknown_blocked=True)`: the cells no scan reached are obstacles too.
- `autonomy.map_navigator.place_refusal(saved, sensor, start, xy, navigator_params, follower)`: why a
  `MapNavigator` told it starts at `start` would not go to `xy`, a place problem or `UNREACHABLE` (its drive's first
  command finds no path), else None; and `planning_map(saved, sensor)`, the map it plans on.
  `mapping.saved_map.check_place_name`, the rule for a place's name. `SlamNavigator.saved_map(places=)`.
- `estimation.mcl.GRID_MAP_SETTINGS`, the filter on a grid map, with the values `FROZEN_MAP_SETTINGS` had.
- `exploration_comparison.map_scores` splits what coverage misses into two shares of the region that add up to
  `1 - coverage`: `never_seen` (cells never observed) and `seen_not_free` (observed with `l >= 0`, in practice mapped
  occupied). `ExplorationRecord` carries both (NaN by default, so records written before load with the split
  unknown), `RowSummary` their means (`never_seen_mean`, `seen_not_free_mean`), and `render_report`'s rows table a
  column for them. Reported only: coverage and every gate are unchanged.

### Changed

- `LostDetector` lives in `autonomy.lost` (with `LOST_AFTER` and `check_count`), and `START_COVARIANCE` in
  `autonomy.driving`; both are still importable from `rl_navigation.autonomy` and `autonomy.slam_navigator`.
  `slam.frozen_map_evaluation.FROZEN_MAP_SETTINGS` is now `GRID_MAP_SETTINGS` itself.

## [0.3.1] - 2026-12-21

### Added

- `ScanMatchSettings.match_subdivision` (an integer k, default 1) and `matching_resolution`: `ScanMatchingSlam` matches
  against a second grid of cells `resolution / k` on the map's origin (`ScanMatchingSlam.matching_grid`), mapped from
  the same scans at the same poses; `grid` stays the map. At k = 1 the front end is unchanged.
- `WheelOdometry.noisy(wheel_travel, rng)`: a given travel as the encoders read it. `read` is `noisy` on the exact
  travel, with the same draws as before.

### Changed

- `ScanMatchSettings.field_reach` is `max_distance + matching_resolution sqrt 2`, and `scan1_trials` builds its
  true-pose map and field at `matching_resolution`. Both equal what they were at the default `match_subdivision` 1.
- `ScanMatchSettings` defaults: `match_subdivision` 2 (a 2.5 cm matching grid under the 5 cm map) and `point_std`
  0.021 m (was 1 and 0.033 m), so `ScanMatchingSlam`, `SlamNavigator` and every caller of the defaults match against the
  finer grid. `max_distance` stays 0.15 m. An update takes about three times as long (`SLAM-5`: 27 ms against 9.6 ms
  in the median).
- `ScanMatchSettings.gate_quantile` defaults to 0.999999 (was 0.999). Tested at every update, 0.999 refused right
  matches on long runs, and mapping their scans at the predicted heading lost 12 of 500 runs on 10 m layouts (0 with
  the new default).
- `exploration_comparison.render_report` leaves out its paragraph on the reference rows when none of the report's rows
  is one of `ROWS`.

## [0.3.0] - 2026-12-14

### Added

- `rl_navigation.video`: H.264 MP4s written from RGB frames one at a time (`VideoWriter`, push-style, so a long video
  is never held in memory; `write_video`, `pad_to_even`, `taken`, and `require_imageio_ffmpeg(extra)`, whose
  ImportError names the caller's extra). NumPy and the standard library at import; imageio-ffmpeg is imported at the
  first frame. `rl_navigation.localization_video` now writes through it, unchanged in behaviour, and rl-hardware's
  virtual robot records with it.
- `rl_navigation.autonomy`: `SlamNavigator`, the navigation loop on the scan-matching front end's own pose and map (one
  encoder reading and one lidar scan in, one `Command` out; zero until a scan is mapped; replans when the estimate moves
  more than the follower's projection window, `lookahead + v_max dt` (0.20 m), from the last estimate in one step),
  `LostDetector` (halts after `lost_after` updates in a row without an accepted match, latched), `SlamNavigatorParams`,
  the `Slam` protocol it takes a front end through and `SlamNavigator.build`. `rl_navigation.planning.OccupancyMap`, a
  view of a log-odds grid another object writes, optionally cropped to a box (`OnlineMap` is now one; its changes in
  behaviour are under Fixed), and `Navigator.invalidate()`. `rl_navigation.slam.frames` (`BOUNDS_MARGIN`,
  `arena_bounds`, `arena_frame`), moved from the SLAM evaluation modules, which still export them.
- `rl_navigation.planning_comparison`: the SLAM rows `S-slam-c`, `S-slam-d` and `S-slam-c-noisy` (family `S`, the
  robot's lidar), played by `SlamController` on `SlamNavigator` from the observation's scan and executed command alone
  (`S-slam-c-noisy`: SLAM-4's start error, the goal and arena box in the frame that start defines, scored after removing
  the known start transform, `StartFrame`); `SlamNavigator.build(planning_box=...)`; `PlannerRow.start`,
  `PlannerRow.gated` and `PlannerRow.make_controller` (`CONTROLLER_FACTORIES`, by map source); `EpisodeRecord.halted`,
  `position_error` and `heading_error` (older records load with their defaults); `play` ends an episode when the
  controller halts; `RowSummary`'s lost, divergence (`DIVERGENCE_M`) and pose-error fields; `Gate.reference` and
  `max_time_ratio`, `GateSet.speed_bounds`, and `speed_verdict(summary, bounds)`. The `S` gates as the maintainer
  registered them after the tuning run (S1c to S6d, S4 at a sliding p99 of 22 ms), with the bounds they need on `Gate`
  (`max_pose_rmse_mean`, `max_pose_rmse_p95`, `max_divergences`; every bound optional, `Gate.passes`);
  `GateSet.references` derived from the gates' `reference` and `reported_references` (one reference per row). Judged
  once on fresh layouts 70000 to 70499 (TESTING.md `PLAN-7`; `docs/benchmarks/planning_results.md`): `S-slam-c` and
  `S-slam-d` 499 of 500 each, no collision, none lost, no divergence; S3c (time ratio 1.031 against 1.016) and S5d (pose
  RMSE 95th percentile 33.84 mm against 33.0) fail and are recorded as failed, the other gates and S4 pass.
- `rl_navigation.planning_comparison`: lidar planner rows (`L-true-c`, `L-true-d`, `L-online-c`, `L-online-d`) beside
  the HC-SR04 rows, `SENSOR_PRESETS` and `SensorPreset` (each sensor's environment and log-odds model), `PlannerRow`
  and `planner_family`, per-family gates in `GATE_SETS` (`GateSet`, `Gate.same_as`), and
  `RowSummary.time_to_goal_median`; `PlannerController(map_source, sensor=...)`. `rl_navigation.sim.ROBOT_LIDAR_BEAMS`.
  The online HC-SR04 rows play differently from 0.2.0 (see Fixed).
- `rl_navigation.slam.frozen_map_evaluation`, a desk tool that scores MCL on a frozen map the SLAM front end built: a
  map pass, then a second pass on the same layout with other streams, MCL on the SLAM grid against the same filter on
  the truth rasterised on that grid (`frozen_map_trial`, `summarize_frozen_map`, `frozen_map_row`, `frozen_map_timing`,
  `map_factory`, `localization_pass`, `MapFrame`, `FROZEN_MAP_SETTINGS`). Also `run_trial(trajectory_seed=...)` (None,
  the default, runs as before, bit for bit), `sim.geometry.surface_distance` and `InstrumentedLocalizer.step_seconds`.
- `rl_navigation.mapping.likelihood_field`: `FrozenGridMap.from_grid(grid, reach=...)`, a frozen occupancy grid that
  MCL can localize on. Each beam is scored by the distance field at its end point (Thrun's likelihood field) instead of
  a cast ray; `free` is strict (observed, unoccupied and clear of the margin), `passable` lets particles cross unknown
  cells, and `bounds` is the box of observed cells. `field_reach` and `REACH_SIGMAS` give the residual's clamp (4σ).
  It imports nothing from `estimation`. Also `DistanceField.values_at` (value only), `mapping.beams.beam_endpoints` and
  `require_single_rays` (one check that refuses sensors with cones); `scan_endpoints` moved to `mapping.beams` (`slam`
  re-exports the same function).
- `MclSettings.skip_distance`, `skip_share` and `skip_error_share` and `estimation.explained_beams`: an optional
  beam skip with AMCL's rule, off by default (the default filter is unchanged, bit for bit). A beam is kept when more
  than `skip_share` of the settled particle weight explains it (AMCL counts particles; here freshly injected particles
  do not vote), and every beam is kept when at least `skip_error_share` of them would be skipped.
- `rl_navigation.sim.ultrasound` (speed of sound, ISO 9613-1 absorption, piston directivity, `TransducerModel`,
  `HC_SR04_MODEL`, threshold `detection`) and `rl_navigation.sim.echoes` (`Echo`, `EchoKind`, `echoes`, `ping`): a
  physical model of a pulse-echo ultrasonic range sensor. NumPy only; existing sensors are unchanged.
- `RangeSensor.echo_model` and `rl_navigation.sim.hc_sr04_physical()`: an opt-in sensor that reads that model's
  specular echoes (`echoes.ping`) instead of the cone, with placeholder constants. `None`, the default, reads the cone
  as before, bit for bit; `hc_sr04()` is unchanged.
- `estimation.averages.sign_test_p`; `slam.scan_evaluation`'s `slam4_runs`, `run_ates`, `paired_failures`, the 10 m
  `big64` and `big360` rows, `lockouts` and per-reason rejected-and-mapped shares; `ScanSlamRun.grid`;
  `Row.layout_params` and `Row.steps`.
- `rl_navigation.estimation.predict_pose` and `PosePrediction`: one encoder reading's predict of a pose (the arc, its
  Jacobian `F` and the reading's noise), shared by `EkfLocalizer.predict` and `EkfSlam.predict` (results unchanged bit
  for bit).
- `rl_navigation.estimation.runs`: `record_run` and `MappingRun`, moved from `rl_navigation.mapping.evaluation`, which
  still re-exports both.
- `rl_navigation.slam.scan_matching`: lidar scan-to-map matching on the log-odds grid (`ScanMatchSettings`,
  `match_points`, `match_scan`, `match_residuals`, `scan_endpoints`, `ScanMatch`) and `ScanMatchingSlam`, a
  scan-matching SLAM front end; `rl_navigation.mapping.fields` (`distance_field`, `DistanceField`); `rl_navigation.sim`
  `rotation`; `rl_navigation.estimation.evaluation.pose_nees` (the comparison's `nees_per_step` is now this function);
  `rl_navigation.mapping.evaluation.map_from_poses`; `rl_navigation.slam.evaluation.arena_bounds`; and the desk tool
  `rl_navigation.slam.scan_evaluation`. The `slam` core now imports the `mapping` core.
- `ScanMatchSettings.map_rejected` (default True): `ScanMatchingSlam` maps a scan whose match was rejected at the
  predicted pose, so the 64-beam front end does not lock out on the judged seeds (TESTING.md `SLAM-4`). `False` gives
  the front end judged on 2026-11-22, bit for bit on the recording machine.
- `rl_navigation.planning.frontiers`: `find_frontiers`, the frontiers of an `OccupancyMap`'s window (where known free
  space meets the unknown) that the robot can reach through space already seen free, on the navigator's grid at its
  smallest inflation, each with a target cell, its distance, the unknown area near it and the score
  `gain * exp(-distance_weight * distance)`, best first; unknown pockets smaller than the robot (view gaps) count as
  seen, and clusters shorter than the robot's diameter are dropped; a mapped gap passes when a cell centre lies more
  than r + res/2 from both sides (7 cells, 0.35 m, at 5 cm for a 0.1 m robot). `rl_navigation.planning` exports
  `find_frontiers`, `FrontierParams` and `Frontier`; the steps (`map_masks`, `view_gap_pockets`, `frontier_mask`,
  `frontier_clusters`, `cluster_extent`) and the `FrontierMap` protocol are importable from
  `rl_navigation.planning.frontiers`. `OccupancyMap.window_state()` gives live read-only views of the window's
  log-odds and observed cells.
- `rl_navigation.planning.explorer`: `FrontierExplorer` and `ExplorerParams`, frontier exploration on a navigator:
  once a step, cheap checks on the target (closed, arrived, `"no_path"` for a rescan turn, out of budget) and at most
  one evaluation (every `reselect_every` steps, or at once when the target closes); the continuing cluster is kept
  unless another scores more than `1 + hysteresis` times as much; targets that never close, run out of budget or have
  no path are blacklisted; three empty evaluations in a row complete the exploration (one with the robot in the
  inflation band does not count while it has a target to escape towards, unless that target was just blacklisted:
  then it is dropped and the evaluation counts). A blacklisting starts the counts again for the next target;
  `FrontierExplorer.blacklisted` counts the bans.
  `rl_navigation.autonomy.SlamExplorer` (and `SlamExplorer.build`) explores on the scan-matching front end's own pose
  and map. `Navigator.retarget(goal)` and a `Navigator` (or `SlamNavigator`) without a goal, which commands zero;
  `SlamNavigator.perceive` and `SlamNavigator.command`, the two halves of `step`, whose behaviour is unchanged.
  `planning.frontiers.is_frontier_cell`, the frontier rule for one cell.
- `FrontierExplorer` blacklists a *ghost*, a target against a surface that drops out of the frontier search on approach
  while its cell is still a frontier cell and reopens from afar, at its `vanish_limit`-th vanishing at one place
  (`ExplorerParams.vanish_limit`, default 2); the ban covers the target's disk and its last cluster, so the robot does
  not shuttle between such a target and a real frontier.
- Before `"complete"`, `FrontierExplorer` tries a last resort, once, for a gap the robot fits through but its map draws
  a cell too narrow (`ExplorerParams.last_resort_area`, default 1.5 m²; None for off; `FrontierExplorer.last_resort`).
  Bans for not closing after arrival are forgiven, and where the search finds nothing a second one at the robot's radius
  alone (`find_frontiers(inflation=...)`) finds gaps that at least that much unknown space lies behind
  (`planning.frontiers.opens_onto`). `Navigator.retarget(goal, squeeze=True)` adds that radius as the margin ladder's
  last level and `Navigator.squeezing` says when it is in use; a navigator of your own behind the explorer's `Steerable`
  protocol needs the keyword too. On the whole drive to such a gap the robot's edge may pass about a centimetre from an
  obstacle: pass None for a robot whose tracking error is not known. The exploration comparison's records and report
  give the least clearance in a squeeze apart (`squeezed_steps`, `squeezed_clearance`; older records load), and
  `E-oracle` runs without the last resort.
- `rl_navigation.exploration_comparison`, a desk tool behind the root `compare_explorer.py`: `SlamExplorer` played
  until it stops on seeded layouts (`E-slam`), on the true pose (`E-truepose`, `TruePoseSlam`) and on the true map's
  frontiers (`E-oracle`, `OracleMap`), on 10 × 10 m arenas (`E-big`) and on hand-built arenas (`E-edge`: a door, a
  corridor, a room behind a gap, lidar dropout); coverage of the region the robot can see (`coverage_region`), map
  precision and recall, distance, time (the steps the robot drove), switches, blacklistings and step times, paired
  by layout (median ratios, sign test, McNemar), as JSON records and a Markdown report. Layouts, noise and encoders
  draw from named `SeedSequence` streams. NumPy, the robot cores and the `mapping.evaluation` and
  `slam.scan_evaluation` desk tools, never Gymnasium or `rl_core`. The header's "Seeds" line says E-edge plays its
  hand-built cases; `--from-records` refuses files of different "Max steps".
- `rl_navigation.estimation.averages`: `mcnemar_p`, the exact two-sided McNemar test on `sign_test_p`, and
  `sliding_means`, moved from `planning_comparison.metrics` (which still exports it, with `period` now required; its
  `mcnemar` now calls `mcnemar_p`, every value unchanged). `rl_navigation.mapping.evaluation`: `dilate`, public,
  and `score_cells`, the cell figures of `score_map` for a grid already built.
- `rl_navigation.planning`: `base_inflation`, `cell_distances` and `escape_bubble`, the navigator's smallest
  inflation and escape rule, public in `planning.grid` (the navigator's behaviour is unchanged).
  `rl_navigation.sim.flood_distances`, every cell's 4-connected ring distance from a start, and
  `sim.layouts.grow`, the ring step it shares with `connected` and the frontier masks.
- `rl_navigation.autonomy.SlamNavigatorParams.goal_radius` (default None: no change): an opt-in arrival rule on
  the estimate; `SlamNavigator.reached` latches a zero command until a new goal is given. `SlamExplorer` refuses a
  loop with one. `rl_navigation.planning.tuned_params`, the tuned `NavigatorParams` and
  `FollowerParams` built in one place.
- `rl_navigation.sim.streams`: `LAYOUT_STREAM`, `WORLD_STREAM` and `ENCODER_STREAM`, the seeded runs' named random
  streams, defined once (the exploration and planning comparisons still export them, unchanged in value).

### Changed

- **Breaking:** in `planning_comparison`, `PlannerController` takes `sensor` before `resolution` (pass `resolution` and
  `map_range` by keyword); the values of `PLANNER_ROWS` are `PlannerRow`s of five fields, not
  `(map_source, actions)` pairs; `sliding_means` requires `period` (the old default was `REPLAN_PERIOD`).
- **Breaking:** `pad_to_even` and `VIDEO_EXTRA` moved from `rl_navigation.localization_video` to `rl_navigation.video`.
- `rl_navigation.exploration_comparison` and `rl_navigation.planning_comparison` build their navigator and
  follower settings with `tuned_params`; their values are unchanged.
- `rl_navigation.sim.connected` reads a 0/1 grid as a mask and refuses a start or goal outside the grid
  (`ValueError`); before, a negative index wrapped round. Valid inputs give the same answers.
- **Breaking:** `planning_comparison`'s `Controller.reset` takes the episode's reset seed, `reset(env, *, seed)`
  (`play` passes it; `PolicyController` and `PlannerController` ignore it), and a controller has `estimated_pose`
  and `halted` (None and False for those two). An episode record's `timeout` excludes a halt.
- The robot's hardware code (a GPIO interface, a fake chip, the HC-SR04 model, driver and calibration) is the new
  distribution `rl-hardware`, not a package of this one; it was never in a release of `rl-navigation`. `rl-hardware`
  requires `rl-navigation`, never the reverse.
- **Breaking:** `MclLocalizer` reads a scan through the map's `beam_residuals` (per particle and beam, in metres)
  and moves particles through `passable`; the start and injection still draw where `free` holds. `ParticleMap` is
  now the `ParticleSpace` (`bounds`, strict `free`, lenient `passable`) and `BeamMeasurement` (limits, noise,
  `num_readings`, `beam_residuals`) protocols and no longer a `RangeMap`, so a custom particle map adds
  `beam_residuals` and `passable`; `SensorMap` has both (`passable` is `free`). New: `NoisyRangeLimits`,
  `capped_residuals`, `beam_log_likelihoods`; `measurement_log_likelihood` stays. The default filter is unchanged,
  bit for bit.
- **Breaking:** `chi2_quantile` and `wilson_interval` (with `Z95`) moved to a new module, `rl_navigation.stats`, with
  a new `t_quantile`. They are no longer defined in `rl_navigation.estimation.ekf` and
  `rl_navigation.planning_comparison.metrics`, nor re-exported by `rl_navigation.planning_comparison`; import them
  from `rl_navigation.stats`. Every value is unchanged.
- **Breaking:** requires `rl-core~=0.3.0`.
- **Breaking:** a `run_trial` filter factory (`LocalizerFactory`, and the ones `ekf()` and `mcl()` return) now takes
  one `rl_navigation.estimation.evaluation.FactoryContext` (`range_map`, `odometry`, `start`, `covariance`, `rng`,
  `robot_radius`) instead of those six keywords. `run_trial(make_localizer=ekf())` and every seeded result are
  unchanged.

### Fixed

- `Navigator` no longer raises an `IndexError` when a new map version puts the last point of its path, the only one
  left once the robot has passed the path's end, inside the inflation band: it replans. Found by the noisy-start SLAM
  row on tuning layouts; any run that did not raise plays as before.
- `MclLocalizer` draws a start around a given pose where the map calls it `passable`, not strictly `free`, so a
  frozen grid's doubt about a surface beside the robot no longer refuses the start (judged seeds 366 and 391 of the
  10 m 64-beam frozen-map row). Global starts and injected particles still draw where `free` holds; on the true arena
  the two are the same, so the default filter is unchanged.
- `OnlineMap` also frees the cell its `map_range` falls in when a far reading's rays leave that cell at least a cell
  before the reading, so a false wall there is cleared (tuning layout 10116 reaches the goal). Judged on 500 fresh
  layouts (TESTING.md `PLAN-5`), the discrete online planner reached the goal on 494 (98.8 %), below its 99 % gate,
  failing the same six layouts as before the change; the continuous one on 498 (99.6 %).
- `OnlineMap` no longer drops readings beyond its `map_range`: they clear the cells their rays leave by it, without a
  hit, so the false walls a sonar cone writes are cleared. `OccupancyGrid.update` takes a keyword-only `hit_range`
  for this; without it the map is unchanged. The online planner's success at range noise 0.4 rose from 59.4 % and
  48.4 % to 94.8 % and 95.2 % (continuous and discrete actions) on 500 layouts, with 21 and 18 collisions where it had
  3 and 0: noise-long readings can now clear a real wall. See the root CHANGELOG.md, 2026-11-22.

## [0.2.0] - 2026-11-20

### Added

- `FeatureSettings.max_bridged_angle` (default 3°): `segment_scan` joins usable beams across dropped ones, so circle
  extraction keeps working under dropout. This changes `extract_circles` and `EkfSlam` results on the 360-beam lidar;
  the 64-beam lidar is unchanged. `summarize_features` reports `reachable_rate`.
- `rl_navigation.planning`: `PlanningGrid` (`from_arena`, `from_occupied`), `astar`, `reachable`, `segments_free` and
  `shortcut`. `rl_navigation.sim.layouts.connected` is the flood fill `path_exists` uses.
- `rl_navigation.planning`: `PurePursuit`, `FollowerParams`, `Command`, `continuous_action`, `safe_discrete_action`,
  `Navigator`, `NavigatorParams`, `TrueMap`, `OnlineMap`, `polyline_free` and `PlanningGrid.cells_of`.
- `rl_navigation.planning`: `TUNED_SETTINGS`, `PlannerSettings`, `DEFAULT_MAP_RANGE` and `OnlineMap.map_range`.
- `rl_navigation.planning_comparison`: `PlannerController`, `PolicyController`, `play` and `EpisodeRecord`,
  `wilson_interval`, `spl`, `mcnemar`, `common_successes`, `summarize`, `GATES`, `save_records` and `merge_records`,
  `render_report`; a desk harness that imports the Gymnasium layer, `planning`, `mapping` and `sim` only, so it needs
  the `gym` extra.

### Changed

- **Breaking:** the `challenge` extra requires `rl-core~=0.2.0`; the navigation environment imports
  `check_positive_int` and `non_negative_int` from `rl_core.utils`, rl-core's public API. The robot side (NumPy only)
  is unchanged.
- `rl_navigation.estimation.comparison` is a package of six modules with the same public names and the same `python -m`
  entry point. New `rl_navigation.estimation.averages` (`mean_or_nan`, `median_or_nan`).

### Fixed

- `EkfSlam` adds the second-order heading term to its measurement noise (`SlamSettings.second_order`, default on): a
  behaviour change; `second_order=False` restores the 0.1.0 filter. `summarize_slam` reports `collapses`,
  `low_nees_runs` and `run_nees_mean_median`.

## [0.1.0] - 2026-11-11

### Added

- First release as its own distribution, split out of `rl-cartpole` 0.1.0 with unchanged import names.
- Requires NumPy 1.26 or newer (ROS 2 Jazzy's), the oldest the robot-side tests are run with.
