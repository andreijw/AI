# Changelog

What changed in `rl-hardware`, newest first, in the style of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
with [semantic versions](https://semver.org/) (0.x: a minor version may break the API). A release's notes are its
section here. The repository's day-by-day log is the root CHANGELOG.md.

## [Unreleased]

### Added

- `rl_hardware.virtual.launch.launch_robot(assemble, params, *, seed, robot_xml, show, keys)` runs a robot's own step
  and parts on the virtual robot, in the viewer, headless or recorded, as `python -m rl_hardware.virtual` shows its own
  modes. `assemble(hardware, layout)` returns an `Assembly`: the bundle with the robot's extra actuators, its step, and
  whether it has ended. `Show` says how to show the run. The keys and resets reach the step as events; the arbiter is
  the robot's.
- `rl_hardware.runtime.Stoppable`: an extra actuator with a `stop()` method (a pan head driven by speed) is stopped when
  a run ends, under both runners and however it ends, after the drive is halted and before the sound is cut and the
  lights go dark. One whose stop raises neither keeps the rest from stopping nor hides the run's own error. An actuator
  without `stop()` is left as last commanded, as before; one that already had a `stop()` is now stopped.

### Changed

- What the command line shares with `launch_robot` moved out of `rl_hardware.virtual.cli`: the viewer, the sessions, the
  room, the sonar lines and the posters of keys and resets to `rl_hardware.virtual.launch` (`room`, `SonarLines`,
  `key_poster`, `reset_poster`, `paced`, `viewer_session`, `Viewer`, `FRAME_NS`, `NO_RENDERER`, `VIEWER_JOIN_S`), and
  the following camera to `rl_hardware.virtual.recording` (`follow`, `FOLLOW_DISTANCE`, `FOLLOW_ELEVATION`,
  `MIN_FRAME_SIDE`). Import them from there. The command line behaves as before.
- The exploration recording's map inset reads the SLAM grid itself (`OccupancyMap.grid_window_state`), not the
  planner's view of it; the same cells while the grid is 5 cm.
- With `rl-navigation`'s SLAM map now 2.5 cm by default, the virtual robot's `--save-map` writes maps of 280 x 280
  cells at 0.025 m for its 5 m room (140 x 140 at 0.05 m before; the format is unchanged), and the inset shows the
  2.5 cm cells. Seed 1's exploration ends at 54.6 s (41.4 s before).

## [0.3.0] - 2026-12-25

### Added

- Following a person seen by a camera, on a simulated target first (Camera perception, PR 1). `rl_hardware.perception`:
  `Detection` (a label, a bearing and a range about the base's origin, the range None without depth, the capture time
  and a confidence, each checked) and `DetectionReader`, a detector read once a tick. `HardwareBundle.detectors` and
  `Sensors.detections`: the runner reads each detector after the range finder, a name with no new frame left out.
  `rl_hardware.runtime.follow`: `FollowParams` (follow distance 1 m, never closer than 0.6 m, never reversing, top speed
  0.3 m/s, given up after 3 s without a sighting: the maintainer's, 2026-12-25; `check_drive`), `TargetTracker` (one
  target in an odometry frame of its own, a late sighting placed with the pose of its capture, coasting while unseen,
  reset by `AtStart`), `follow_command` (a proportional law that trails a walking person at `follow_distance + v /
  k_v`), `FollowingStep` (the follow over a body that keeps running, overriding the body's own stops while following),
  `FollowTask` (fails with "no target seen", "target lost" or "camera stopped", the list going on; at most 600 s) and
  `IdleBody`. The virtual robot: `--follow --person X,Y [--person X,Y ...] [--person-speed M/S]`, a simulated person
  walking a route from 2 s after the follow starts, so that it waits however long `--explore` takes
  (`rl_hardware.virtual.person`: `WalkingPerson`, whose walk starts at `start_ns` or, given None, once
  `start_walking` sets it, `StartsTheWalk`, the task wrapper that sets it, `route_problem`, refusing a
  route through the room's obstacles before the robot starts, `person_stream`, the room's fourth stream, and
  `PersonWatch`, the closing line's measure from the simulator), seen by
  `rl_hardware.virtual.sensors.VirtualPersonSensor` (`CameraSettings`: a 62-degree view, 6 m, 10 frames a second
  delivered 100 ms late, noise and dropouts), standing in MuJoCo as a body nothing touches and drawn in the recording's
  map inset; alone it follows over a body that stands, with `--explore` after the exploration and its legs.
  `SimHardware.build(person=, person_seed=, camera=)` and `SimHardware.camera`; `VirtualRobot(person=)`;
  `build_world(person_at=)`.
- A real speaker: `rl_hardware.audio.aplay_speaker.AplaySpeaker` plays clips through ALSA's `aplay` (`alsa-utils`,
  Linux), one process per clip, without blocking a tick. Opening plays a short silence, so a missing or busy device
  raises `SpeakerError` before the run; a cut kills the process. `rl_hardware.audio.alsa` holds what it shares with
  `ArecordMicrophone`.
- `SoundPlayer` keeps `sound_log` open while a speaker it stopped still says it plays, and counts a failure when it
  still says so 1 s after the cut.
- Voice ignores the robot's own sounds: `VoiceListener(own_sound=bundle.sound_log.covers)` posts a final transcript
  whose words ended while the robot was sounding, or within 500 ms after, with no intent
  (`rl_hardware.voice.listener.OWN_SOUND`, `heard while the robot was playing a sound`). A stop word always counts.
  Without `own_sound` nothing is gated, so a robot with a speaker passes it to its own listener.
  `rl_hardware.virtual.voice.speaking(own_sound=)` passes it on, the virtual robot's `--voice` gives it the run's log,
  and a scripted transcript's `speech_end_ns` is now counted from the run's start, as its `timestamp_ns` is.
- Audio out, the core: `rl_hardware.audio.speaker` (the `Speaker` protocol, `Clip`, `SpeakerError` and `SoundLog`, the
  record of when the robot sounded), `audio.clips` (`clip_from_samples`, `load_clip`, which resamples to the speaker's
  rate, and `tone_clip`) and `audio.fake_speaker.FakeSpeaker`. A step plays a clip with `Outputs(sound=clip)` and cuts
  it with `Silence()`; the runner's `rl_hardware.runtime.SoundPlayer` advances it each tick, cuts it however the run
  ends, and logs when it sounded in `HardwareBundle.sound_log`. A speaker's failure is counted
  (`RunReport.sound_failures`) and warned about, never ending the run. `HardwareBundle` gains `speaker`, `microphone`
  and `sound_log`; `SimHardware.build(speaker=None)` puts a `FakeSpeaker` on the virtual robot.
- Tasks by voice on the virtual robot: with `--explore` or `--map` and `--voice FILE`, "robot go to <place>", "robot go
  home" (or "go to start", the start pose) and "robot explore" (or "explore again") replace the running task, the rest
  of the list following it (`rl_hardware.virtual.voice.voice_tasks`); "robot explore" while an exploration runs or
  waits, and on `--map`, is refused with a line (`go_to refused exploring again: no SLAM session: explore needs
  --explore`).
  `rl_hardware.voice.intents`: `GoTo(place)`, `Explore`, `HOME` (`"start"`), `MOVING_INTENTS`, `TASK_WORDS`, and
  `parse_intent(places=)` and `grammar_words(places=)`: the task phrases are commands only when places are given, so
  the robot's `listen` hears what it did. `rl_hardware.voice.settings`: `VoiceSettings(places=)`, its `vocabulary`
  (Vosk's grammar now comes from it), `place_name_problem` and `place_problems` (a place must be said in words of the
  letters a to z, hold no stop word or `unk`, not be `home` or `start`, and not sound like another; with places, no
  stop word may be a task phrase's word). `VoiceSource` records a task as `Action.TASK` (`handed to the task list`),
  asking nothing of the arbiter. `rl_hardware.runtime.executive`: `Executive.replace` (the running task reported
  `TaskEnd.REPLACED`, the new one in the next slot), the orders `Append`, `Replace` and `Refused` an `EventTask` now
  returns (also exported from `rl_hardware.runtime`, with `Order` and `Refusal`), `Refusal`, `refusal_line`,
  `refusals`, and `reports()` handing over task reports and refusals in one stream. `runtime.explore.explore_order`
  and `slam_leg`, `runtime.localize.go_to_order`. On `--explore`, `--place NAME=X,Y[,THETA]` no longer needs
  `--save-map` and `--go-to NAME` goes to it; a `--place` voice cannot take is refused with `--voice` (exit 2), and a
  saved map's is left out of voice with a note. A voice script's last phrase holds a headless or recorded `--explore`
  or `--map` run open until the tick after it is acted on, and a `--map` run now waits for a key script's last key
  too. The closing line is the last go-to that started, voice's included, measured where that go-to ended
  (`went to desk: replaced by room at <t> s` for a leg "robot explore" replaced), and the exit status is 0 when
  every go-to not replaced reached its place, else 5; a replaced exploration closes
  `exploration replaced at <t> s (<n> steps)`.
- `rl_hardware.runtime.executive`: the task executive, `Executive(body, tasks)`, a robot step that runs a list of tasks
  in order over one body (the step that drives, stepped once every tick), each `Task` a goal over
  it (`name`, `timeout_ns`, `halt_on_failure`, `start`, `poll`, `abandon`). A task times out on running time, the ticks
  that start with the drive not halted, so a stop pauses it. A result that `goes_on` (an exploration out of budget)
  hands over to the next task as a success does. A failure skips the rest and, when the failed task's
  `halt_on_failure` is set (a go-to leg), halts the drive once, held as the executive's stop; otherwise the executive
  asks for `(0, 0)`. `TaskEnd` (`succeeded`, `failed`, `timed
  out`, `skipped`, `unfinished`), `TaskResult`, `TaskReport`, `ExecutiveState`, `task_line`, and `finish` for a list the
  run cut short; also exported from `rl_hardware.runtime`. `append` adds a task as the run goes, and a list that has
  ended runs again from it, lifting nothing the arbiter holds; `Executive(event_tasks=)` maps an event's type to an
  order (`EventTask`, given the event and the tasks `remaining`: `Append`, `Replace`, `Refused` or None), before the
  tick's step.
  `runtime.explore.ExploreTask`, the exploration as a task (a
  backstop timeout of twice the explorer's budget; out of its own budget it `goes_on`, lost it fails without a halt).
  The virtual command line runs `--explore` and `--map` through it (`cli.ExecutiveLines` prints each task's end, as
  `<t> s  <source> task <n> of <count> (<name>) <end>: <reason>`).
- `rl_hardware.runtime.explore.SlamSession`: one SLAM (`SlamNavigator`) for a whole run, on a `SteeringStep` that never
  ends, which explores while asked (`explore`, a fresh `SlamExplorer` on the map so far, started in the next step after
  that step's events, and ended `lost` there while SLAM has lost the robot; `stop_exploring`) and otherwise steps the
  loop; on an `AtStart` event it re-anchors SLAM at the configured start pose, the map kept and a lost robot found
  again, and drops the travel since its last step (`SteeringStep.discard_travel`); `exploring_events` gives what a
  Reset (once the list has ended) and Insert (refused, with a line, while an exploration is running or waiting) add to
  the executive;
  its `goals` view is the session of a `GoToTask`, and
  `slam_legs` makes one leg per pose (arrival within `ARRIVAL_RADIUS`, a "no path" tolerated for one rescan turn,
  `GoToTask(no_path_steps=)`). `parse_leg` reads `X,Y[,THETA]` or `start`; `start` is reserved as a place name. The
  virtual robot's `--explore` runs on it (`virtual.explore.exploring_session`), and `--explore --go-to
  X,Y[,THETA]|start ...` goes to poses on its map after exploring: a timed-out exploration still runs the legs, a lost
  one skips them, and a failed leg halts the drive and skips the rest (exit 5). `SteeringStep(perceive=)` hands a
  halted tick's travel and scan to SLAM, so a stop no longer loses the robot's motion.
- `rl_hardware.runtime.events`: `AtStart` (the robot stands at its configured start pose again) and `ExploreAgain`,
  events for the run's `Inbox`; also exported from `rl_hardware.runtime`. The virtual robot posts them with
  `--explore`: the viewer's Reset (`VirtualRobot.on_reset`, called at the physics step after a reset;
  `VirtualRobot.reset_to_start`) as `AtStart` (`cli.reset_poster`), and the new Insert key (`key_script.EXPLORE_KEY`)
  as `ExploreAgain` (`cli.key_poster`). Key scripts gain `explore` and `reset` (no count); `play_keys` returns when the
  last event is due, and a headless or recorded `--explore` run with a key script ends no earlier than the tick after
  it. After the run, the command line prints how the latest exploration ended, at that exploration's end when a key
  script ran (VR-12's explore run now prints 41.1 s, the run's end of 41.5 s before), and a route's closing distance
  stays where the route stopped when the keys drive on. `SlamSession.lost_once`: a map is not saved once SLAM has lost
  the robot, even after a Reset found it again (the scans mapped while it was being lost stay in the map).
- The virtual robot's `--voice FILE`: a voice script (`<seconds> <phrase> [@confidence] [@partial] [# caption]`) spoken
  to the robot in every mode, through a scripted recogniser, the virtual microphone and voice's listener in the runner's
  wait, with `VoiceSource` a user source after the keys (the keys, voice, then the task: voice wins a same-tick tie).
  Voice's lines are printed as `listen` prints them; a recording captions each phrase. A script that ends on a stop is
  noted before the run, `--headless` with `--explore` or `--map` and `--voice` needs `--seconds`, and an error in the
  runner's wait ends the run, the robot closed. A phrase acted on after the run's last tick, a second confidence and
  `@partial` twice are refused. `rl_hardware.virtual.voice`: `parse_voice_script`, `Phrase`, `acting_tick_ns`,
  `ends_on_a_stop`, `speaking` and `Speaking`, `ClosingWorld`, `VoiceLines`, `play_captions`, `DEFAULT_CONFIDENCE`,
  `PARTIAL` and `FRAME_NS`; `rl_hardware.virtual.cli.arbitrated_sources` and `run_arbitrated(voice=)`.
  `rl_hardware.voice.lines` (`at`, `after_speech_ns`, `speech_delay`, `voice_line`, `VoiceLog`): voice's lines, shared
  by `listen` and `--voice`. `ScriptedRecognizer(record_frames=False)` keeps no frames, for a long run.
  `rl_hardware.virtual.key_script.timed_lines` and `TimedLine`, the timed lines both scripts share.
- The virtual robot's `--map FILE.npz --go-to NAME [--go-to NAME ...]`: a session that loads a saved map and goes to its
  places in turn, a route on one localization, run by the task executive behind the keys at autonomy's priority (Enter
  halts it and pauses the leg, the arrows outrank it), localizing from the room's start moved by `--start-error
  DX,DY,DTHETA`. It prints each leg's end, then how the last leg run ended, with the distance from the place where the
  wheels stopped, and a note when the map was saved with another seed; it exits with 0 when every leg reached its place
  and with 5 (`TASK_FAILED_EXIT`) when the map refuses a place (before the robot moves), the filter cannot start, a leg
  ends lost, without a path or after 300 s of running time (the drive then halted, held as the go-to's stop, and the
  rest skipped), or the run ends first. `--place NAME=here` (with `--save-map`) or `NAME=X,Y[,THETA]` with `--explore`
  names places, saved with the map by `--save-map` (`runtime.explore.parse_place`); a place a later session could not
  go to exits with 4 and writes nothing. Unknown names, maps that do not load and misplaced flags exit with 2 before
  the robot starts.
  `rl_hardware.virtual.localize`: `localize_stream(seed)`, the session's own noise stream, `going_to`, `route_refusal`
  and `outcome`.
- `rl_hardware.runtime.localize`: `load_saved_map`, `LocalizeStepParams`, `go_to_session` and `MapSession`, a step
  that localizes on a saved map with `MapNavigator` until it is lost, and `GoToTask` and `go_to_tasks`, the legs of a
  route over it, each ending `reached`, `lost` or `no_path`, or at its start when the map refuses the place
  (`MapSession.problem` checks a place without changing the goal), timed by the executive (`GO_TO_TIMEOUT_NS`, 300 s
  of running time);
  `rl_hardware.runtime.steering.SteeringStep`, the step clock `ExploreStep` now wraps, with `ExploreStep.params` and
  `steps`; `rl_hardware.runtime.navigation.navigation_params`, the settings the navigation steps plan with.
  `save_exploration_map(places=)` saves named places; `here` is the SLAM session's pose when the map is saved. Any
  place `place_refusal` rejects is refused (`PLACE_REFUSALS`).
- The virtual robot's `--save-map FILE.npz`, with `--explore`: saves the explored SLAM map
  (`runtime.explore.save_exploration_map`). It is refused at parse time without `--explore`, for a name not ending in
  `.npz`, an existing file, a missing folder or a leftover `FILE.npz.partial`, and exits with 4 when the map is not
  saved (a run that lost the robot, or a failed write).
- `rl_hardware.runtime.arbiter`: `Arbiter`, `ArbiterStep`, `Priority`, `Decision`, `Outcome`, `DRIVE` and
  `decision_line` (a decision as the command line prints it), several step sources on one drive with the priority
  stop > reflex > user > autonomy. A halt the arbiter did not order holds as `DRIVE`'s, except one first seen on a
  stop's tick with the latch clear the tick before, which is that stop's (a source that halts the drive directly
  posts its stop first); a source that loses the drive to one of its own rank starting or changing its command
  forfeits it until it asks anew, unless it changed its own command on that tick; a stop from a source whose stop
  still holds is not recorded again while the drive is halted.
  `rl_hardware.virtual.keys`:
  `KeySource` and `KeyTarget`, the viewer's keys as a user source; `rl_hardware.virtual.cli.ArbiterLines` (the
  arbiter's decisions as lines) and `explore(decisions=)`; `rl_hardware.virtual.key_script.KeyQueue`.
- Voice through the command arbiter: `rl_hardware.voice.listener.VoiceListener` posts what it hears to the run's `Inbox`
  as `rl_hardware.voice.events` (`VoiceHalt`, `VoiceFault`, `Heard`, `Listened`, `ListenFailed`) and halts the drive
  itself on a stop word, after posting it, and on the first of a run of its own failures (lag, lost audio, an error, no
  frame done for `max_lag_ns`), a halt the arbiter holds as the drive's, which the keys' Home lifts. A run of failures
  ends only after `recover_ns` (1 s) of frames heard whole and in time; until then a resume or a move heard is posted
  with no intent, after the frame's failure, and once it has ended voice's own "robot resume" lifts the failure's halt
  too. `listen(mic, recognizer, listener)` is one frame; `start_listening` runs it on a thread that owns the microphone,
  watched by a second thread that fails the listener once when no frame is done within `max_lag_ns`
  (`VoiceListener.check_listening`; `Listening.stop()` joins both with a timeout), and `listening_world` and
  `listening_clock` run it in the runner's wait on the virtual robot and in tests (`listening_clock` with `reopen=`,
  opening a new microphone after lost audio). The thread's first error, or a halt that failed in the watch, is posted
  once as a `ListenFailed`, which does not end the run: a run with voice alone passes `until=lambda: not
  listening.alive`, and the caller checks `Listening.error` after it. `rl_hardware.voice.source.VoiceSource` is the
  arbiter's user source: a stop in a tick wins whatever the order, a move is leased and asked for every tick, and a
  lease whose listener falls more than `stale_ns` behind (`max_lag_ns` by default) ends without a halt.
  `rl_hardware.motors.Halts`, what a source that only halts needs of a drive.
- `rl_hardware.runtime.check_watchdog(watchdog_ns, params)`: refuses a drive watchdog under two of the runner's
  periods (200 ms at the default 100 ms). `rl_hardware.virtual.cli.run_arbitrated`: the command line's one run, the
  viewer's keys behind the command arbiter as its user, with any other sources after them, on `run_virtual`.
- `rl_hardware.runtime`, the robot runtime: one step function for the virtual robot, fakes and the robot. The step
  contract (`contract`: `Sensors` with `scan`, `wheel_travel`, `ranges`, `drive_halted` and `events`; `Outputs` with
  `command`, `halt`, `resume`, `lights` and `actuators`; the `RobotStep` protocol; `Inbox`, a thread-safe queue of
  events drained once a tick, after the sensors and the drive's halt latch are read, so a direct halt that posts
  its stop first is seen with it), a robot's parts (`hardware`: `HardwareBundle`, only `drive` required; the `Reader`,
  `ScanReader`, `Actuator` and `Ticked` protocols), LED patterns advanced each tick without blocking
  (`lights.PatternPlayer`), and two runners on one loop (`runner`: `run_virtual` on a virtual world, single-threaded,
  and `run_robot` on the wall clock with `MOTOR_SIGNALS` turned into an exit, so Ctrl-Z ends the run rather than
  suspending it; `RunParams`, `next_deadline`, `Overrun`, `RunReport`). Each tick applies halt, then resume (skipped
  when halt is set), then the command; a tick that overruns skips the deadlines it missed, keeping the grid's phase;
  an output for a light or actuator the bundle lacks is dropped, counted and warned about once; however the run ends,
  the drive is halted and every light goes dark. It imports no SLAM, planner or `rl_hardware.virtual`.
- `rl_hardware.runtime.explore.ExploreStep`: a runtime step that explores with SLAM and the frontier explorer, built
  from a configured start pose and arena size (`ExploreStepParams`, `explore_steering`) rather than a simulator's
  truth. It steps the explorer on a 100 ms grid of its own whatever the runner's period, only on a new scan, with the
  wheels' travel added up between steps; while the drive is halted it does not step; with no scan for
  `scan_timeout_ns` (300 ms) it asks for a stop. It is imported only explicitly: `rl_hardware.runtime` loads no SLAM.
- `rl_hardware.virtual.hardware.SimHardware`: the virtual robot and its `HardwareBundle` (drive, lidar, encoders, sonar
  and LED drivers by name), built from the robot's own `DriveParams` (required) and closed together;
  `rl_hardware.virtual.drivers.robot_drivers`, the sonar and LED drivers by name; `VirtualRobot(clock=)`, a clock
  at time 0 to run on (a `PacedClock` keeps it to the wall clock).
- `rl_hardware.runtime.explore.slam_map` (moved from `rl_hardware.virtual.explore`, now on an `ExploreStep` or a
  `SlamSession`); `rl_hardware.virtual.explore.exploring_params` and `exploring_session` (the SLAM session on a
  `SimHardware`, told a room's start pose and size) and `finished`; `rl_hardware.virtual.cli.explore` (`--explore`'s
  run) and `SonarLines` (a sonar line once every sonar has been read); `rl_hardware.virtual.robot.default_params`,
  `DEFAULT_PARAMS` with a model's wheel base.
- `rl_hardware.led.Pattern.step_at`: the step in force a given time after a pattern started, and how long it has
  left.
- `rl_hardware.linux_gpio.EXIT_SIGNALS`: what `exit_on_signals()` takes by default, SIGTERM and SIGHUP on POSIX (as
  before) and SIGTERM and SIGBREAK (Ctrl-Break) on Windows.

### Changed

- Requires `rl-navigation~=0.3.2` (was `~=0.3.1`): the go-to step and the saved maps use `MapNavigator`,
  `place_refusal` and `SavedMap`, new in `rl-navigation` 0.3.2.
- A robot model may not name a geom or a body `person` or one starting `person_`, the simulated person's
  (`rl_hardware.virtual.world.RESERVED_NAMES`, `RESERVED_PREFIXES`, `PERSON_NAMES`, `PERSON_PREFIXES`).
- `ArecordMicrophone` (and `python -m rl_hardware.voice listen --device`) takes only the ALSA devices `default`,
  `sysdefault`, `hw`, `plughw`, `dmix`, `dsnoop` and `front`, alone or with plain arguments (`plughw:1,0`,
  `plughw:CARD=Device,DEV=0`); a name of your own from `.asoundrc` is now refused. ALSA reads a name as configuration,
  in which its `file` and `tee` plugins write files and run commands.
- `rl_hardware.virtual.cli.run_arbitrated` refuses a caller's source named `"voice"` (ValueError), as it refuses
  `"keys"`, with or without voice, and refuses either name before it uses the hardware. The command line's modes all
  go through its one run (`_drive`); `cli.explore` still runs the explorer from Python, without voice.
- `python -m rl_hardware.virtual` without `--explore` runs on the robot runtime (`cli.run_arbitrated`): the viewer's
  keys go through the command arbiter at a 100 ms tick, read at the next tick, and the arbiter's decisions are printed
  on stdout (Home when not halted prints `keys resume ignored: not halted`); End blinks the LED while the robot drives
  on (with a 250 ms watchdog it stopped for about 0.16 s); a sonar line comes every 300 ms with three sonars and every
  tick with one (it was every 250 ms); a run ends with the drive halted and the LEDs dark, and a run cut by
  `--seconds`, `--explore`'s included, has its world run on to `--seconds`, halted, so a recording still has
  `--seconds` times `--fps` frames. A `--drive-config` whose watchdog is under 200 ms is refused with exit status 2
  in every mode (it stuttered at 100 ms). The demo's timeline moves by up to 20 ms.
- `--explore` lets the arrow keys take the drive from the explorer and hands it back at zero speed and turn, prints
  who has the drive as it changes, and accepts `--keys` (with `--headless`, only with `--seconds`).
  `key_script.play_keys` accepts any object with `put(key)` (compatible).
- `python -m rl_hardware.virtual --explore` runs `ExploreStep` on `SimHardware` with `run_virtual`, told the room's
  start pose and size rather than the robot's true pose. A step that comes late is skipped to the 100 ms grid rather
  than caught up; the keys are read at the next tick; the robot drives on while the LED blinks (it stopped for the
  pattern); one sonar is read a tick, in turn, and a sonar line is printed once all have been read (every 300 ms with
  three; it was every 250 ms); without `--drive-config` it drives on `default_params` of the model, as before.
  Seed 1 now ends `exploration complete at 41.4 s (412 steps)` (was 37.0 s, 368 steps).
- **Breaking:** `python -m rl_hardware.voice listen` runs voice through the command arbiter: `run_robot` at a 50 ms tick
  (`voice.cli.RUN_PARAMS`) with `VoiceSource` as the user of an `ArbiterStep`, and the listener on a thread of its own
  (`main(start_listening=)`, a seam like `start_drive`; `listen_on_a_thread`, `ListeningLike`, `StartListening`). It
  prints the arbiter's decisions (`voice drive accepted: took the drive`, `voice stop accepted: halted`) and, at the
  end, the ticks, the longest tick and the overruns. A move is taken on the next tick, up to 50 ms after it is heard,
  and a lease ends on a tick; `--drive` starts under voice's own stop (`voice stop accepted: halted`, `not started`); a
  "robot resume" heard in a stop's tick is ignored, and voice's resume lifts a halt the arbiter did not order; after
  lost audio a resume counts only once the listener has recovered (1 s heard whole and in time); the final "stop" after
  a partial's halt prints `stop heard again: already halted` with its delay (it printed `stop heard: already halted`),
  and the first of a run of the listener's failures while voice's stop holds prints `<why>: already halted`;
  the stand-in light goes dark as the run ends; `--wav` runs one tick past its clips. A `--drive-config` whose watchdog
  is under 100 ms, two ticks, is refused with status 2, dry run too. The run ends when the listener ends (a microphone
  error exits with 1, after its halt) or the drive's control thread fails; a listener that does not end when asked exits
  with 1. **A hung recogniser now stops the wheels within about 0.3 s**: the listener's watch halts the drive when no
  frame is done for 250 ms, and voice's lease ends at the first tick past it. The drive's watchdog guards the loop, no
  longer the recogniser.
- **Breaking:** `VoiceSettings` and `MAX_LEASE_NS` moved to `rl_hardware.voice.settings`, and `Action` and `VoiceEvent`
  to `rl_hardware.voice.events`.
- `Reader` moved from `rl_hardware.virtual.explore` to `rl_hardware.runtime.hardware`, and `LightsLike` from
  `rl_hardware.voice.dispatcher` to `rl_hardware.led`.
- `EXPLORE_PERIOD_NS`, `MIN_WATCHDOG_NS`, `STOPPING_DISTANCE`, `MAX_TURN_RATE`, `DEFAULT_SCAN_TIMEOUT_NS`,
  `speed_limits` and `check_watchdog` moved from `rl_hardware.runtime.explore` to `rl_hardware.runtime.navigation`,
  which the go-to step shares without loading the exploring step; `check_watchdog`'s message says "a navigation
  step needs a watchdog of at least 200 ms", for `--explore` and `--map` alike. `runtime.explore.Steering` is
  `ExploreSteering`, beside `runtime.steering.Steering`.
- `EXPLORE_PERIOD_NS`, `MIN_WATCHDOG_NS`, `speed_limits`, `check_watchdog` and `Steering` moved from
  `rl_hardware.virtual.explore` to `rl_hardware.runtime.explore`. `check_watchdog`'s message no longer names the
  CLI's sonars.
- `Led.play` and `Led.start` schedule a pattern through `Pattern.step_at`: as before, a step that ended during a
  stall is skipped and the pattern's phase is kept.

### Removed

- `rl_hardware.virtual.explore.Explorer`, `explorer_for` and `slam_steering`, which read the simulator's true pose
  (`--explore` runs the runtime's `ExploreStep`), and `rl_hardware.virtual.cli.CommandSource` with `Teleop.done`.
  `rl_hardware.virtual.explore` no longer imports `rl_navigation.autonomy` or `planning`.
- `rl_hardware.virtual.cli.Teleop`, `run` and `SONAR_PERIOD_NS`, the plain viewer's own loop: every mode runs
  through `cli.run_arbitrated`, with the keys as `rl_hardware.virtual.keys.KeySource`.
- **Breaking:** `rl_hardware.voice.dispatcher`, with `VoiceDispatcher` and its `listen`, the loop that drove, leased
  and lit by itself and fed the drive's watchdog each frame: voice is a source of the command arbiter, and only the
  runner drives (`docs/usage.md`, Voice through the command arbiter). An old import fails. A robot program outside the
  repository migrates from 0.2.0's

  ```python
  from rl_hardware.voice.dispatcher import VoiceDispatcher, VoiceSettings, listen

  voice = VoiceDispatcher(drive, clock, settings, lights=led)
  while running:
      listen(mic, recognizer, voice)  # voice drove, leased and lit by itself
  ```

  to a source of the command arbiter, where only the runner drives:

  ```python
  from rl_hardware.drive import DifferentialDrive
  from rl_hardware.runtime import HardwareBundle, Inbox, RunParams, run_robot
  from rl_hardware.runtime.arbiter import ArbiterStep, Priority
  from rl_hardware.voice.listener import VoiceListener, start_listening
  from rl_hardware.voice.settings import VoiceSettings
  from rl_hardware.voice.source import VoiceSource

  listening = None
  try:
      with DifferentialDrive.on_board(board, left, right, clock, params) as drive:
          drive.start()  # its control thread: the ramp and the watchdog
          inbox = Inbox()
          listener = VoiceListener(drive, clock, settings, post=inbox.post)  # halts on a stop
          source = VoiceSource(settings, light="status", start_halted=True)  # leases, lights
          listening = start_listening(mic, recognizer, listener, reopen=open_mic)  # owns mic
          run_robot(
              ArbiterStep({"voice": (Priority.USER, source)}),
              HardwareBundle(drive=drive, lights={"status": led}),
              RunParams(period_ns=50_000_000),
              clock=clock,  # the drive's and the microphone's
              inbox=inbox,
              until=lambda: not listening.alive,  # at once: its last posts are not drained
          )
      # The drive (then the board) closes first, so the motors stop before the microphone does.
  finally:
      if listening is not None and not listening.stop():
          print("the listener is stuck in its recogniser, its microphone still open")
  if listening is not None and listening.error is not None:
      raise listening.error  # the run ended before a tick drained its ListenFailed
  # What voice did: source.events, VoiceEvents with an Action (rl_hardware.voice.events).
  ```

  `until=lambda: not listening.alive` ends the run on the tick the listener is seen gone, so what it posted last (its
  failure, its `ListenFailed`) is never drained and printed; `python -m rl_hardware.voice listen` ends one tick later
  instead (`voice.cli._ending`), and exits with 1 when `stop()` returns `False`.

  A hung recogniser stops the robot through the listener's watch and the stale lease (above), no longer through the
  drive's watchdog; the watchdog must be at least two of the runner's ticks (`rl_hardware.runtime.check_watchdog`).

### Fixed

- The viewer's Simulation -> Reset (`mj_resetData`) put the virtual robot at the room's corner, the model's own base
  pose, and zeroed its wheel angles, which the encoders read as a backward roll. `VirtualRobot` now makes its start
  pose the model's (`model.qpos0`), and `wheel_angles()` carries on across a reset.
- `rl_hardware.linux_gpio` imports on Windows, and with it `python -m rl_hardware.virtual` and `python -m
  rl_hardware.voice`: `MOTOR_SIGNALS` and `exit_on_signals`' default read SIGHUP and the job-control signals at import,
  which Windows lacks. Both lists now hold the signals the platform has, Windows' SIGBREAK (Ctrl-Break) included.
- `MonotonicClock.sleep_ns` waits its duration as `now_ns` reads it: on Windows with Python 3.12 the clock ticks every
  15.6 ms, and a 20 ms sleep read 15.6 ms. It now sleeps on until the clock has moved on, at most one tick more.

## [0.2.0] - 2026-12-21

### Added

- `python -m rl_hardware.virtual --explore`: SLAM and the frontier explorer drive the virtual robot from its lidar
  and wheel encoders (`rl_hardware.virtual.sensors`: `VirtualLidar`, `VirtualEncoders`;
  `rl_hardware.virtual.explore`: `Explorer`, `explorer_for`, `speed_limits`, `check_watchdog`). `rl_hardware` now
  requires `rl_navigation.autonomy` and `rl_navigation.planning` for `--explore` (already in `rl-navigation`).
- `rl_hardware.virtual.cli.run` takes `source`, the command source (`CommandSource`: the keys' `Teleop` by default),
  and `until_done`.
- With `--explore`, `--record`'s map inset shows SLAM's map as it is built (free white, occupied dark, never seen
  grey) under the robot's true path and pose: `rl_hardware.virtual.recording.Recorder.slam_map`, `map_image` and
  `UNKNOWN_COLOUR`, and `rl_hardware.virtual.explore.slam_map`.
- `VirtualRobot.room_contacts()`: the robot's geoms touching the room's now, the floor left out.
- `rl_hardware.virtual.explore.slam_steering`: the `SlamExplorer` `explorer_for` builds, with `max_steps`.
- `rl_hardware.voice.cli.main` takes `start_drive`, how `listen` starts the drive ticking: its own control thread by
  default (`start_thread`), as before; a test may tick it on a virtual clock instead.
- `python -m rl_hardware.virtual --check-model` prints a note when a wheel joint of the model has no `armature` (the
  exit status stays 0), and the robot model contract recommends one.

### Changed

- Requires `rl-navigation~=0.3.1` (was `~=0.3.0`): `VirtualEncoders` reads its travel through
  `WheelOdometry.noisy`, new in `rl-navigation` 0.3.1.

### Fixed

- The virtual robot's wheels no longer slip on the floor when the drive ramps or reverses: the packaged `robot.xml`
  gives its wheel joints an `armature` of 0.0005 kg m^2. Before, wheel angles and ground travel disagreed by up to
  10 mm in 0.1 s, at accelerations where rubber holds. A drive in the simulation now ends in a slightly different
  place than before. Add `armature` to your own model's wheel joints too.

## [0.1.0] - 2026-12-14

### Added

- `rl_hardware.pin_map` (`Pin`, `PinMap`, `PinError`): a header's pins looked up by header pin, board name or
  kernel name, with what a non-GPIO pin is; `rl_hardware.orin_nano_pins`: the Jetson Orin Nano's 22 GPIO pins and 18
  others as data (from Jetson.GPIO 2.1.13, checked against `gpioinfo` on the robot), `check_board()`, which refuses
  any other board.
- `rl_hardware.linux_gpio`: `GpiodChip`, a `GpioChip` over libgpiod 2.x with edges stamped in the kernel on
  `CLOCK_MONOTONIC`; `MonotonicClock`; `open_chip(label)`; `exit_on_signals()`, which turns SIGTERM and SIGHUP into
  `SystemExit` so a `with` block releases its lines. A line is given back as an input before it is released, every
  line is released on close, on an exception and at exit, and a line another holder has raises `LineBusyError`.
  `gpiod` is imported only when a chip is opened. New extra `gpio` (`gpiod>=2.6`).
- `python -m rl_hardware.gpio_cli list`: the header's pins and what holds them, read-only (it requests no line).
- `rl_hardware.led`: `Led`, an LED on any `OutputLine` (`on`, `off`, `set`, `toggle`, `state`, `active_low`; `close`
  drives the dark level, then releases the line; `Led.on_chip` requests the line dark), and `Pattern` with
  `Pattern.blink(hz, duty)`. `Led.play` runs a pattern against the clock it is given to absolute deadlines, so the
  time a write takes does not add up, and skips steps a stall made late instead of replaying them; `Led.start` and
  `stop` run one on a daemon thread that leaves the LED dark however it ends, and `close` releases the line before
  it raises the thread's error (chained, if another exception is already propagating). Standard library only.
  Brightness (PWM) is not here.
- `rl_hardware.motors`: the `MotorBoard` and `MotorChannel` protocols (a channel takes a signed duty in [-1, 1] and is
  held from `request_channel(index, consumer)` until `release()` or the board's `close()`), `MotorError` and
  `ChannelBusyError`; `rl_hardware.fake_motors`: `FakeMotorBoard`, which records every `DutyWrite(time_ns, channel,
  duty)`, refuses a held channel and a duty outside [-1, 1] or NaN, and stops a motor on release. Standard library
  only.
- `rl_hardware.drive`: `DifferentialDrive` drives two channels from `command(v, omega)` with `DriveParams`
  (`max_wheel_speed`, `max_accel`, `watchdog_ns`, `period_ns`, `odometry`, `dead_zone`, per-side `inverted` and `gain`,
  and per-side `left_dead_zone` and `right_dead_zone` that override `dead_zone`, with a `dead_zones` property; each
  wheel is driven with its own, through `speed_to_duty`'s optional `dead_zone`). The wheel speeds come from
  `rl_navigation.sim.odometry.WheelOdometry` (`wheel_speeds`), scaled down together past `max_wheel_speed` so the
  curvature is kept; `tick()` ramps both wheels by one shared fraction, stops a reversing wheel at 0 for a tick and caps
  its time step at two periods; `halt()` writes 0 at once and ignores commands until `resume()`; the watchdog writes 0
  on the first tick `watchdog_ns` after the last command, without latching. `start()` ticks on a daemon thread;
  `close()`, leaving a `with` block and an `atexit` hook write 0 and release both channels. The watchdog is in-process:
  after `SIGKILL` or a crash only the board's failsafe, or `rl_hardware.motor_guardian` where it runs, stops the motors.
- `rl_hardware.motorplate`: `MotorPlate`, a `MotorBoard` for the Pi-Plates MOTORplate's four DC motors (channels 0-3 are
  its motors 1-4) over SPI with a FRAME line, following the pi-plates library 11.0. Opening checks the address and
  resets the board; the board's acceleration is always 0; SPEED (or STOP for 0) is resent on every write while a motor
  runs; one lock covers each operation; `close()`, a `with` block and an `atexit` hook stop all four motors. The board
  has no failsafe: after `SIGKILL` its motors run until a STOP or RESET, unless `rl_hardware.motor_guardian` runs.
  `rl_hardware.spi` (`SpiDevice`, `SpiError`), `rl_hardware.linux_spi` (`LinuxSpiDevice(bus, cs)`: spidev in mode 0 with
  8-bit words, one `SPI_IOC_MESSAGE(1)` ioctl per transfer, `fcntl` imported when a device is opened),
  `rl_hardware.fake_spi` (`FakeSpiDevice` on a `VirtualClock`) and `rl_hardware.motorplate_device` (`MotorPlateDevice`,
  the plate simulated at its pins). `python -m rl_hardware.motorplate_cli probe|stop [--address 0-7] [--bus 0] [--cs
  1]`: finds the plate (FRAME on header pin 22, `/dev/spidev0.1`) and prints its ID and revisions, or stops all four
  motors. Standard library only; no new dependency or extra (FRAME uses `gpio`).
- `python -m rl_hardware.motorplate_cli spin --channel 0-3 --duty D --seconds S --yes-wheels-lifted [--ramp 0.5]
  [--settle 1.0]`: drives one channel for counting its revolutions, ramping up from rest, settling, then printing
  when to start and stop counting (at most 60 s); `spin --breakaway --duty D [--step 0.01] [--hold 0.5]` steps the
  duty up from 0 until Ctrl-C and prints the breakaway duty. The duty is written every 20 ms and the motor is stopped
  however it ends; it refuses to run without `--yes-wheels-lifted`.
- `python -m rl_hardware.drive_calibration --spins spins.csv --wheel-diameter M`: a desk tool that fits a log of spins
  (`kind,wheel,duty,seconds,revolutions`, `spin` or `breakaway`, revolutions positive the way that moves the robot
  forward) for each wheel's and each duty sign's dead zone and top speed with 95 % intervals, its breakaway and
  whether it is inverted, and prints the `[drive]` lines (`max_wheel_speed`, per-wheel dead zone, inversion and gain).
  It edits no file.
- `rl_hardware.drive_config` (`load_drive_config`, `parse_drive_config`, `DriveConfig`): the robot's drive settings
  from a TOML file kept outside the repository, `[drive]` (`max_wheel_speed`, `max_accel`, `watchdog_ms`,
  `period_ms`; optional dead zones, inversions and gains), `[odometry]` (`wheel_base`, optional `noise_per_metre`)
  and `[motorplate]` (`left_channel`, `right_channel`, optional `address`). The wheels may be on any two different
  channels (the library's five eighths on motors 1 and 2 is their full power on a coarser PWM, not a lower top
  speed), a watchdog must be longer than the period, and a missing, unknown or wrongly typed key is refused by name.
  `wheel_settings`, `drive_settings` and `DriveSettings` (`.toml()`) are the one rule from each wheel's dead zone, top
  speed and inversion to the `[drive]` lines, which `drive_calibration` uses.
- `--simulate` on `python -m rl_hardware.motorplate_cli probe|stop|spin`: the real driver on
  `rl_hardware.motorplate_sim.SimulatedPlate` (a fake chip and SPI device, the simulated plate and simulated wheels,
  `DEFAULT_WHEELS`) instead of the header, touching no pin, SPI device or board check; the first line printed says
  SIMULATED. Real time by default (`rl_hardware.fake_gpio.PacedClock`, a `VirtualClock` held to the wall clock without
  drift), `--fast` without waiting. A simulated `spin` prints a person's count (nearest quarter turn, Gaussian error
  of 0.15 revolutions, `--seed N`), and `spin --breakaway` presses Ctrl-C itself 0.2 s after the wheel starts.
  `--fast` and `--seed` without `--simulate` are refused.
- `python -m rl_hardware.drive_calibration ... --compare-simulated`: after the report, each fitted dead zone and top
  speed beside the simulated truth (within its interval or not), the inversions, and the `[drive]` lines a perfect
  fit would give; only with `--wheel-diameter 0.065`, the simulated wheels'.
- `rl_hardware.wheel_model`: `MotorModel` (also exported by `rl_hardware.virtual`) and `WheelTruth(positive, negative,
  inverted, breakaway_margin)`, a whole wheel with a breakaway above its dead zone and hysteresis once turning
  (`speed(duty, *, turning)`). Standard library only.
- `rl_hardware.line_fit` (`fit_line`, `LineFit` with `at` and `root`, the delta method's interval for the zero crossing,
  `Interval`, `sd_interval`, `varies`): the least-squares line with t intervals, which the calibrations use.
  `rl_hardware.cli_args` (`bounded`, `POSITIVE`): the tools' argparse types.
- `rl_hardware.virtual`: a virtual robot in MuJoCo (extra `virtual`: `mujoco>=4.1`, imported only inside functions, and
  `imageio-ffmpeg>=0.4.0`). `build_world(arena, robot_xml=None)` compiles a packaged two-wheeled base (`robot.xml`, or a
  user's MJCF that follows the model contract in `rl_hardware.virtual.world`'s docstring) inside a navigation `Arena`,
  in the arena's frame; `VirtualRobot` emulates its motor board (`FakeMotorBoard` through a `WheelTruth` per wheel),
  HC-SR04 sonars (`HcSr04Device` with `EchoScene`) and LEDs on one `VirtualClock` that steps the physics and ticks the
  `DifferentialDrive`, so the drivers run on it unchanged. `python -m rl_hardware.virtual` drives it from the keyboard
  in MuJoCo's viewer, or `--headless --seconds N`.
- `rl_hardware.virtual` loads a user's robot model, meshes and CAD exports included: the contract (base, wheels,
  motors, `sonar_*` sites, `led_*` geoms, reserved arena names) is written once, in `rl_hardware.virtual.world`'s
  docstring. `RobotModelError` (a `ValueError`) lists every problem a model has, per stage (names, then the compiled
  model), each naming the element. Wheel geometry comes from the kinematics in the base's frame (wheels may sit under
  fixed bodies); `RobotGeometry.wheel_scale` is `gear * sign(axis . y_base)`, so a reversed axis or a gear other than
  1 drives forward at the commanded speed, and `wheel_angles()` is forward-positive. An LED coloured only by a
  material shows that colour. `VirtualRobot(params=None)` takes the model's own wheel base. NumPy-only checks
  (`wheel_scale`, `axle_problems`, `radius_problem`, `distance_to_axis`, `led_colours`, `planar_pose`) run without
  MuJoCo.
- `python -m rl_hardware.virtual --drive-config ROBOT.toml`: the virtual robot drives with the robot's settings file
  (`rl_hardware.drive_config`); a bad file is refused naming the key. `VirtualRobot(wheels=(left, right))` takes the
  wheels' truth, two `WheelTruth`, by default `believed_wheels(params)`: the wheels the settings describe, with each
  side's dead zone, gain and inversion.
- `python -m rl_hardware.virtual --check-model [--robot-xml F]`: the model's geometry, sonar mounts and LED pins, or
  every problem, without running; a refused model exits 3 (`MODEL_REFUSED_EXIT`) on every path, without a traceback.
  `RobotGeometry.footprint_radius`; with `--robot-xml` the room keeps the footprint clear at the start (`cli.room`),
  and a footprint too big for the room is refused.
- `python -m rl_hardware.virtual --record OUT.mp4 --seconds N [--fps 30] [--size 1280x720]`: renders the virtual
  robot offscreen (no display; on Linux `MUJOCO_GL=egl` unless `MUJOCO_GL` is set) to a new H.264 MP4, refusing an
  existing file; frame k is at k/fps virtual seconds. Each frame has a camera following the robot, MuJoCo's text
  overlay (time, wheel speeds, drive running or halted, LED, latest sonar line, the current key caption) and a map of
  the room with the robot's path and pose. Where no offscreen GL context opens it names `MUJOCO_GL=osmesa` and exits
  with 2. `rl_hardware.virtual.recording` (`Recorder`, `gl_backend`, `LastLine`, `RenderError`) does the rendering,
  with MuJoCo imported inside its functions, and `rl_navigation.video` writes the MP4.
- `--keys FILE`: a key script, `<seconds> <key>[*<count>] ... [# caption]` a line, presses the viewer's keys at set
  virtual times through the same queue as pressed keys, with the viewer, `--headless` or `--record`; a bad line is
  refused, naming it. `--demo` plays the packaged `demo.keys` (every key at least once) with seed 3 for 19.5 s unless
  `--seed` or `--seconds` is given. `rl_hardware.virtual.key_script` (`KEYS`, `KeyEvent`, `parse_key_script`,
  `play_keys`, `demo_script`, `DEMO_SEED`, `DEMO_SECONDS`), standard library only.
- `rl_hardware.audio.microphone` (`Microphone`, `AudioFormat`, `AudioFrame`, `MicrophoneError`, `DEFAULT_FORMAT`):
  the interface a microphone implements, blocking reads of 16-bit PCM frames timed on a clock.
- `rl_hardware.voice`: `speech` (`Transcript`, the `SpeechRecognizer` protocol), `fake_speech`
  (`ScriptedRecognizer`), `intents` (`parse_intent`, `is_stop`, `Stop`, `Resume`, `Move`, `Lights`, `VOCABULARY`,
  `STOP_WORDS`) and `dispatcher` (`VoiceDispatcher`, `VoiceSettings`, `listen`, `MAX_LEASE_NS`): spoken commands to
  a drive and a light, with a stop believed at any confidence, leased moves and a loop that halts when it falls
  behind. Standard library only.
- `DifferentialDrive.halt()` returns whether the call set the halt latch.
- `python -m rl_hardware.voice listen --drive`: voice commands on the MOTORplate's real motors, starting halted;
  `cli.open_board`, `weakens_a_stop`, `WATCHDOG_MS`, `MAX_PERIOD_MS`. `rl_hardware.orin_nano_motorplate`
  (`open_motorplate`, `open_header`): the plate on the Orin Nano's header behind one `with`.
  `DifferentialDrive.duties`: the duties last written. `rl_hardware.motorplate.FRAME_PIN`.
- `rl_hardware.motor_guardian` (`started`, `guarded`, `Guardian`): a second process that resets the MOTORplate and stops
  its motors when the program driving them dies or gives no sign for 0.5 s (it is then killed). `rl_hardware.voice
  listen --drive` always runs with one (`cli.open_guardian`) and drives nothing without it. `MotorPlate`,
  `MotorPlate.on_chip` and `open_motorplate` take `check_address=False`, for stopping a plate whose reply is garbled.
  `motorplate_cli stop` tries for 2 s while something holds the plate.
- `rl_hardware.linux_gpio.MOTOR_SIGNALS` for `exit_on_signals`: SIGINT, SIGTERM, SIGHUP, SIGQUIT (Ctrl-\), SIGTSTP
  (Ctrl-Z), SIGTTIN and SIGTTOU, on which `motorplate_cli` stops its motors. `exit_on_signals` drops further
  signals for `UNWIND_S` (1 s) after one, and leaves a signal the process ignores ignored. `rl_hardware.closing`
  (`run_all`, `Outcome`, `MAX_INTERRUPTS`, `acquire_within`): an interrupted close of `MotorPlate` or
  `DifferentialDrive` still sends every STOP and releases everything, then raises the interrupt.
  `DifferentialDrive.command`, `halt`, `resume` and `close` raise `MotorError` when a motor write has not returned
  within `drive.LOCK_WAIT_S` (0.5 s), so the board's close is reached.
- `rl_hardware.audio.virtual_microphone` (`VirtualMicrophone`, `NoiseSource`, `MotorNoise`) and `rl_hardware.audio.pcm`
  (`samples`, `to_float`, `to_pcm`, `tone`, `white_noise`, `mix`), NumPy: a microphone on any clock that plays clips on
  a timeline with noise, exact sample times and counted drops; motor noise that follows the wheels (placeholder gains).
  `VirtualRobot.wheel_rim_speeds()` and `VirtualRobot.spawn_rng()`; `rl_hardware.values.check_non_negative`.
- `rl_hardware.audio.arecord_microphone` (`ArecordMicrophone`, `CaptureDevice`, `list_capture_devices`,
  `parse_capture_devices`): a `Microphone` over ALSA's `arecord` (Linux), with capture times that look at most one
  period fresher than they are, overruns counted as `dropped`, and a wrong-rate device refused. `rl_hardware.audio.wav`
  (`read_wav`, `write_wav`, `play_wav`, `Playable`) and `rl_hardware.audio.resample` (`resample`), and
  `rl_hardware.audio.pcm.one_channel`.
- `rl_hardware.voice.vosk_recognizer` (`VoskRecognizer`, `open_vosk`, `grammar_json`), behind the `voice` extra
  (`vosk>=0.3.45`, Linux only): Vosk speech recognition restricted to the grammar, loaded from a path only. `python -m
  rl_hardware.voice devices | transcribe | listen` (`listen` without `--drive` is a dry run on a fake motor board).
  `VoiceSettings(stop_words=...)` and `VoiceSettings.intent_of`; `Transcript.speech_end_ns`; `intents.grammar_words`,
  `COMMAND_WORDS`, `UNKNOWN_WORD`. `cli_args.INTERRUPTED`.
- `rl_hardware.values` (`is_number`, `is_whole`, `check_positive`, `check_positive_int`): the number checks the
  drive, LED, motor plate and drive config share.
- `python -m rl_hardware.gpio_cli blink --pin N --hz H [--duty D] [--seconds S] [--active-low]`: blinks an LED on
  one header pin; there is no default pin, it checks the board and refuses a non-GPIO pin or a line something holds,
  and Ctrl-C, SIGTERM and SIGHUP leave the LED dark and the line released.
- First release. It requires `rl-navigation` (for `rl_navigation.sim`, `rl_navigation.stats` and `rl_navigation.video`),
  and `rl-navigation` does not import it.
- `rl_hardware`: a GPIO interface (`gpio`: `Clock`, `OutputLine`, `InputLine`, `GpioChip`,
  `Edge`, `EdgeEvent`, `GpioError`, `LineBusyError`), a fake backend on a virtual clock (`fake_gpio`:
  `VirtualClock`, `FakeChip`, `TimestampModel`) and an HC-SR04 simulated at its pins (`hcsr04_device`:
  `HcSr04Device`, `ScriptedEcho`, `EchoScene`). `gpio` and `fake_gpio` use the standard library only.
- `rl_hardware.range_finder` (`RangeFinder`, `Reading`, `Status`, `classify`) and
  `rl_hardware.fake_range_finder.FakeRangeFinder`: the interface a range sensor's users depend on, and a
  scripted stand-in. `rl_hardware.hcsr04`: `HcSr04` and `HcSr04Settings`, a `RangeFinder` driver for one
  HC-SR04 whose readings follow `RangeSensor`'s contract (`max_range` when lost, `min_range` when too close).
- `rl_hardware.calibration`: a desk tool and `python -m rl_hardware.calibration` that fit an
  HC-SR04's scale, offset, noise and dropout from a log of pings with 95 % intervals (`log_pings`, `write_log`,
  `read_log`, `calibrate`, `render_report`).
