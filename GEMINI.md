# Instruction Manual for Antigravity CLI (GEMINI.md)

Welcome, AI coding assistant! To operate efficiently in this codebase, minimize token costs, and maintain code quality,
you **must** adhere strictly to the guidelines and standards defined in this document and in
[CONTRIBUTING.md](CONTRIBUTING.md).

---

## 1. Token & Quota Optimization Guidelines

To optimize token usage and context window limits:

* **Targeted File Reads**: Do not view entire files if you only need a specific section. Use `view_file` with precise
  `StartLine` and `EndLine` parameters to read only the lines of interest.
* **Precise Edits**: Never replace entire files. Always use `replace_file_content` for single contiguous edits and
  `multi_replace_file_content` for non-contiguous changes.
* **Narrow Replacement Scopes**: Make your target content blocks in replacement chunks as concise as possible while
  remaining unique.
* **No Redundant Directory Listing**: Avoid recursive or full-directory listing unless looking for a missing file. Use
  `grep_search` to target filenames or symbol occurrences directly.
* **Model Choices**:
  * For writing unit tests, running builds, debugging compile errors, or simple refactoring tasks, utilize cheaper
    models (e.g., `gemini-3.1-flash-lite` or similar).
  * Always do a planning phase first to think of the overall architecture and design before starting to implement code.
  * Only escalate to larger, more expensive reasoning models (e.g., `gemini-3.5-flash` / `gemini-3.5-pro` equivalents)
    for complex architectural refactoring or prompt engineering tasks.

---

## 2. Codebase Directory Layout

* **`packages/rl-core/src/rl_core/`**: Algorithm-agnostic reinforcement learning framework.
  * `rl_core/agents/`: Base agent interfaces (`BaseAgent`, `ActorCriticBase`, `ContinuousActorCriticBase`),
    discrete agents (`RandomAgent`, `ReinforceAgent`, `ActorCriticAgent`, `PPOAgent`, `DQNAgent`),
    continuous agents (`ContinuousRandomAgent`, `ContinuousActorCriticAgent`, `ContinuousPPOAgent`, `DDPGAgent`,
    `TD3Agent`, `SACAgent`) and their replay-buffer base `OffPolicyAgent` (`off_policy.py`), the optional
    PyTorch backends of the last three (`torch_ddpg_agent.py`, `torch_td3_agent.py`, `torch_sac_agent.py`, on
    `TorchOffPolicyAgent` in `torch_off_policy.py`),
    `ReplayBuffer`, and the shared `mlp.py` (multi-layer networks), `bounds.py` (action bounds), `softmax.py`
    (the discrete policies' numerically stable softmax), `exploration_noise.py` (DDPG's Gaussian and
    Ornstein-Uhlenbeck noise), `observation_normalizer.py` (running observation statistics and `standardize`)
    and `inference.py` (`InferencePolicy`, the frozen greedy network that `BaseAgent.inference_policy()` returns
    for export).
  * `rl_core/export/`: `export.py`'s back end: the C header writer (`c_header.py`), the ONNX model writer and its
    onnxruntime check (`onnx_model.py`, the only module importing onnx), the JSON weights and their check
    (`json_weights.py`, format in docs/json-weights.md; `float32.py` refuses a weight float32 cannot hold and splits a
    mean into two), the comparison with NumPy and the C compile-and-compare check (`verify.py`), and the greedy rollout
    they are checked on (`rollout.py`).
  * `rl_core/environments/`: `BaseEnvWrapper`, the base of every challenge's environment wrapper (seeding,
    observation noise, episode statistics, `wrap_env`, and the checks of the shared noise settings `obs_noise_std`,
    `action_noise_std` and `action_noise_prob`), `checked_range` for one domain randomization range, and
    `checked_randomization` with `ParameterBounds` and `POSITIVE`, which checks a whole randomization mapping against
    a table of each parameter's bounds. `line_process.py`: `JsonLineProcess`, a simulator run as a child process that
    answers JSON lines (docs/external-challenges.md, "A simulator in its own process").
  * `rl_core/training/`: Training pipeline orchestration (`trainer.py`), the checkpoint's trainer file
    (`checkpoints.py`), curriculum scheduling of the training environment's noise and randomization
    (`curriculum.py`), the pools that step the `training.num_envs` environments in lockstep, inline or in threads
    (`training.env_pool`, `parallel.py`).
  * `rl_core/robustness.py`: The robustness benchmark's perturbations and greedy rows, beside `rl_core/seeding.py`:
    it imports both the training package and the challenges, which import training.
  * `rl_core/utils/`: Configuration parsing (`config.py`) and the strict readers for integer and boolean
    settings that agents, trainer and environments share (`config_values.py`), structured logging (`logger.py`),
    video recording (`video.py`), the plot functions (`visualization.py`, re-exported by the package; matplotlib is
    rl-core's optional `plot` extra, imported only on a plot function's first call, so a run without plots never
    loads it and runs without it), and the rolling average behind solve numbers and plots (`smoothing.py`).
* **`packages/rl-challenges/src/rl_cartpole/`**: CartPole-v1 discrete balance control challenge.
  * `rl_cartpole/environments/`: Gymnasium wrapper implementations, observation/action noise injections,
    domain randomization configurations, and vectorized environment factories.
  * `rl_cartpole/benchmark.py`: CartPole benchmark challenge implementation.
* **`packages/rl-challenges/src/rl_pendulum/`**: Pendulum-v1 continuous torque control challenge.
  * `rl_pendulum/environments/`: Pendulum wrappers, observation/action noise, domain
    randomization, and vectorization.
  * `rl_pendulum/benchmark.py`: Pendulum benchmark challenge implementation.
* **`packages/rl-challenges/src/rl_acrobot/`**: Acrobot-v1 discrete swing-up challenge.
  * `rl_acrobot/environments/`: Acrobot wrapper (observation noise only) and its factories.
  * `rl_acrobot/benchmark.py`: Acrobot benchmark challenge implementation.
* **`packages/rl-challenges/src/rl_mountaincar/`**: MountainCar-v0 (discrete) and MountainCarContinuous-v0 exploration
  challenges.
  * `rl_mountaincar/environments/`: mountain car wrapper (observation noise only), shared by both ids, and a
    factory for each.
  * `rl_mountaincar/benchmark.py`: both MountainCar benchmark challenge implementations.
* **`packages/rl-challenges/src/rl_lunarlander/`**: LunarLander-v3 (discrete) and LunarLanderContinuous-v3 challenges,
  which need Box2D (the `box2d` extra, built by `./setup.sh`; docs/usage.md, LunarLander (Box2D)).
  * `rl_lunarlander/environments/`: lunar lander wrapper (observation noise only), shared by both ids, and a
    factory for each.
  * `rl_lunarlander/benchmark.py`: both LunarLander benchmark challenge implementations.
* **`packages/rl-challenges/src/rl_bipedalwalker/`**: BipedalWalker-v3 four-joint walking challenge (random, SAC and
  TD3), which needs Box2D as LunarLander does.
  * `rl_bipedalwalker/environments/`: bipedal walker wrapper (observation noise only) and its factory.
  * `rl_bipedalwalker/benchmark.py`: BipedalWalker benchmark challenge implementation.
* **`packages/rl-challenges/src/rl_invertedpendulum/`**: InvertedPendulum-v5 and InvertedDoublePendulum-v5 cart-pole
  balancing challenges in MuJoCo (random, SAC and TD3), which need the `mujoco` extra.
  * `rl_invertedpendulum/environments/`: inverted pendulum wrapper, single and double (observation noise only), and
    their factories.
  * `rl_invertedpendulum/benchmark.py`: both inverted pendulum benchmark challenge implementations.
* **`packages/rl-challenges/src/rl_hopper/`**: Hopper-v5 one-legged hopping challenge in MuJoCo (random, SAC and TD3,
  the learners on the PyTorch backend), which needs the `mujoco` extra.
  * `rl_hopper/environments/`: hopper wrapper (observation noise only) and its factory.
  * `rl_hopper/benchmark.py`: Hopper benchmark challenge implementation.
* **`packages/rl-challenges/src/rl_halfcheetah/`**: HalfCheetah-v5 two-legged running challenge in MuJoCo (random, SAC
  and TD3, the learners on the PyTorch backend), which needs the `mujoco` extra.
  * `rl_halfcheetah/environments/`: half cheetah wrapper (observation noise only) and its factory.
  * `rl_halfcheetah/benchmark.py`: HalfCheetah benchmark challenge implementation.
* **`packages/rl-challenges/src/rl_reacher/`**: Reacher-v5 two-joint arm reaching challenge in MuJoCo (random, SAC and
  TD3, the learners in NumPy), which needs the `mujoco` extra.
  * `rl_reacher/environments/`: reacher wrapper (observation noise only) and its factory.
  * `rl_reacher/benchmark.py`: Reacher benchmark challenge implementation.
* **`packages/rl-challenges/src/rl_taxi/`**: Taxi-v4 pickup-and-delivery challenge (random, PPO and DQN), whose
  environment reports `info["action_mask"]`; each config has a twin without the mask (`configs/taxi_*_unmasked.yaml`).
  * `rl_taxi/environments/`: taxi wrapper (the state as a one-hot, observation noise, the `action_mask` switch) and
    its factories.
  * `rl_taxi/benchmark.py`: Taxi benchmark challenge implementation.
* **`packages/rl-navigation/src/rl_navigation/`**: Navigation-v0 (discrete) and NavigationContinuous-v0 range-sensor
  navigation challenges (Phase 8); `__init__.py` imports nothing, so each layer below can be imported without the ones
  above it.
  * `rl_navigation/sim/`: the simulator, NumPy and the standard library only (never Gymnasium or `rl_core`):
    `geometry.py` (arena, batched ray casting, swept-disc collision, occupancy grid), `kinematics.py` (unicycle),
    `sensors.py` (range sensors with `mount_origins` and `ray_angles`, `hc_sr04`, `hc_sr04_physical` and `lidar`
    presets, and `usable_readings`), `odometry.py` (`WheelOdometry`: noisy left and
    right wheel travel), `layouts.py` (random layouts with a reachable goal), `world.py` (`World`: pose, motion
    with wheel slip, collision, goal, sensors), `render.py` (the arena as an RGB array, and the overlay painters
    `paint_points`, `paint_path` and `paint_pose`), `ultrasound.py` (the physics of an ultrasonic burst:
    speed of sound, absorption, directivity, `TransducerModel`, `HC_SR04_MODEL`), `echoes.py` (specular echoes
    and `ping`, read by `hc_sr04_physical`) and `streams.py` (`LAYOUT_STREAM`, `WORLD_STREAM`, `ENCODER_STREAM`: the
    seeded runs' named random streams, shared by the comparisons and `rl_ros.sim_robot`).
  * `packages/rl-hardware/src/rl_hardware/` (the distribution `rl-hardware`, which requires `rl-navigation`; moved out
    of `rl_navigation.hardware` before any release): code against a robot's pins and motor boards, tested on fakes
    (`gpio`, `fake_gpio`, `range_finder`, `fake_range_finder`, `pin_map`, `orin_nano_pins`, `led`, `motors`,
    `fake_motors`, `spi`, `fake_spi`, `linux_spi`, `motorplate`, `motorplate_device`, `motorplate_sim` and
    `wheel_model`, with the `audio` and `voice` subpackages but for `audio/pcm.py`,
    `audio/virtual_microphone.py`, `audio/wav.py`, `audio/resample.py` and `audio/clips.py` (NumPy), `voice/cli.py`
    (NumPy), `voice/source.py` (the runtime's contract, NumPy) and `voice/vosk_recognizer.py` (vosk, the `voice` extra,
    imported when a model is opened), are standard library only;
    `linux_gpio` is the libgpiod backend (`GpiodChip`; gpiod, the `gpio` extra, is imported when a chip is opened),
    `gpio_cli` a pin lister and LED blinker and `motorplate_cli` the MOTORplate's probe, stop and wheels-lifted
    spin; the device, driver and drive also use `sim`, the device NumPy; nothing in `rl_navigation` imports it):
    `gpio.py` (the protocols and edge types), `fake_gpio.py` (`VirtualClock`, `PacedClock`, `FakeChip`,
    `TimestampModel`), `range_finder.py`
    (the `RangeFinder` protocol that code consuming ranges depends on, `Reading`, `Status` and `classify`, the
    reading-contract rule), `fake_range_finder.py` (`FakeRangeFinder`, a scripted `RangeFinder`),
    `hcsr04_device.py` (`HcSr04Device`, an HC-SR04 at its pins, with `ScriptedEcho` and `EchoScene`),
    `hcsr04.py` (`HcSr04`, the `RangeFinder` driver for one module, with `HcSr04Settings`),
    `calibration.py` (a desk tool, run with `python -m rl_hardware.calibration`, that fits a log of
    pings for dropout, scale, offset and noise), `line_fit.py` (the least-squares line with t intervals both
    calibrations fit, `fit_line`, `LineFit.at`, `LineFit.root`; it uses `rl_navigation.stats`),
    `drive_calibration.py` (a desk tool, run with `python -m rl_hardware.drive_calibration --spins spins.csv
    --wheel-diameter M`, that fits each lifted wheel's spins for its dead zone, top speed and direction and prints the
    `[drive]` settings; `--compare-simulated` puts a rehearsal's fit beside the simulated truth), `drive_config.py`
    (`load_drive_config`: the robot's drive settings TOML, `[drive]`, `[odometry]` and `[motorplate]`, kept outside
    the repository; `drive_settings`, the rule from each wheel's dead zone and top speed to the `[drive]` lines),
    `wheel_model.py` (`MotorModel` and `WheelTruth`: a wheel's speed for a duty, with a breakaway and inversion),
    `cli_args.py` (`bounded`, `POSITIVE`: the tools' argparse types), `values.py` (`is_number`, `is_whole`,
    `check_positive`, `check_positive_int`, `check_non_negative`: the setting checks the modules share), `motors.py`
    (the `MotorBoard` and `MotorChannel` protocols: a channel takes a signed duty in [-1, 1]; `Commands` and
    `DriveLike`, what a command source needs of a drive; `Halts`, halt only), `audio/microphone.py` (the
    `Microphone` protocol,
    `AudioFormat`, `AudioFrame`), `audio/pcm.py` (PCM to and from float samples, test signals),
    `audio/virtual_microphone.py` (`VirtualMicrophone`: clips on a timeline plus a `NoiseSource`, read on a clock;
    `MotorNoise`, placeholder gains), `audio/arecord_microphone.py` (`ArecordMicrophone`, the real microphone:
    ALSA's `arecord` as a child process, with lost audio and capture times; `list_capture_devices`), `audio/wav.py`
    (`read_wav`, `write_wav`, `play_wav`), `audio/resample.py` (`resample`, windowed sinc), `audio/speaker.py` (the
    `Speaker` protocol, `Clip`, `SpeakerError`, `SoundLog`), `audio/clips.py` (`clip_from_samples`, `load_clip`,
    `tone_clip`), `audio/fake_speaker.py` (`FakeSpeaker`, which records each clip on a clock), `audio/aplay_speaker.py`
    (`AplaySpeaker`, the real speaker: ALSA's `aplay` as a child process per clip), `audio/alsa.py` (what `arecord` and
    `aplay` share), `voice/` (`speech.py`, the `SpeechRecognizer` seam and `Transcript`;
    `fake_speech.py`,
    `ScriptedRecognizer`; `intents.py`, the grammar and `grammar_words`, with the task intents `GoTo` and `Explore`
    only when a task list's places are given; `settings.py`, `VoiceSettings` (stop words and places too, the
    `vocabulary`, and the intent of a transcript, with a stop that does not depend on the model), `MAX_LEASE_NS`,
    `place_name_problem` and `place_problems`;
    `events.py`, `VoiceHalt`, `VoiceFault`, `Heard`, `Listened` and `ListenFailed`, and `Action` and `VoiceEvent`;
    `listener.py`, `VoiceListener`,
    `listen`, `start_listening` and `Listening`, `listening_world` and `listening_clock`, the listen side for the
    command arbiter; `source.py`, `VoiceSource`, voice as the arbiter's user source;
    `vosk_recognizer.py`, `VoskRecognizer` and `open_vosk`, Vosk behind the seam; `cli.py`, `python -m
    rl_hardware.voice`: `devices`, `transcribe`, and `listen`, voice through the arbiter on `run_robot`, a dry run
    on a fake motor board or, with `--drive`, the MOTORplate), `fake_motors.py` (`FakeMotorBoard`, which records
    every duty written), `drive.py`
    (`DifferentialDrive` and `DriveParams`: `(v, omega)` to two
    duties with a ramp, a latched halt and a watchdog; it also uses `sim`'s `WheelOdometry`), `spi.py` (the `SpiDevice`
    protocol and `SpiError`), `linux_spi.py` (`LinuxSpiDevice`, `/dev/spidev<bus>.<cs>` through one ioctl per
    transfer; `fcntl` is imported when a device is opened), `fake_spi.py` (`FakeSpiDevice` on a `VirtualClock`),
    `motorplate.py` (`MotorPlate`, the Pi-Plates MOTORplate as a `MotorBoard` over SPI and a FRAME line; the board has
    no failsafe), `motorplate_device.py` (`MotorPlateDevice`, the plate simulated at its pins), `motorplate_sim.py`
    (`SimulatedPlate`: that plate with simulated wheels, `DEFAULT_WHEELS`, for rehearsing the calibration),
    `orin_nano_motorplate.py` (`open_motorplate`, the plate opened on the Jetson's header), `motor_guardian.py`
    (`started`, `guarded`: a second process that stops the plate's motors when the one driving them dies or freezes;
    tests give it a command and a plate of their own, `tests/guardian_robot.py`, never the real ones) and
    `motorplate_cli.py` (`python -m rl_hardware.motorplate_cli probe|stop|spin [--simulate [--fast]]`, run as a
    module, imported by nothing). The `runtime/` subpackage is the robot runtime, one step function for the virtual
    robot and the robot (NumPy and `rl_hardware` only, never SLAM, a planner or `virtual/`): `contract.py`
    (`Sensors`, `Outputs`, the `RobotStep` protocol and `Inbox`, events from other threads), `hardware.py`
    (`HardwareBundle`, a robot's parts with only `drive` required, detectors by name among them; `Reader`,
    `ScanReader`, `Actuator`, `Ticked`, `Stoppable`),
    `lights.py` (`PatternPlayer`: a light's pattern advanced each tick, without blocking), `sound.py`
    (`SoundPlayer`: a speaker's clips advanced each tick, when it sounded logged, its failures counted) and `runner.py`
    (`run_virtual` on a virtual world, `run_robot` on the wall clock with `MOTOR_SIGNALS` turned into an exit;
    `RunParams`, `next_deadline`, `Overrun`, `RunReport`: missed deadlines skipped, the drive halted, the actuators that
    can stop stopped, the speaker silent and the lights dark on every exit; `check_watchdog`, a drive watchdog of at
    least two periods); `arbiter.py`
    (`ArbiterStep`, `Arbiter`, `Priority`, `Decision`, `Outcome`, `decision_line`: several step sources on one drive,
    stop > reflex > user > autonomy, every refusal recorded with its reason); `events.py` (`AtStart`, `ExploreAgain`:
    the robot back at its start, explore again, standard library only); `executive.py` (`Executive`, `Task`, `TaskEnd`,
    `TaskResult`, `TaskReport`, `EventTask`, `Append`, `Replace`, `Refused`, `Refusal`, `task_line`, `refusal_line`: a
    list of tasks run in order over one step, each timed on running time and reported, a safe state after a failure,
    tasks appended or the running one replaced as the run goes, by an event's order too, and refusals recorded);
    `explore.py` (`SlamSession`, `ExploreTask`, `exploring_events`, `explore_order`, `slam_leg`, `slam_legs`,
    `ExploreStep`, `ExploreStepParams`, `explore_steering`, `slam_map`, `save_exploration_map`, `parse_place`,
    `parse_leg`: one SLAM for a whole run from a configured start pose and arena on its own 100 ms grid, which explores
    and then goes to poses on its map, re-anchors at the start on a Reset, and saves its map with named places, each
    checked before it is written), `steering.py`
    (`SteeringStep`: a steering loop stepped on its own grid, never while the drive is halted, whose halted ticks a
    `perceive` may map), `navigation.py` (`navigation_params`, `speed_limits`, `check_watchdog`, `EXPLORE_PERIOD_NS`:
    the settings the navigation steps share), `localize.py` (`go_to_session`, `MapSession`, `GoToTask`,
    `go_to_order`, `LocalizeStepParams`, `load_saved_map`: a step that localizes with `MapNavigator` on a saved map,
    and the legs of a route over it) and `follow.py` (`FollowParams`, `TargetTracker`, `TrackState`,
    `follow_command`, `FollowingStep`, `FollowTask`, `IdleBody`: following a person a camera sees, imported only
    explicitly, NumPy and `rl_navigation.sim` only); the `perception/` subpackage holds `detection.py` (`Detection`,
    `DetectionReader`: what a camera's detector reports, read by the runner into `Sensors.detections`; standard
    library only);
    `explore.py`, `localize.py` and `navigation.py` are imported only explicitly, the navigation-task modules of
    `rl_hardware`, which may import `rl_navigation.autonomy`, `planning` and `mapping.saved_map`. The
    `virtual/` subpackage is the virtual robot (MuJoCo, the `virtual` extra, imported only inside its functions):
    `robot.xml`
    (the packaged two-wheeled base, package data), `world.py` (the robot model contract in its docstring;
    `build_world`: the robot and a `sim` `Arena` as one MuJoCo model, refusing a model that breaks the contract with a
    `RobotModelError`; `robot_geometry`), `robot.py` (`VirtualRobot`:
    the fake board, chip and drive on one `VirtualClock` that also steps the physics, with
    two `wheel_model.WheelTruth`, by default `believed_wheels(params)`; `reset_to_start`, and `on_reset` called after a
    reset), `key_script.py` (`parse_key_script`, `play_keys`, `KEYS`, `EXPLORE_KEY`: keys at set virtual times and
    `reset`, standard library only) with `demo.keys` (the
    `--demo` script, package data), `recording.py` (`Recorder`, `gl_backend`: offscreen frames with a caption, the
    robot's state and a map inset, for `--record`; it also uses `rl_navigation.video`), `sensors.py` (`VirtualLidar`,
    `VirtualEncoders`: the lidar scan and the wheels' travel, read as on the robot; `VirtualPersonSensor`,
    `CameraSettings`: a camera with a person detector, for `--follow`), `person.py` (`WalkingPerson`,
    `StartsTheWalk`, `route_problem`, `person_stream`, `PersonWatch`, `band`: the simulated person, the task wrapper
    that starts its walk with the follow, its route check, its camera's noise stream and the follow's measure),
    `drivers.py` (`robot_drivers`:
    the robot code's sonar and LED drivers on the virtual chip, by name), `hardware.py` (`SimHardware`: the virtual
    robot and its runtime `HardwareBundle`, from the robot's own `DriveParams`), `keys.py` (`KeySource`,
    `KeyTarget`: the viewer's keys as a command source for the arbiter), `explore.py` (`exploring_session`,
    `finished`: `--explore` runs the runtime's `SlamSession` on `SimHardware`, told the room's start and size, behind
    the arbiter with the viewer's keys), `localize.py` (`going_to`, `localize_stream`, `route_refusal`, `outcome`:
    `--map --go-to` runs a route, the runtime's `MapSession` and one `GoToTask` per place under the task executive, on
    `SimHardware` on a noise stream of its own), `voice.py` (`parse_voice_script`, `speaking`, `VoiceLines`,
    `ends_on_a_stop`, `voice_tasks`: a voice script's phrases through a scripted recogniser, the listener in the
    runner's wait and `VoiceSource` behind the arbiter, for `--voice`, and voice's tasks handed to the executive),
    `launch.py` (`launch_robot`, `Assembly`, `Show`: a robot's own step and parts, put together in its own repository,
    in the viewer, headless or recorded; `room`, `run_session`, `run_timed`, `SonarLines` and the posters of keys and
    resets, which it shares with `cli.py`) and `cli.py` with `__main__.py` (`python -m rl_hardware.virtual`:
    keyboard driving in MuJoCo's viewer, every mode on the runtime with the keys as the arbiter's user through
    `run_arbitrated`, `--headless --seconds S`, `--keys FILE`, `--demo`, or `--record OUT.mp4 --seconds S` to an MP4
    with no display; `--robot-xml FILE` for another robot model, `--drive-config FILE` for a robot's drive settings,
    `--check-model` to print what the drivers will find in it, `--explore` to explore the room on the lidar, the arrow
    keys taking over until both are back at zero, Reset re-anchoring SLAM at the start and Insert exploring again,
    headless until the exploration ends without `--seconds`, `--place NAME=X,Y[,THETA]` (or `NAME=here` with
    `--save-map FILE.npz`), `--go-to X,Y[,THETA]|start|NAME` after exploring, and `--map FILE.npz
    --go-to NAME [--go-to NAME ...] [--start-error DX,DY,DTHETA]` to go to saved places in turn in a later session, and
    `--voice FILE` to speak a voice script to it in any mode, voice a user source after the keys, whose "robot go to
    NAME", "robot go home" and "robot explore" replace the running task with `--explore` or `--map`, and `--follow
    --person X,Y [--person X,Y ...] [--person-speed M/S]` to follow a simulated person on a camera, alone or after
    `--explore`'s tasks).
  * `packages/rl-ros/src/rl_ros/` (the distribution `rl-ros`, which requires `rl-navigation`): the ROS 2 nodes'
    logic in plain Python, tested without ROS: `messages.py` (float64 dataclasses shaped like the messages: `Scan`,
    `Odom`, `Goal`, `GridCells`), `convert.py` (scan to `RangeSensor` and readings, odometry to wheel travel and
    `OdomIntegrator` back, grid cells, quaternions, SE(2) `compose` and `invert`), `navigator_core.py`
    (`NavigatorCore`: odometry paired with each scan by its stamp, the watchdog, navigate or explore mode over
    `rl_navigation.autonomy`) and `sim_robot.py` (`SimRobot`: the simulator as the robot). NumPy and the robot side
    of `rl_navigation` only; rclpy and the message packages come from apt (ROS 2 Jazzy), never pip, and only
    `nodes/` imports them: `navigator.py` and `sim_bridge.py` (the rclpy nodes), `conversions.py` (messages to and
    from `messages.py`), `parameters.py` (a dataclass's fields as ROS parameters) and `spin.py` (`run`: spin until
    SIGINT or SIGTERM, then a zero command). The ament package `ros2/rl_ros_bringup` installs their entry points,
    `sim.launch.py` and the configs (TESTING.md ROS-1).
  * `rl_navigation/stats.py`: the shared statistics, standard library only: `chi2_quantile`, `t_quantile` and
    `wilson_interval` (with `Z95`), used by `estimation`, `slam`, `planning_comparison` and
    `exploration_comparison`.
  * `rl_navigation/estimation/`: pose estimation on a known map for the robot's own program, NumPy, `rl_navigation.sim`
    and `rl_navigation.stats` only (never Gymnasium, `gym_env` or `rl_core`): `maps.py` (the `RangeMap` and
    `ParticleMap` protocols and `SensorMap`), `kalman.py` (the Kalman update in Joseph form), `ekf.py` (`EkfLocalizer`,
    iterated EKF localization, `predict_pose`), `mcl.py` (`MclLocalizer`, augmented Monte Carlo localization),
    `evaluation.py` (`run_trial`, `summarize` and `summarize_localization`: seeded trials of either filter against the
    true pose, with an optional kidnapping), `averages.py` (`mean_or_nan` and `median_or_nan`, the NaN-on-empty mean and
    median of the evaluation tools; `sign_test_p`, `mcnemar_p` and `sliding_means`, which the planning and exploration
    comparisons share), the `comparison/` package (the EKF against MCL on the same seeds:
    `instrumentation.py`, `records.py`, `metrics.py`, `runner.py`, `report.py` and `cli.py`, all re-exported by its
    `__init__.py`; a Markdown report and the `python -m rl_navigation.estimation.comparison` command; not imported by
    the package), `runs.py` (`record_run`, `MappingRun`: the seeded wander with no filter, whose scans and true poses
    the mapping and SLAM desk tools read; not imported by the package) and `recording.py` (snapshots of the EKF and MCL
    on one seeded trial and the frames painted from them; not imported by the package). No environment or benchmark
    challenge uses it.
  * `rl_navigation/mapping/`: occupancy-grid mapping with known poses, a peer of `estimation`: `beams.py`
    (`traverse_cells`, the exact vectorised cell traversal, `endpoint_visits`, the inverse sensor model's free and
    occupied cells, and `sensor_rays`), `grid.py` (`OccupancyGrid`, the log-odds grid, and `LogOddsModel` with the
    `LIDAR_LOG_ODDS` and `HC_SR04_LOG_ODDS` presets) and `fields.py` (`distance_field`, `DistanceField`: the distance
    to the nearest occupied cell, sampled bilinearly with its gradient, and `DistanceField.updated`, which patches it
    around changed cells) import NumPy and `rl_navigation.sim` only, as
    do `likelihood_field.py` (`FrozenGridMap`, a grid MCL localizes on) and `saved_map.py` (`SavedMap`, a map saved
    to `.npz` for a later session, and `place_problem`, why a robot cannot be sent to a place on it);
    `evaluation.py` (`build_map`, `map_from_poses`, `score_map`, `score_cells`, `dilate`, `map_trial`,
    `summarize_maps`, and a re-export of `record_run`: seeded runs on `run_trial`'s trajectory scored against the
    true map; `SCORE_RESOLUTION`, `subdivision` and `refine` score a finer map by area on the 5 cm grid) is a desk
    tool, the one module that imports `estimation`, and the package does not import it.
  * `rl_navigation/slam/`: simultaneous localization and mapping, a layer above `estimation`: `features.py`
    (`FeatureSettings`, `CircleFeature`, `scan_points`, `segment_scan`, `fit_circle`, `extract_circles`: circles fitted
    to the segments of a lidar scan, the landmarks) and `ekf_slam.py` (`SlamSettings`, `SlamUpdate`, `EkfSlam`, and the
    Jacobians `fej_motion_jacobian`, `landmark_measurement`, `initialize_landmark`, the association `associate_ml` and
    EKF2's gauge-free `second_order_covariance`: landmark EKF-SLAM with first-estimate Jacobians) and
    `scan_matching.py` (`ScanMatchSettings`, `match_points`, `match_scan`, `match_residuals`, `ScanMatch` and
    `ScanMatchingSlam`: lidar scan-to-map matching on the grid's distance field, and a front end that keeps one pose and
    the grid by it) and `frames.py` (`BOUNDS_MARGIN`, `arena_bounds`, `arena_frame`: the SLAM grid on the arena grown
    by 1 m) import NumPy, `rl_navigation.sim` and the `estimation` and `mapping` cores;
    `feature_evaluation.py` (`feature_trial`, `summarize_features`: `TESTING.md` `CIRC-1` and `CIRC-2`),
    `evaluation.py` (`slam_trial`, `SlamFactory`, `align_se2`, `score_landmarks`, `loop_closures`,
    `summarize_slam`, `collapsed`: `TESTING.md` `SLAM-1` and `SLAM-3`) and `scan_evaluation.py` (`scan1_trials`,
    `scan_slam_trial`, `summarize_scan1`, `summarize_scan_slam`, the frozen `SCAN1_ROWS` and `SLAM4_ROWS`:
    `TESTING.md` `SCAN-1`, `SLAM-4` and `SLAM-5`) are desk tools the package does not import.
  * `rl_navigation/planning/`: planning and control on an occupancy grid, NumPy, `rl_navigation.sim` and
    `rl_navigation.mapping` only: `grid.py` (`PlanningGrid`, `from_arena`, `from_occupied`, `from_subcells`,
    `inflation_offsets`, `reachable`, `base_inflation`, the escape helpers `cell_distances` and `escape_bubble`, and
    the coarse view of a finer grid: `block_any`, `block_view`, `subcell_reach`, `subcell_gaps`), `astar.py` (`astar`,
    `GridPath`, `octile_distance`), `smoothing.py` (`shortcut` and the segment checks), `follower.py` (`PurePursuit`,
    `FollowerParams`, `Command`, `continuous_action`, `safe_discrete_action`), `navigator.py` (`Navigator`,
    `NavigatorParams`, `PlannerSettings`, `tuned_params`, `PLANNING_RESOLUTION`, `planning_resolution_for`, and the maps
    it plans on: `TrueMap`,
    `OccupancyMap` (`grid_window_state` reads the SLAM grid itself), `OnlineMap`) and
    `frontiers.py` (`find_frontiers`, `FrontierParams`, `Frontier`: the frontiers the robot can reach on the SLAM
    grid's window, for exploration) and `explorer.py` (`FrontierExplorer`, `ExplorerParams`: which frontier a
    navigator drives to, the blacklist, the last resort and the stop rule).
  * `rl_navigation/autonomy/`: `slam_navigator.py` (`SlamNavigator`, `SlamNavigatorParams`, the `Slam` protocol):
    the planner on the scan-matching front end's own pose and map, one encoder reading and one lidar scan per step,
    with an opt-in `goal_radius` that latches `reached`; `map_navigator.py` (`MapNavigator`, `MapNavigatorParams`,
    `LocalizationCheck`, `explained_share`): the localize loop, MCL on a `SavedMap` with a check that the scan agrees
    with the map (settling, tracking, a jump latch); `driving.py` (`GoalDrive`, `STOP`, `START_COVARIANCE`, the
    statuses, `place_problem_on`): the command half both loops share, the navigator with the arrival latch, the
    replan after a pose jump, `go_to` and `status`; `lost.py` (`LostDetector`): the lost rule both halt by;
    `slam_explorer.py` (`SlamExplorer`): the SLAM loop exploring to frontiers until none is left (it refuses a
    `goal_radius`); they import the robot cores only (`sim`, `estimation`, `mapping`, `planning`, `slam`, `stats`),
    and the localize loop, the drive and the lost rule no SLAM module.
  * `rl_navigation/exploration_comparison/`: the desk harness behind the root `compare_explorer.py` (and, for its
    records, coverage and report, the root `evaluate_virtual_explorer.py`, which judges the virtual robot's
    `--explore` on seeded rooms): `arenas.py`
    (`layout_case`, the hand-built `EDGE_CASES`), `rows.py` (`ROWS`: `E-slam`, `E-truepose`, `E-oracle`, `E-big`,
    `E-edge`; `TruePoseSlam`, `OracleMap`), `episodes.py` (`run_episode`), `metrics.py` (`coverage_region`,
    `map_scores`, `summarize`, `pair`), `records.py` (JSON records, `merge_records`) and `report.py`
    (`render_report`); NumPy, the robot cores and the `mapping.evaluation` and `slam.scan_evaluation` desk tools,
    never Gymnasium or `rl_core`.
  * `rl_navigation/video.py`: `VideoWriter` (H.264 MP4s pushed frame by frame), `write_video`, `pad_to_even`,
    `taken` and `require_imageio_ffmpeg`; NumPy and the standard library at import, imageio-ffmpeg (the `video` extra)
    at the first frame. Used by `localization_video` and by `rl_hardware.virtual`'s recorder.
  * `rl_navigation/localization_video.py`: `python -m rl_navigation.localization_video`, which writes a
    `recording` to an MP4 through `video.py` (imageio-ffmpeg, the `video` extra) and PNG stills (matplotlib); never
    overwrites a file.
  * `rl_navigation/gym_env.py`: `NavigationGymEnv`, the Gymnasium environment; importing it registers both ids.
    It imports Gymnasium and `rl_navigation.sim` only, never `rl_core`, so it works outside this framework.
  * `rl_navigation/environments/`: `NavigationEnv`, the framework wrapper shared by both ids (action noise,
    domain randomization of wheel slip, sensor noise, dropout and obstacle count), and a factory for each id.
  * `rl_navigation/benchmark.py`: both navigation benchmark challenge implementations (random, PPO and DQN
    on `Navigation-v0`; random, PPO and TD3 on `NavigationContinuous-v0`).
* **`packages/rl-core/src/rl_core/challenges/`**: The `BenchmarkChallenge` interface, the challenge registry and
  `discover_challenges`.
* **`benchmark.py`**: The benchmark runner and its command line, for every discovered challenge.
* **`tests/`** (located at [tests/](tests/)): Pytest unit and integration test suite
  targeting environments, agents, logging, configurations, and visualization.
* **`configs/`** (located at [configs/](configs/)): YAML files specifying hyperparameter
  configs for training default, REINFORCE, Actor-Critic, and PPO algorithms.
* **`scripts/`** (located at [scripts/](scripts/)): Automation scripts
  (e.g., `sync_workflow_docs.py`), and `pytorch_timing/`, the DDPG timing scripts behind
  `docs/pytorch_jetson_timing.md` (`time_ddpg.py`; its `torch` mode needs a separate PyTorch environment),
  `planning_timing/` (the timing scripts behind `docs/benchmarks/planning_results.md`), `make_doc_media.py` with
  `doc_media.json` (writes the frames and clips under `docs/images/` and lists how each was made) and
  `sonar_figures.py`, `motor_figures.py` and `exploration_figures.py` (the figures it draws with matplotlib), and
  the two
  documentation checks CI runs, `check_doc_links.py` (every Markdown link resolves; `--python-blocks` lints the
  Python blocks) and `check_doc_sources.py` (the teaching pages cite their numbers, resolve their code pointers and
  list their media).
* **`docs/`** (located at [docs/](docs/)): Feature guides, setup documents, summaries,
  and roadmaps (`roadmap.md`, `agents.md` (the agent classes, replay buffer, PyTorch backend and policy export),
  `environment_setup_summary.md`, `pytorch_jetson_timing.md`).
  * `docs/learn/`: the teaching track, starting at `README.md` (learning path, challenges and algorithms at a glance,
    glossary): `foundations.md`, `challenges/` (a page per challenge), `algorithms/` (a page per algorithm family) and
    `navigation/` (sensors, estimation, mapping, SLAM, planning, exploration, motors, export to the robot) and `robot/`
    (the virtual robot, the runtime, stopping, behaviour, voice, following). `docs/images/` holds its media.
* **`examples/`** (located at [examples/](examples/)): Demonstration scripts showcasing
  features (e.g., [demo_env_features.py](examples/demo_env_features.py)).
* **`train.py`** (located at [train.py](train.py)): The main command-line entrypoint for
  initiating RL agent training runs.
* **`record.py`**: Records a trained agent from a checkpoint into one MP4
  (reuses `train.py`'s config loading and challenge selection).
* **`export.py`**: Exports a trained agent's greedy policy from a checkpoint into one standalone C header, an
  ONNX model with `--format onnx` or JSON weights with `--format json`, and checks it by compiling it, running it in
  onnxruntime or reading it back
  (`packages/rl-core/src/rl_core/export/`; the same config loading and challenge selection).
* **`robustness.py`**: Plays a checkpoint greedily on environments perturbed one setting at a time and reports
  each row inside or beyond its training range (`packages/rl-core/src/rl_core/robustness.py`).
* **`example.py`**: Minimal standalone usage example of the framework.
* **`ARCHITECTURE.md`** / **`TESTING.md`**: Component architecture reference and manual test procedures.
* **`setup.ps1`**: Windows developer setup (installs Python 3.12, creates `.venv` with the same extras as `setup.sh`'s
  cpu profile, Box2D where the MSVC C++ build tools are, runs CI checks).
* **`pyproject.toml`**: Tool settings only (Ruff, Mypy, Pytest, coverage, Bandit). Packaging metadata and
  dependencies are per distribution, in `packages/*/pyproject.toml`; the development install is
  `requirements-dev.txt`.
* **`.github/workflows/`**: CI/CD: `ci.yml` (`Checks` and `Unit Tests` on every PR, and the non-required `Packages`),
  `codeql.yml`, `weekly-maintenance.yml`, `release.yml` (a draft GitHub Release from a `<dist>-v<version>` tag); rules
  enforced by `tests/test_ci_policy.py`.

---

## 3. Coding Standards & Best Practices

All Python and reinforcement learning coding standards, naming conventions, pure NumPy guidelines, and formatting
rules are maintained in [CONTRIBUTING.md](CONTRIBUTING.md).

Always consult [CONTRIBUTING.md](CONTRIBUTING.md) when writing, refactoring, or reviewing code:

* **Type Safety & Hinting**: Declare explicit types and annotations for variables, parameters, and return types. Use
  type annotations from `typing` and `numpy.typing`.
* **PEP 8 Compliance & Ruff**: Follow PEP 8 guidelines. Format code using Ruff and run static checking before
  submission.
* **Gymnasium API Best Practices**:
  * Adhere to Gymnasium v1.0+ signatures. Always expect `terminated` and `truncated` as separate boolean outputs from
    environment step calls.
  * Always ensure environments are correctly closed with `.close()` when done to prevent resource leaks.
* **Vectorized Training**: Use `training.num_envs` for several training environments stepped together (there are no
  vector factories since rl-challenges 0.3.0). `training.env_pool: threaded` steps them at the same time; it helps only
  where `step` waits or releases the GIL.
* **Pure NumPy Framework**: The neural network architectures (Actor-Critic/PPO) are custom built on top of NumPy without
  external heavy DL dependencies. Maintain optimization cleanliness and verify numerical stability (e.g., stable
  softmax).
* **Deterministic Runs**: Support reproducible seeds in random number generation. Always use the specified seed in
  configs when constructing environment and agent components.

---

## 4. Build, Compile & Test Commands Reference

Always verify compilation and tests locally before finishing a task.

### Environment & Dependencies

Run these commands in the root workspace directory:

```bash
# Windows: one-shot setup (Python 3.12 + .venv + dependencies + CI checks)
.\setup.ps1

# Linux and macOS: .venv with requirements-dev.txt plus the video, box2d and virtual (MuJoCo) extras, Box2D
# built first (--profile gpu adds PyTorch)
./setup.sh

# Any OS, from the repository root inside an activated venv: the five distributions under packages/,
# editable, and the dev tools (LunarLander's and BipedalWalker's Box2D needs the extra steps in docs/usage.md,
# LunarLander (Box2D))
pip install -r requirements-dev.txt -c requirements-lock.txt
```

### Code Formatting & Linting

```bash
# Run Ruff linter checks
ruff check .

# Run Ruff formatter check
ruff format --check .

# Auto-fix linting issues and format code
ruff check --fix .
ruff format .
```

### Static Type Checking

```bash
# Check static typing with mypy
mypy
```

### Unit & Integration Testing

```bash
# Run pytest unit test suite with coverage reporting
pytest

# Run tests quietly with short tracebacks
pytest -q

# Run them on four cores (pytest-xdist)
pytest -q -n 4
```

### Security & Duplication Audits

```bash
# Run bandit security check
bandit -r packages/ benchmark.py -ll

# Check for duplicate code
pylint packages/*/src benchmark.py --disable=all --enable=duplicate-code --min-similarity-lines=20 --ignore-imports=yes --ignore-signatures=yes
```

### Documentation Synchronization

```bash
# Sync README workflow documentation with .github/workflows
python scripts/sync_workflow_docs.py
```

---

## 5. Feature & Bug Workflow

The 10-step feature & bug workflow (branch → roadmap → plan → TDD red/green/refactor → manual test → complete → PR)
now lives in **[CONTRIBUTING.md §4](CONTRIBUTING.md#4-feature--bug-workflow)** so humans and every AI assistant share
one source of truth. Follow it **in order** for every new feature or bug fix, starting with Step 0: create a
`feature/<name>` (or `fix/<name>`) branch off `develop`.

Each step has a detailed checklist in [`.claude/skills/<name>/SKILL.md`](.claude/skills/) (`dev-loop`, `architect`,
`algorithm-crafter`, `test-crafter`, `experiment-runner`, `training-doctor`, `cleanup`, `pr-reviewer`, `doc-sync`,
`release`).
They are written for Claude Code but are plain Markdown: read the one for the step you are on and follow it.

---

## 6. Checkpoints, Logs & Outputs Management

The policy for gitignored training artifacts (`logs/`, `checkpoints/`, `test_logs/`, `test_checkpoints/`) and `.npz`
checkpoint guidance lives in **[CONTRIBUTING.md §5](CONTRIBUTING.md#5-generated-artifacts-logs--checkpoints)**. Never
commit training logs or model checkpoints.
