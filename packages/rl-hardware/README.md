# rl-hardware

Drivers and fakes for a small robot's parts, written and tested before anything is wired: a GPIO interface
(`rl_hardware.gpio`) with a fake chip on a virtual clock (`rl_hardware.fake_gpio`), the `RangeFinder` interface and a
scripted stand-in, an HC-SR04 ultrasonic sensor simulated at its pins, its driver and a calibration of its log
(`rl_hardware.hcsr04_device`, `hcsr04`, `calibration`). Code written against the fake chip runs unchanged on a real
backend: `rl_hardware.linux_gpio` is one, over libgpiod (the `gpio` extra), with edges stamped in the kernel, and
`rl_hardware.pin_map` and `orin_nano_pins` name the Jetson Orin Nano's header pins (header pin, line offset, kernel and
board names). Part of [andreijw/AI](https://github.com/andreijw/AI).

It requires `rl-navigation` (NumPy and its simulator, which the sonar's model uses), which is not on PyPI: install both
release wheels in one command, so pip never looks for it on an index (the repository's `docs/releasing.md`).

```bash
R=https://github.com/andreijw/AI/releases/download
pip install $R/rl-navigation-v0.3.2/rl_navigation-0.3.2-py3-none-any.whl \
            $R/rl-hardware-v0.3.0/rl_hardware-0.3.0-py3-none-any.whl
```

On a Jetson (or any Linux board with a GPIO character device) add the extra, in the same command and by the wheel's URL:
`"rl-hardware[gpio] @ $R/rl-hardware-v0.3.0/rl_hardware-0.3.0-py3-none-any.whl"`. It installs `gpiod` 2.x, and join the
`gpio` group to open the chip; `python -m rl_hardware.gpio_cli list` prints the header's pins and what holds them
without requesting any, and `python -m rl_hardware.gpio_cli blink --pin N --hz H` blinks an LED wired to one (the
repository's `docs/usage.md`). In code, `rl_hardware.led.Led` drives a line as an LED (`on`, `off`, `toggle`,
`active_low`; closing drives it dark, then releases it) and plays a `Pattern` (`Pattern.blink(hz, duty)`) against the
clock it is given, on the calling thread (`play`) or a daemon thread (`start` and `stop`).

For the wheels, `rl_hardware.motors` is the interface a motor board implements (channels that take a signed duty in [-1,
1]), `rl_hardware.fake_motors.FakeMotorBoard` a board in memory that records every write, and
`rl_hardware.drive.DifferentialDrive` turns `(v, omega)` commands into the two duties, with a ramp, a latched `halt()`
and a watchdog that stops the motors when commands stop coming (the repository's `docs/usage.md`).
`rl_hardware.motorplate.MotorPlate` is a real board's backend: the Pi-Plates MOTORplate's four DC motors over SPI
(`rl_hardware.linux_spi.LinuxSpiDevice`, Linux's spidev through the standard library, behind the `rl_hardware.spi`
interface with a fake in `rl_hardware.fake_spi`) and a FRAME line on the GPIO chip, so it needs the `gpio` extra and
nothing more. `python -m rl_hardware.motorplate_cli probe` finds the plate and prints its ID and revisions without
driving a motor, and `stop` stops all four. The board has no failsafe: a process killed with `SIGKILL` leaves its motors
running until `motorplate_cli stop` or a cut of the motor supply, unless it drives them under
`rl_hardware.motor_guardian`, a second process that then stops them (the repository's `docs/usage.md`). With the wheels
lifted, `motorplate_cli spin` drives one wheel at a set duty for counting its revolutions (or `--breakaway`, to find the
duty that starts it), and `python -m rl_hardware.drive_calibration` fits a log of those spins for each wheel's dead
zone, top speed and direction and prints the `[drive]` settings; `rl_hardware.drive_config` reads the robot's drive
settings from a TOML file (`[drive]`, `[odometry]`, `[motorplate]`) into `DriveParams`. Adding `--simulate` to
`motorplate_cli` rehearses all of it on any Linux or macOS machine: the real driver runs on a simulated plate with two
simulated wheels (`rl_hardware.motorplate_sim`, on the wheel model of `rl_hardware.wheel_model`), touching no pin or SPI
device, and `drive_calibration --compare-simulated` puts the fit beside the simulated wheels' truth.

`rl_hardware.virtual` (the `virtual` extra, `rl-hardware[virtual]`, which installs MuJoCo and imageio-ffmpeg) runs
those drivers on a virtual robot: a generic two-wheeled base in MuJoCo, in a navigation room, whose motor board, LEDs
and HC-SR04 sonars are emulated behind the same interfaces, all on one virtual clock (`VirtualRobot`).
`python -m rl_hardware.virtual` drives it from the keyboard in MuJoCo's viewer, on the robot runtime with the keys as
the command arbiter's user source, and prints the sonars' ranges and the arbiter's decisions (`--headless --seconds S`
runs without a window; a `--drive-config` whose watchdog is under 200 ms is refused); `--record OUT.mp4 --seconds S`
renders the run offscreen to a new MP4, with no display needed (`rl_hardware.virtual.recording`); `--keys FILE` presses
keys from a key script at set virtual times (`rl_hardware.virtual.key_script`), and `--demo` plays the packaged
`demo.keys`; `--robot-xml` loads your own MJCF robot, following the robot model contract in the docstring of
`rl_hardware.virtual.world`, and `--check-model` prints what the drivers will find in it (geometry, sonar and LED pins)
or every problem with it; `--drive-config ROBOT.toml` drives with your robot's settings file, on virtual wheels wired as
it says; `--explore` runs the robot runtime's SLAM session, in which SLAM and the frontier explorer map the room from
the robot's lidar and wheel encoders (`rl_hardware.virtual.sensors`: `VirtualLidar`, `VirtualEncoders`;
`rl_hardware.virtual.explore`) and drive to its frontiers, and `--explore --go-to X,Y[,THETA] ... --go-to start` then
drives to poses on the map SLAM built, headless until the exploration (or its last leg) ends (it refuses `--demo`); the
viewer's Reset re-anchors SLAM at the start pose and Insert explores again on the map so far (`reset` and `explore` in a
key script); `--place NAME=X,Y[,THETA]` names a place for `--go-to NAME`, and with `--voice FILE` the phrases "robot go
to NAME", "robot go home" and "robot explore" replace the running task (`rl_hardware.virtual.voice.voice_tasks`);
`--follow --person X,Y [--person X,Y ...]` puts a simulated person walking a route in the room and follows it on a
camera (`rl_hardware.virtual.person`, `rl_hardware.virtual.sensors.VirtualPersonSensor`; the follow is
`rl_hardware.runtime.follow`, on the detections of `rl_hardware.perception`);
[Driving your robot's model](https://github.com/andreijw/AI/blob/develop/docs/external-robot-model.md) walks
through writing, exporting, checking and driving one. MuJoCo is imported only when a world is built or a frame
rendered, so the package imports without it.

`rl_hardware.runtime` runs a robot's loop body, its step, the same way on the virtual robot, on fakes and on the robot.
A step (`RobotStep`) turns the tick's time and `Sensors` (a new lidar scan, the wheels' travel, a range finder's
reading, the drive's halt latch, events posted to an `Inbox` from other threads) into `Outputs` (a command, a halt or
resume, light patterns and actuator values by name, a sound), reading no clock and touching no hardware. A
`HardwareBundle` holds the robot's parts, of which only the drive is required. `run_virtual` runs the step on a virtual
clock, on one thread; `run_robot` runs it on the wall clock, where Ctrl-C, SIGTERM and Ctrl-Z (Ctrl-Break on Windows)
all end the run. Both tick on a grid anchored at the run's start (100 ms by default), skip and report the deadlines a
slow tick missed, advance LED patterns and sounds each tick without blocking (`PatternPlayer`, `SoundPlayer`), and leave
the drive halted, the actuators that can stop (`Stoppable`) stopped, the speaker silent and the lights dark however the
run ends (the repository's `docs/usage.md`).
Importing it loads no SLAM, planner or virtual robot. `rl_hardware.runtime.explore.SlamSession` is one SLAM for a whole
run from a configured start pose and room size, which explores a room and then goes to poses on its map, and
`rl_hardware.virtual.hardware.SimHardware` builds the virtual robot and its bundle from the robot's own drive settings,
so the session that explores the virtual room runs unchanged on the robot. `rl_hardware.virtual.launch.launch_robot`
runs a step and parts of your own on it, in the viewer, headless or recorded (the repository's
`docs/external-robot-model.md` has an example).

For audio out, a step returns `Outputs(sound=clip)` and the runner plays it on the bundle's `speaker`
(`rl_hardware.audio.speaker`: the `Speaker` protocol, `Clip` and `SoundLog`, the record of when the robot sounded).
`rl_hardware.audio.clips` makes clips from tones, samples and WAV files. A voice listener made with
`own_sound=bundle.sound_log.covers` ignores all but a stop while the robot sounds.
`rl_hardware.audio.aplay_speaker.AplaySpeaker` is the real speaker (Linux): ALSA's `aplay` as a child process, no audio
library. `rl_hardware.audio.fake_speaker.FakeSpeaker`, which the virtual robot has, records what it is given.

For voice commands, `rl_hardware.voice` turns a speech recogniser's transcripts into intents (`intents.parse_intent`: a
closed grammar after a wake word, "robot forward", "robot turn left", "robot lights on"; unknown speech is no command),
and voice is a source of the command arbiter: the listener (`listener.VoiceListener`, on a thread of its own with
`listener.start_listening`) halts the drive on a stop word heard and posts what it heard to the robot's loop, where
`source.VoiceSource` leases the moves, resumes and switches a light through the arbiter (`settings.VoiceSettings` for
both). A stop word halts the drive from any transcript, partial or final, at any confidence; a move needs the wake word,
a final transcript and a confidence threshold, and lasts a few seconds at most; a listener that falls behind, loses
audio, fails or hangs halts the drive once. The recogniser is a seam (`speech.SpeechRecognizer`, with
`fake_speech.ScriptedRecognizer` for tests), and `rl_hardware.audio.microphone` is the interface a microphone implements
(16-bit PCM frames with their capture times). `rl_hardware.audio.virtual_microphone.VirtualMicrophone` implements it on
a virtual clock: it hears clips placed on a timeline and, with `MotorNoise`, a hum and hiss that follow the virtual
robot's wheels (placeholder gains, not a recording), so the virtual robot can be spoken to.
`rl_hardware.audio.arecord_microphone.ArecordMicrophone` is the real microphone: ALSA's `arecord` as a child process
(Linux, standard library only), with lost audio reported and capture times that keep a slow reader's lag visible;
`list_capture_devices` names the `plughw` devices. `rl_hardware.audio.wav` reads and writes 16-bit WAV clips and plays
one into a virtual microphone, resampled without aliasing (`rl_hardware.audio.resample`).

Speech recognition is Vosk, offline on the CPU, behind the seam (`rl_hardware.voice.vosk_recognizer.open_vosk`, the
`voice` extra, `rl-hardware[voice]`, Linux), limited to the grammar's words; its model is a separate download (the
repository's `docs/usage.md`, Speech recognition with Vosk). A spoken stop is not instant: it acts when Vosk's partial
or, at worst, its final result holds the word, up to about 1 s after it, so the drive's watchdog and a physical stop
stay the safety path. `python -m rl_hardware.voice` lists the microphones (`devices`), runs recorded clips through the
model and scores them (`transcribe`), and runs voice commands through the command arbiter at a 50 ms tick as a dry run
on a fake motor board from a microphone or WAV clips (`listen --drive-config ROBOT.toml`), or with `--drive` on the
MOTORplate's real motors: it starts halted, and the motor guardian stops the motors if it is killed, crashes or freezes
(the repository's `docs/usage.md` and `TESTING.md` `VOICE-5` first).

To work on it, install from a checkout: `pip install -e ./packages/rl-navigation -e ./packages/rl-hardware`.
Changes: [CHANGELOG.md](CHANGELOG.md).
