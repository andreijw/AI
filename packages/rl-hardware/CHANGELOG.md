# Changelog

What changed in `rl-hardware`, newest first, in the style of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
with [semantic versions](https://semver.org/) (0.x: a minor version may break the API). A release's notes are its
section here. The repository's day-by-day log is the root CHANGELOG.md.

## [0.1.0]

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
  (`max_wheel_speed`, `max_accel`, `watchdog_ns`, `period_ns`, `odometry`, `dead_zone`, per-side `inverted` and
  `gain`). The wheel speeds come from `rl_navigation.sim.odometry.WheelOdometry` (`wheel_speeds`), scaled down
  together past `max_wheel_speed` so the curvature is kept; `tick()` ramps both wheels by one shared fraction, stops
  a reversing wheel at 0 for a tick and caps its time step at two periods; `halt()` writes 0 at once and ignores
  commands until `resume()`; the watchdog writes 0 on the first tick `watchdog_ns` after the last command, without
  latching. `start()` ticks on a daemon thread; `close()`, leaving a `with` block and an `atexit` hook write 0 and
  release both channels. The watchdog is in-process: after `SIGKILL` or a crash only the board's failsafe stops the
  motors. No real board's backend yet.
- `rl_hardware.virtual`: a virtual robot in MuJoCo (new extra `virtual`, `mujoco>=4.1`, imported only inside
  functions). `build_world(arena, robot_xml=None)` compiles a packaged two-wheeled base (`robot.xml`, or a user's MJCF
  with the same named elements) inside a navigation `Arena`, in the arena's frame; `VirtualRobot` emulates its motor
  board (`FakeMotorBoard` through a `MotorModel` plant), HC-SR04 sonars (`HcSr04Device` with `EchoScene`) and LEDs on
  one `VirtualClock` that steps the physics and ticks the `DifferentialDrive`, so the drivers run on it unchanged.
  `python -m rl_hardware.virtual` drives it from the keyboard in MuJoCo's viewer, or `--headless --seconds N`.
- `python -m rl_hardware.gpio_cli blink --pin N --hz H [--duty D] [--seconds S] [--active-low]`: blinks an LED on
  one header pin; there is no default pin, it checks the board and refuses a non-GPIO pin or a line something holds,
  and Ctrl-C, SIGTERM and SIGHUP leave the LED dark and the line released.
- A new distribution, `rl-hardware`, with `rl_hardware` moved out of `rl-navigation`'s unreleased
  `rl_navigation.hardware` as it was (a move, no behaviour change; ARCHITECTURE.md's move trigger). It requires
  `rl-navigation` (for `rl_navigation.sim` and `rl_navigation.stats`), and `rl-navigation` does not import it. Not
  released yet.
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
