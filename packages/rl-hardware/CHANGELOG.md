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
